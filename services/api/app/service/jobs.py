"""Long-running work, off the request path: generate + upload + optimize, re-pack, train, benchmark.

One in-process worker thread runs jobs in order. Heavy jobs never overlap
(two LitData/torch jobs at once would fight for CPU and memory), and the
single-process deployment this assumes is documented in docs/RELIABILITY.md.
Progress goes to `status.json` in B2; the UI polls it.
"""

import json
import logging
import shutil
import time
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app.repo import b2_bulk
from app.repo.litdata_storage import cache_root, dataset_uri
from app.service import records
from app.service.packing import optimize_version
from app.service.sensors import EXTENSIONS, generate_item, item_sha256, item_stem
from app.types.datasets import LABELS

logger = logging.getLogger(__name__)

_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="litpack-job")
_CONTENT_TYPES = {"png": "image/png", "npy": "application/octet-stream", "json": "application/json"}


def submit(fn: Callable, *args) -> None:
    _executor.submit(_guarded, fn, *args)


def drain() -> None:
    """Block until every job queued so far has finished (the CLI's synchronous mode)."""
    _executor.submit(lambda: None).result()


def _guarded(fn: Callable, *args) -> None:
    try:
        fn(*args)
    except Exception:  # surfaced through status.json by each job's own handler
        logger.exception("Job %s failed", fn.__name__)


class _Throttle:
    """Write status at most once a second while a loop reports progress."""

    def __init__(self, prefix: str, step: str):
        self.prefix, self.step, self.last = prefix, step, 0.0

    def __call__(self, fraction: float) -> None:
        if time.monotonic() - self.last >= 1.0:
            self.last = time.monotonic()
            records.set_status(self.prefix, "running", self.step, fraction)


# --- dataset creation ------------------------------------------------------

def generate_synthetic(record: dict, staging: Path) -> list[dict]:
    """Write the raw files to local staging and upload them to `raw/`; return the manifest."""
    did, n = record["dataset_id"], record["item_count"]
    status = _Throttle(records.dataset_prefix(did), "generating and uploading raw files")
    manifest: list[dict] = []
    for i in range(n):
        stem = item_stem(records.raw_root(), did, i, n, record["robots"], record["sessions_per_robot"])
        item = generate_item(record["seed"], i, {"item": i, "robot": stem.split("/")[-3], "session": stem.split("/")[-2]})
        keys = [f"{stem}.{ext}" for ext in EXTENSIONS]
        for key, body in zip(keys, item.files(), strict=True):
            path = staging / key
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(body)
        manifest.append({"index": i, "keys": keys, "label": item.label, "sha256": item.sha256})
        if i % 500 == 0:
            status(0.15 * i / n)

    def uploads():
        for entry in manifest:
            for key in entry["keys"]:
                yield key, (staging / key).read_bytes(), _CONTENT_TYPES[key.rsplit(".", 1)[1]]

    b2_bulk.put_many(uploads(), concurrency=32, on_done=lambda done: status(0.15 + 0.45 * done / (3 * n)))
    return manifest


def scan_raw_prefix(record: dict) -> list[dict]:
    """Adopt an existing raw prefix: complete png/npy/json triplets become items."""
    stems: dict[str, set[str]] = defaultdict(set)
    for obj in b2_bulk.list_prefix(record["raw_prefix"]):
        stem, _, ext = obj["Key"].rpartition(".")
        if ext in EXTENSIONS:
            stems[stem].add(ext)
    complete = sorted(s for s, exts in stems.items() if len(exts) == len(EXTENSIONS))
    if not complete:
        raise ValueError(f"no complete .png/.npy/.json triplets under {record['raw_prefix']}")
    status = _Throttle(records.dataset_prefix(record["dataset_id"]), "reading raw prefix")
    manifest: list[dict] = []
    for start in range(0, len(complete), 500):
        batch = complete[start : start + 500]
        keys = [f"{s}.{ext}" for s in batch for ext in EXTENSIONS]
        bodies = b2_bulk.get_many(keys, concurrency=32)
        for j, stem in enumerate(batch):
            png, npy, js = bodies[3 * j : 3 * j + 3]
            label = LABELS.index(json.loads(js)["label"])
            manifest.append({"index": start + j, "keys": [f"{stem}.{e}" for e in EXTENSIONS], "label": label, "sha256": item_sha256(png, npy, js)})
        status(0.6 * len(manifest) / len(complete))
    return manifest


def _set_version(dataset_id: str, info: dict) -> None:
    def change(record: dict) -> None:
        record["versions"] = [v for v in record["versions"] if v["version"] != info["version"]] + [info]
        record["versions"].sort(key=lambda v: v["version"])

    records.update_dataset(dataset_id, change)


def create_dataset_job(record: dict, chunk_bytes: str, workers: int) -> None:
    did = record["dataset_id"]
    prefix = records.dataset_prefix(did)
    staging = cache_root() / "staging" / did
    try:
        if record["source"] == "synthetic":
            manifest = generate_synthetic(record, staging)
        else:
            manifest = scan_raw_prefix(record)
            records.update_dataset(did, lambda r: r.update(item_count=len(manifest)))
        records.write_manifest(did, manifest)
        _pack(did, 1, manifest, chunk_bytes, workers, source="local" if staging.exists() else "b2", staging=staging)
    except Exception as e:
        records.set_status(prefix, "failed", "create failed", 1.0, str(e)[:500])
        _set_version(did, {**queued_version(did, 1, chunk_bytes), "status": "failed"})
        raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def new_version_job(dataset_id: str, version_no: int, chunk_bytes: str, workers: int) -> None:
    prefix = records.dataset_prefix(dataset_id)
    try:
        manifest = list(records.read_manifest(dataset_id))
        _pack(dataset_id, version_no, manifest, chunk_bytes, workers, source="b2", staging=None)
    except Exception as e:
        records.set_status(prefix, "failed", f"v{version_no} failed", 1.0, str(e)[:500])
        _set_version(dataset_id, {**queued_version(dataset_id, version_no, chunk_bytes), "status": "failed"})
        raise


def queued_version(dataset_id: str, version_no: int, chunk_bytes: str) -> dict:
    return {
        "version": version_no, "uri": dataset_uri(dataset_id, version_no), "status": "queued",
        "chunk_bytes": chunk_bytes, "created_at": records.now().isoformat(),
    }


def _pack(did: str, version_no: int, manifest: list[dict], chunk_bytes: str, workers: int, *, source: str, staging: Path | None) -> None:
    prefix = records.dataset_prefix(did)
    _set_version(did, {**queued_version(did, version_no, chunk_bytes), "status": "running"})
    records.set_status(prefix, "running", f"packing v{version_no} with LitData optimize", 0.6)
    info = optimize_version(
        did, version_no, manifest, source=source,
        staging_dir=str(staging) if staging else None, chunk_bytes=chunk_bytes, num_workers=workers,
    )
    _set_version(did, info)
    b2_bulk.invalidate_listing()
    records.set_status(prefix, "succeeded", f"v{version_no} ready: {info['chunk_count']} chunks", 1.0)

