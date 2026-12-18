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
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path

from app.repo import b2_bulk, bridgedata
from app.repo.litdata_storage import cache_root, dataset_uri
from app.service import bridge_import, records
from app.service.packing import optimize_version
from app.service.sensors import EXTENSIONS, generate_item, item_sha256, item_stem
from app.types.datasets import LABELS, JobRef
from app.types.errors import StorageAccessDenied

logger = logging.getLogger(__name__)

_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="litpack-job")
_CONTENT_TYPES = {"png": "image/png", "npy": "application/octet-stream", "json": "application/json"}


def submit(fn: Callable, *args, prefix: str | None = None, ref: JobRef | None = None) -> Future:
    """Queue `fn(*args)`. With `prefix` and `ref`, a queued status reports what it waits behind."""
    if prefix and ref:
        records.job_queued(prefix, ref)
    return _executor.submit(_guarded, fn, prefix, *args)


def drain() -> None:
    """Block until every job queued so far has finished (the CLI's synchronous mode)."""
    _executor.submit(lambda: None).result()


def _guarded(fn: Callable, prefix: str | None, *args):
    try:
        records.job_started(prefix)
        return fn(*args)
    except Exception:  # surfaced through status.json by each job's own handler
        logger.exception("Job %s failed", fn.__name__)
    finally:
        records.job_finished()


def record_failure(prefix: str, step: str, error: Exception, selected_count: int) -> None:
    if isinstance(error, StorageAccessDenied):
        detail = error.detail(selected_count)
        # The live copy is already available if B2 also refuses the status write.
        with suppress(StorageAccessDenied):
            records.set_status(prefix, "failed", step, 1.0, detail.message, error=detail)
    else:
        records.set_status(prefix, "failed", step, 1.0, str(error)[:500])


PERSIST_SECONDS = 5.0


class _Throttle:
    """Progress from a loop: the in-memory status (what the UI polls) on every
    call, the durable `status.json` in B2 at most every PERSIST_SECONDS, so a
    B2 round trip never lands on each item of the loop."""

    def __init__(self, prefix: str, step: str):
        self.prefix, self.step, self.last = prefix, step, 0.0

    def __call__(self, fraction: float, step: str | None = None) -> None:
        persist = time.monotonic() - self.last >= PERSIST_SECONDS
        if persist:
            self.last = time.monotonic()
        records.set_status(self.prefix, "running", step or self.step, fraction, persist=persist)


def _of(done: int, total: int, unit: str) -> str:
    return f"{done:,} of {total:,} {unit}"


# --- dataset creation ------------------------------------------------------

def generate_synthetic(record: dict, staging: Path) -> list[dict]:
    """Write the raw files to local staging and upload them to `raw/`; return the manifest."""
    did, n = record["dataset_id"], record["item_count"]
    status = _Throttle(records.dataset_prefix(did), "generating raw files")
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
        status(0.15 * (i + 1) / n, f"generating raw files: {_of(i + 1, n, 'items')}")

    def uploads():
        for entry in manifest:
            for key in entry["keys"]:
                yield key, (staging / key).read_bytes(), _CONTENT_TYPES[key.rsplit(".", 1)[1]]

    b2_bulk.put_many(
        uploads(), concurrency=32,
        on_done=lambda done: status(0.15 + 0.45 * done / (3 * n), f"uploading raw files to B2: {_of(done, 3 * n, 'files')}"),
    )
    return manifest


def _complete_raw_stems(raw_prefix: str) -> list[str]:
    stems: dict[str, set[str]] = defaultdict(set)
    for obj in b2_bulk.list_prefix(raw_prefix):
        stem, _, ext = obj["Key"].rpartition(".")
        if ext in EXTENSIONS:
            stems[stem].add(ext)
    complete = sorted(s for s, exts in stems.items() if len(exts) == len(EXTENSIONS))
    if not complete:
        raise ValueError(f"no complete .png/.npy/.json triplets under {raw_prefix}")
    return complete


def scan_raw_prefix(dataset_id: str, complete: list[str]) -> list[dict]:
    """Read each complete png/npy/json triplet selected for import."""
    status = _Throttle(records.dataset_prefix(dataset_id), "reading raw prefix")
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
    selected_count = record["item_count"]
    try:
        records.set_job_starting(prefix)
        _set_version(did, {**queued_version(did, 1, chunk_bytes), "status": "running"})
        if record["source"] == "synthetic":
            manifest = generate_synthetic(record, staging)
        else:
            complete = _complete_raw_stems(record["raw_prefix"])
            selected_count = len(complete)
            manifest = scan_raw_prefix(did, complete)
            records.update_dataset(did, lambda r: r.update(item_count=len(manifest)))
        # One PUT of the whole item list; on a slow B2 tail it took ~17 s with
        # the line still reading "6,000 of 6,000 files", so it gets its own stage.
        records.set_status(prefix, "running", f"writing the item manifest to B2 ({len(manifest):,} items)", 0.6, persist=False)
        records.write_manifest(did, manifest)
        _pack(did, 1, manifest, chunk_bytes, workers, source="local" if staging.exists() else "b2", staging=staging)
    except Exception as e:
        record_failure(prefix, "create failed", e, selected_count)
        _set_version(did, {**queued_version(did, 1, chunk_bytes), "status": "failed"})
        raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def bridge_dataset_job(
    record: dict, chunk_bytes: str, workers: int, options: bridge_import.BridgeImport,
) -> bridge_import.BridgePreparation | None:
    did = record["dataset_id"]
    prefix = records.dataset_prefix(did)
    staging = cache_root() / "staging" / did
    selected_count = 0
    try:
        started = time.perf_counter()
        records.set_status(prefix, "running", "discovering BridgeData episodes", persist=False)
        with bridgedata.BridgeDataSource() as source:
            inventory = source.select(options.selection, frame_budget=options.frame_budget)
            selected_count = inventory.frame_count
            if not selected_count:
                raise bridgedata.BridgeDataError("BridgeData selection contains no complete episodes within the budget")
            records.set_job_starting(prefix)
            _set_version(did, {**queued_version(did, 1, chunk_bytes), "status": "running"})
            downloading = _Throttle(prefix, "downloading BridgeData JPEGs")
            manifest = bridge_import.stage_frames(
                source, inventory, records.bridge_raw_prefix(did), staging,
                lambda n: downloading(0.45 * n / selected_count),
            )
        total_bytes = sum(entry["byte_size"] for entry in manifest)
        download = bridge_import.StageTiming(time.perf_counter() - started, total_bytes, selected_count)
        upload = bridge_import.measure_upload(manifest, staging, total_bytes, _Throttle(prefix, "uploading BridgeData JPEGs to B2"))
        records.update_dataset(did, lambda r: r.update(item_count=selected_count))
        records.write_manifest(did, manifest)
        started = time.perf_counter()
        info = _pack(did, 1, manifest, chunk_bytes, workers, source="local", staging=staging)
        pack = bridge_import.StageTiming(time.perf_counter() - started, info["bytes"], info["chunk_count"])
        return bridge_import.BridgePreparation(inventory, download, upload, pack)
    except Exception as e:
        record_failure(prefix, "BridgeData import failed", e, selected_count)
        with suppress(StorageAccessDenied):
            _set_version(did, {**queued_version(did, 1, chunk_bytes), "status": "failed"})
        raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def stage_raw_files(
    manifest: list[dict], staging: Path, status: Callable[[float], None], *, raw_prefix: str | None = None,
) -> None:
    """Download every raw file to local staging with concurrent GETs, 500 items at a time.

    Packing straight from B2 fetches one item per LitData worker call, serially;
    with 1 optimize worker that took minutes per thousand items. Staging first
    keeps a re-pack as fast as packing v1 from the generator's own staging.
    """
    files = sum(len(bridge_import.manifest_keys(entry, raw_prefix)) for entry in manifest)
    fetched = 0
    for start in range(0, len(manifest), 500):
        keys = [k for entry in manifest[start : start + 500] for k in bridge_import.manifest_keys(entry, raw_prefix)]
        base = fetched
        bodies = b2_bulk.get_many(keys, concurrency=32, on_done=lambda n, b=base: status((b + n) / files))
        for key, body in zip(keys, bodies, strict=True):
            path = staging / key
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(body)
        fetched += len(keys)


def new_version_job(
    dataset_id: str, version_no: int, chunk_bytes: str, workers: int, selected_count: int = 0,
) -> None:
    prefix = records.dataset_prefix(dataset_id)
    staging = cache_root() / "staging" / f"{dataset_id}-v{version_no}"
    try:
        manifest = list(records.read_manifest(dataset_id))
        selected_count = len(manifest)
        _set_version(dataset_id, {**queued_version(dataset_id, version_no, chunk_bytes), "status": "running"})
        step = f"v{version_no}: downloading raw files from B2"
        status = _Throttle(prefix, step)
        status(0.0)
        stage_raw_files(
            manifest, staging, lambda f: status(0.6 * f, f"{step}: {_of(round(f * len(manifest)), len(manifest), 'items')}"),
            raw_prefix=records.bridge_raw_prefix(dataset_id),
        )
        _pack(dataset_id, version_no, manifest, chunk_bytes, workers, source="local", staging=staging)
    except Exception as e:
        record_failure(prefix, f"v{version_no} failed", e, selected_count)
        _set_version(dataset_id, {**queued_version(dataset_id, version_no, chunk_bytes), "status": "failed"})
        raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def queued_version(dataset_id: str, version_no: int, chunk_bytes: str) -> dict:
    return {
        "version": version_no, "uri": dataset_uri(dataset_id, version_no), "status": "queued",
        "chunk_bytes": chunk_bytes, "created_at": records.now().isoformat(),
    }


def _pack(did: str, version_no: int, manifest: list[dict], chunk_bytes: str, workers: int, *, source: str, staging: Path | None) -> dict:
    prefix, total = records.dataset_prefix(did), len(manifest)
    step = f"packing v{version_no} with LitData"
    if not manifest or "raw_key" not in manifest[0]:
        step += " optimize"
    records.set_status(prefix, "running", step, 0.6)

    def on_progress(done: int) -> None:
        fraction = 0.6 + 0.35 * done / max(total, 1)
        # Once every item is packed, optimize still uploads its last chunk and merges index.json.
        text = f"all {total:,} items packed, writing the last chunk and index" if done >= total else _of(done, total, "items")
        records.set_status(prefix, "running", f"{step}: {text}", fraction, persist=False)

    info = optimize_version(
        did, version_no, manifest, source=source, staging_dir=str(staging) if staging else None,
        chunk_bytes=chunk_bytes, num_workers=workers, on_progress=on_progress,
    )
    _set_version(did, info)
    b2_bulk.invalidate_listing()
    records.set_status(prefix, "succeeded", f"v{version_no} ready: {info['chunk_count']} chunks", 1.0)
    return info
