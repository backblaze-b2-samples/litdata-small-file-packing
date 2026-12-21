"""Long-running work, off the request path: import + upload + pack, re-pack, train, benchmark.

One in-process worker thread runs jobs in order. Heavy jobs never overlap
(two LitData/torch jobs at once would fight for CPU and memory), and the
single-process deployment this assumes is documented in docs/RELIABILITY.md.
Progress goes to `status.json` in B2; the UI polls it.
"""

import logging
import shutil
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory

from app.repo import b2_bulk, bridgedata
from app.repo.litdata_storage import cache_root, dataset_uri
from app.service import bridge_import, bridge_steps, records
from app.service.packing import optimize_version
from app.types.bridgedata import BridgeShard, BridgeStepManifestItem
from app.types.datasets import JobRef
from app.types.errors import StorageAccessDenied

logger = logging.getLogger(__name__)

_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="litpack-job")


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

type RldsCompletion = Callable[[str, list[BridgeStepManifestItem], Path], dict | None]


def _set_version(dataset_id: str, info: dict) -> None:
    def change(record: dict) -> None:
        record["versions"] = [v for v in record["versions"] if v["version"] != info["version"]] + [info]
        record["versions"].sort(key=lambda v: v["version"])

    records.update_dataset(dataset_id, change)


def _fail_bridge_import(dataset_id: str, chunk_bytes: str, error: Exception, selected_count: int) -> None:
    record_failure(records.dataset_prefix(dataset_id), "BridgeData import failed", error, selected_count)
    with suppress(StorageAccessDenied):
        _set_version(dataset_id, {**queued_version(dataset_id, 1, chunk_bytes), "status": "failed"})


def bridge_dataset_job(
    record: dict, chunk_bytes: str, finish: RldsCompletion, shards: tuple[BridgeShard, ...],
    allow_download: bool, force_fresh: bool, upload_concurrency: int,
) -> bridge_import.BridgePreparation | None:
    """Stage the selected RLDS shards and complete the queued packed version."""
    did = record["dataset_id"]
    prefix = records.dataset_prefix(did)
    selected_count = sum(shard.steps for shard in shards)
    try:
        records.set_job_starting(prefix)
        _set_version(did, {**queued_version(did, 1, chunk_bytes), "status": "running"})
        staging_root = cache_root() / "staging"
        staging_root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=f"{did}-", dir=staging_root) as directory:
            staging = Path(directory)
            progress = _Throttle(prefix, "staging BridgeData RLDS steps")
            progress(0.0)
            local_shards: list[tuple[BridgeShard, Path]] = []
            decode_seconds = 0.0

            def decoded(seconds: float) -> None:
                nonlocal decode_seconds
                decode_seconds += seconds

            def fetch_shards():
                for shard in shards:
                    path = bridgedata.download_shard(shard, allow_download=allow_download, force_fresh=force_fresh)
                    local_shards.append((shard, path))
                    yield shard, path

            started = time.perf_counter()
            manifest = bridge_import.stage_rlds_steps(
                fetch_shards(), did, staging, lambda n: progress(0.45 * n / selected_count), on_decode=decoded,
            )
            download = bridge_import.StageTiming(
                time.perf_counter() - started, sum(shard.size_bytes for shard in shards), len(shards),
            )
            uploading = _Throttle(prefix, "uploading BridgeData RLDS objects to B2")
            upload = bridge_import.upload_rlds_steps(
                manifest, did, staging,
                lambda n, total: uploading(0.45 + 0.15 * n / total, f"{uploading.step}: {_of(n, total, 'objects')}"),
                concurrency=upload_concurrency,
            )
            records.set_status(prefix, "running", f"writing the step manifest to B2 ({selected_count} steps)", 0.6)
            records.write_manifest(did, manifest)
            records.update_dataset(did, lambda r: r.update(item_count=selected_count))
            started = time.perf_counter()
            info = finish(did, manifest, staging)
            if info is None:
                return None
            pack = bridge_import.StageTiming(time.perf_counter() - started, info["bytes"], info["chunk_count"] + 1)
            return bridge_import.BridgePreparation(tuple(local_shards), download, decode_seconds, upload, pack)
    except Exception as e:
        _fail_bridge_import(did, chunk_bytes, e, selected_count)
        raise


def stage_raw_files(
    manifest: list[dict], staging: Path, status: Callable[[float], None], *, raw_prefix: str,
) -> None:
    """Fetch each raw step object once, checking object and aggregate digests."""
    for entry in manifest:
        bridge_steps.validate_objects(entry, raw_prefix)
    total = sum(1 + len(entry["cameras"]) for entry in manifest)
    offset = 0
    for batch in batched(manifest, 100):
        keys = [obj["key"] for entry in batch for _, obj in bridge_steps.step_objects(entry)]
        bodies = b2_bulk.get_many(keys, concurrency=32, on_done=lambda n, done=offset: status((done + n) / total))
        offset += len(keys)
        cursor = 0
        for entry in batch:
            end = cursor + 1 + len(entry["cameras"])
            bridge_steps.verify_bodies(entry, bodies[cursor:end], strict=True)
            cursor = end
        for key, body in zip(keys, bodies, strict=True):
            path = staging / key
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(body)


def new_version_job(
    dataset_id: str, version_no: int, chunk_bytes: str, workers: int, selected_count: int = 0,
) -> None:
    prefix = records.dataset_prefix(dataset_id)
    staging = cache_root() / "staging" / f"{dataset_id}-v{version_no}"
    try:
        manifest = list(records.read_manifest(dataset_id))
        selected_count = len(manifest)
        _set_version(dataset_id, {**queued_version(dataset_id, version_no, chunk_bytes), "status": "running"})
        step = f"v{version_no}: downloading raw step objects from B2"
        status = _Throttle(prefix, step)
        status(0.0)
        stage_raw_files(
            manifest, staging, lambda f: status(0.6 * f, f"{step}: {f:.0%}"),
            raw_prefix=records.bridge_raw_prefix(dataset_id),
        )
        pack_version(dataset_id, version_no, manifest, chunk_bytes, workers, staging=staging)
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


def pack_version(did: str, version_no: int, manifest: list[dict], chunk_bytes: str, workers: int, *, staging: Path) -> dict:
    prefix, total = records.dataset_prefix(did), len(manifest)
    step = f"packing v{version_no} with LitData"
    records.set_status(prefix, "running", step, 0.6)

    def on_progress(done: int) -> None:
        fraction = 0.6 + 0.35 * done / max(total, 1)
        # Once every item is packed, the writer still closes its final chunk before any upload starts.
        text = f"all {total:,} items packed, closing the final chunk" if done >= total else _of(done, total, "items")
        records.set_status(prefix, "running", f"{step}: {text}", fraction, persist=False)

    def on_upload(done: int, chunks: int) -> None:
        # Chunks reach B2 only after packing, one by one, then the index.
        records.set_status(
            prefix, "running", f"{step}: uploading chunk {done:,} of {chunks:,} to B2", 0.95 + 0.05 * done / (chunks + 1),
            persist=False,
        )

    info = optimize_version(
        did, version_no, manifest, staging=staging,
        chunk_bytes=chunk_bytes, num_workers=workers, on_progress=on_progress, on_upload=on_upload,
    )
    _set_version(did, info)
    b2_bulk.invalidate_listing()
    records.set_status(prefix, "succeeded", f"v{version_no} ready: {info['chunk_count']} chunks", 1.0)
    return info
