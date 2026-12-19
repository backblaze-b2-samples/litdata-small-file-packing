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
from pathlib import Path
from tempfile import TemporaryDirectory

from app.repo import b2_bulk, bridgedata
from app.repo.litdata_storage import cache_root, dataset_uri
from app.service import bridge_import, records
from app.service.packing import optimize_version
from app.types.bridgedata import DEFAULT_SHARD_COUNT, BridgeStepManifestItem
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

type RldsCompletion = Callable[[str, list[BridgeStepManifestItem], Path], None]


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
        records.set_status(prefix, "running", f"writing the item manifest to B2 ({selected_count} items)", 0.6)
        records.write_manifest(did, manifest)
        started = time.perf_counter()
        info = _pack(did, 1, manifest, chunk_bytes, workers, staging=staging)
        pack = bridge_import.StageTiming(time.perf_counter() - started, info["bytes"], info["chunk_count"])
        return bridge_import.BridgePreparation(inventory, download, upload, pack)
    except Exception as e:
        _fail_bridge_import(did, chunk_bytes, e, selected_count)
        raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def rlds_dataset_job(
    record: dict, chunk_bytes: str, finish: RldsCompletion, allow_download: bool,
) -> None:
    """Prepare the raw step layout and hand it to the version completion operation."""
    did = record["dataset_id"]
    prefix = records.dataset_prefix(did)
    selected_count = 0
    try:
        shards = bridgedata.load_shard_catalog()[:DEFAULT_SHARD_COUNT]
        selected_count = sum(shard.steps for shard in shards)
        if not selected_count:
            raise bridgedata.BridgeDataError("BridgeData shard selection contains no steps")
        records.set_job_starting(prefix)
        _set_version(did, {**queued_version(did, 1, chunk_bytes), "status": "running"})
        staging_root = cache_root() / "staging"
        staging_root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=f"{did}-", dir=staging_root) as directory:
            staging = Path(directory)
            progress = _Throttle(prefix, "staging BridgeData RLDS steps")
            progress(0.0)
            local_shards = ((shard, bridgedata.download_shard(shard, allow_download=allow_download)) for shard in shards)
            manifest = bridge_import.stage_rlds_steps(
                local_shards, did, staging, lambda n: progress(0.45 * n / selected_count),
            )
            bridge_import.upload_rlds_steps(manifest, did, staging, _Throttle(prefix, "uploading BridgeData RLDS objects to B2"))
            records.set_status(prefix, "running", f"writing the step manifest to B2 ({selected_count} steps)", 0.6)
            records.write_manifest(did, manifest)
            records.update_dataset(did, lambda r: r.update(item_count=selected_count))
            finish(did, manifest, staging)
    except Exception as e:
        _fail_bridge_import(did, chunk_bytes, e, selected_count)
        raise


def stage_raw_files(
    manifest: list[dict], staging: Path, status: Callable[[float], None], *, raw_prefix: str,
) -> None:
    """Download the original JPEGs to local staging in bounded concurrent batches."""
    for start in range(0, len(manifest), 500):
        keys = [bridge_import.manifest_key(entry, raw_prefix) for entry in manifest[start : start + 500]]
        bodies = b2_bulk.get_many(
            keys, concurrency=32, on_done=lambda n, offset=start: status((offset + n) / len(manifest)),
        )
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
        step = f"v{version_no}: downloading raw files from B2"
        status = _Throttle(prefix, step)
        status(0.0)
        stage_raw_files(
            manifest, staging, lambda f: status(0.6 * f, f"{step}: {_of(round(f * len(manifest)), len(manifest), 'items')}"),
            raw_prefix=records.bridge_raw_prefix(dataset_id),
        )
        _pack(dataset_id, version_no, manifest, chunk_bytes, workers, staging=staging)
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


def _pack(did: str, version_no: int, manifest: list[dict], chunk_bytes: str, workers: int, *, staging: Path) -> dict:
    prefix, total = records.dataset_prefix(did), len(manifest)
    step = f"packing v{version_no} with LitData"
    records.set_status(prefix, "running", step, 0.6)

    def on_progress(done: int) -> None:
        fraction = 0.6 + 0.35 * done / max(total, 1)
        # Once every item is packed, the writer still uploads its last chunk and index.
        text = f"all {total:,} items packed, writing the last chunk and index" if done >= total else _of(done, total, "items")
        records.set_status(prefix, "running", f"{step}: {text}", fraction, persist=False)

    info = optimize_version(
        did, version_no, manifest, staging=staging,
        chunk_bytes=chunk_bytes, num_workers=workers, on_progress=on_progress,
    )
    _set_version(did, info)
    b2_bulk.invalidate_listing()
    records.set_status(prefix, "succeeded", f"v{version_no} ready: {info['chunk_count']} chunks", 1.0)
    return info
