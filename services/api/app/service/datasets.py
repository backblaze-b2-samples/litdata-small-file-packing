"""Dataset lifecycle: import BridgeData and pack v1, read, edit, re-pack, delete."""

import logging
import shutil
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor

from app.repo import b2_bulk, bridgedata
from app.repo.litdata_storage import cache_root
from app.service import jobs, records, reports, streaming
from app.service.bridge_import import BridgePreparation
from app.types.bridgedata import RLDS_UPLOAD_CONCURRENCY, BridgeShard
from app.types.datasets import (
    Dataset,
    DatasetCreate,
    DatasetList,
    DatasetUpdate,
    DatasetVersion,
    DeleteResult,
    JobRef,
    VersionCreate,
)

logger = logging.getLogger(__name__)


class DatasetError(Exception):
    status_code = 400

    def __init__(self, detail: str):
        self.detail = detail
        super().__init__(detail)


class DatasetNotFoundError(DatasetError):
    status_code = 404


class DatasetConflictError(DatasetError):
    status_code = 409


def to_model(record: dict) -> Dataset:
    return Dataset.model_validate(
        {**record, "status": records.get_status(records.dataset_prefix(record["dataset_id"]))}
    )


def require_record(dataset_id: str) -> dict:
    record = records.read_dataset(dataset_id) if records.valid_id(dataset_id) else None
    if record is None:
        raise DatasetNotFoundError(f"Dataset '{dataset_id}' not found")
    return record


def _ensure_idle(dataset_id: str) -> None:
    state = records.get_status(records.dataset_prefix(dataset_id)).state
    if state in ("queued", "running"):
        raise DatasetConflictError("A job is still running for this dataset; wait for it to finish")


def require_bridge_record(dataset_id: str) -> dict:
    record = require_record(dataset_id)
    if record["source"] != "bridgedata":
        raise DatasetConflictError("This legacy dataset can only be deleted")
    return record


def read_step_manifest(dataset_id: str) -> tuple[dict, ...]:
    try:
        return records.read_manifest(dataset_id)
    except records.UnsupportedManifest as error:
        raise DatasetConflictError(str(error)) from None


def select_shards(count: int) -> tuple[BridgeShard, ...]:
    catalog = bridgedata.load_shard_catalog()
    if not 1 <= count <= len(catalog):
        raise DatasetError(f"BridgeData shard count must be between 1 and {len(catalog)}")
    return catalog[:count]


def create_dataset(req: DatasetCreate) -> Dataset:
    dataset, _ = queue_bridge_dataset(req)
    return dataset


def queue_bridge_dataset(
    req: DatasetCreate, *, force_fresh: bool = False, upload_concurrency: int = RLDS_UPLOAD_CONCURRENCY,
    shards: tuple[BridgeShard, ...] | None = None,
) -> tuple[Dataset, Future[BridgePreparation | None]]:
    """Queue a verified RLDS import and pack the first version."""
    def finish(dataset_id, manifest, staging):
        return jobs.pack_version(dataset_id, 1, manifest, req.chunk_bytes, req.optimize_workers, staging=staging)

    return queue_rlds_dataset(
        req, finish, allow_download=True, force_fresh=force_fresh, upload_concurrency=upload_concurrency, shards=shards,
    )


def queue_rlds_dataset(
    req: DatasetCreate, finish: jobs.RldsCompletion, *, allow_download: bool = False,
    force_fresh: bool = False, upload_concurrency: int = RLDS_UPLOAD_CONCURRENCY,
    shards: tuple[BridgeShard, ...] | None = None,
) -> tuple[Dataset, Future[BridgePreparation | None]]:
    """Queue raw RLDS staging with a caller-supplied version completion operation."""
    if shards is None:
        shards = select_shards(req.shard_count)
    return _queue_creation(req, jobs.bridge_dataset_job, finish, shards, allow_download, force_fresh, upload_concurrency)


def _queue_creation(req: DatasetCreate, job: Callable, *job_args) -> tuple[Dataset, Future]:
    with _enqueue_lock:
        return _create_and_submit(req, job, *job_args)


def _create_and_submit(req: DatasetCreate, job: Callable, *job_args) -> tuple[Dataset, Future]:
    dataset_id = records.slugify(req.name)
    if not records.valid_id(dataset_id):
        raise DatasetError("Name must contain at least two letters or digits")
    if records.read_dataset(dataset_id) is not None:
        raise DatasetConflictError(f"A dataset named '{dataset_id}' already exists")
    record = {
        "dataset_id": dataset_id,
        "name": req.name.strip(),
        "description": req.description.strip(),
        "source": req.source,
        "raw_prefix": records.bridge_raw_prefix(dataset_id),
        "item_count": 0,
        "created_at": records.now().isoformat(),
        "versions": [jobs.queued_version(dataset_id, 1, req.chunk_bytes)],
    }
    records.write_dataset(record)
    prefix = records.dataset_prefix(dataset_id)
    records.set_status(prefix, "queued", "waiting for the job worker", 0.0)
    ref = JobRef(kind="dataset", id=dataset_id, label=f"pack {dataset_id} v1")
    future = jobs.submit(
        job, record, req.chunk_bytes, *job_args,
        prefix=prefix, ref=ref,
    )
    logger.info("BridgeData dataset queued: %s", dataset_id)
    return to_model(record), future


def list_datasets(cursor: str | None = None, limit: int = 50) -> DatasetList:
    ids = sorted(i for i in b2_bulk.list_child_prefixes(records.optimized_root()) if records.valid_id(i))
    if cursor:
        ids = [i for i in ids if i > cursor]
    page, more = ids[:limit], len(ids) > limit
    def load(dataset_id: str) -> Dataset | None:
        # Record and status.json together, so a page of N datasets is N overlapping reads, not N serial status GETs.
        record = records.read_dataset(dataset_id)
        return to_model(record) if record else None

    with ThreadPoolExecutor(max_workers=16) as pool:
        found = [d for d in pool.map(load, page) if d]
    return DatasetList(items=found, next_cursor=page[-1] if more and page else None)


def get_dataset(dataset_id: str) -> Dataset:
    return to_model(require_record(dataset_id))


def update_dataset(dataset_id: str, req: DatasetUpdate) -> Dataset:
    require_bridge_record(dataset_id)

    def change(record: dict) -> None:
        if req.name is not None:
            record["name"] = req.name.strip()
        if req.description is not None:
            record["description"] = req.description.strip()

    updated = records.update_dataset(dataset_id, change)
    if updated is None:
        raise DatasetNotFoundError(f"Dataset '{dataset_id}' not found")
    return to_model(updated)


# Enqueue bookkeeping written off the request path (see create_version).
_bookkeeping = ThreadPoolExecutor(max_workers=1, thread_name_prefix="enqueue-write")
_enqueue_lock = threading.Lock()


def _add_queued_version(dataset_id: str, queued: dict) -> None:
    """Show the queued row in dataset.json. Idempotent: the job may already have written its own row."""
    def change(record: dict) -> None:
        if not any(v["version"] == queued["version"] for v in record["versions"]):
            record["versions"].append(queued)

    try:
        records.update_dataset(dataset_id, change)
    except Exception:  # the job writes its own version row when it starts
        logger.warning("Could not record queued v%d of %s", queued["version"], dataset_id, exc_info=True)


def create_version(dataset_id: str, req: VersionCreate) -> DatasetVersion:
    """Validate, mark queued in memory, return 202. The B2 writes (the queued
    version row; the status the job persists when it starts) happen off the
    request path: under bulk load each B2 PUT took seconds, and the dialog sat
    on a disabled "Queuing..." button for ~8 s waiting for them."""
    record = require_bridge_record(dataset_id)
    prefix = records.dataset_prefix(dataset_id)
    with _enqueue_lock:  # two fast clicks must not both pass the idle check
        _ensure_idle(dataset_id)
        manifest = read_step_manifest(dataset_id)
        if not manifest and not any(v["status"] == "succeeded" for v in record["versions"]):
            raise DatasetConflictError("The dataset has no raw manifest yet")
        version_no = max((v["version"] for v in record["versions"]), default=0) + 1
        queued = jobs.queued_version(dataset_id, version_no, req.chunk_bytes)
        records.set_status(prefix, "queued", f"v{version_no} waiting for the job worker", 0.0, persist=False)
    _bookkeeping.submit(_add_queued_version, dataset_id, queued)
    ref = JobRef(kind="dataset", id=dataset_id, label=f"pack {dataset_id} v{version_no}")
    selected_count = record["item_count"]
    jobs.submit(
        jobs.new_version_job, dataset_id, version_no, req.chunk_bytes, req.optimize_workers, selected_count,
        prefix=prefix, ref=ref,
    )
    return DatasetVersion.model_validate(queued)


def owned_raw_prefixes(record: dict) -> list[str]:
    """Raw prefixes this dataset created (one per robot). Adopted raw prefixes are never owned."""
    if record["source"] == "bridgedata":
        return [records.bridge_raw_prefix(record["dataset_id"])]
    if record["source"] != "synthetic":
        return []
    base = records.raw_root() + record["dataset_id"]
    return [f"{base}-r{r:02d}/" for r in range(1, record["robots"] + 1)]


def delete_dataset(dataset_id: str) -> DeleteResult:
    """Delete the record, its versions, its own raw files and its runs, each by exact prefix."""
    record = require_record(dataset_id)
    _ensure_idle(dataset_id)
    deleted = 0
    runs = [r for r in reports.read_reports(reports.list_run_ids()) if r.get("dataset_id") == dataset_id]
    for run in runs:
        deleted += b2_bulk.delete_prefix(records.report_prefix(run["run_id"]))
    for prefix in owned_raw_prefixes(record):
        deleted += b2_bulk.delete_prefix(prefix)
    deleted += b2_bulk.delete_prefix(records.dataset_prefix(dataset_id))
    records.forget_status(records.dataset_prefix(dataset_id))
    records.read_manifest.cache_clear()
    streaming.forget_dataset(dataset_id)
    for purpose in ("inspect", "bench", "train"):
        shutil.rmtree(cache_root() / purpose / dataset_id, ignore_errors=True)
    logger.info("Dataset deleted: %s (%d objects)", dataset_id, deleted)
    return DeleteResult(deleted_objects=deleted)
