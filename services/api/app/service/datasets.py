"""Dataset lifecycle: create (generate or adopt raw files, then pack v1), read, edit, re-pack, delete."""

import logging
import shutil
import threading
from concurrent.futures import Future, ThreadPoolExecutor

from app.repo import b2_bulk
from app.repo.litdata_storage import cache_root
from app.service import jobs, records, reports, streaming
from app.service.bridge_import import BridgeImport, BridgePreparation
from app.types.datasets import (
    LABELS,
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


def _validated_raw_prefix(raw_prefix: str | None) -> str:
    prefix = (raw_prefix or "").strip()
    if prefix and not prefix.endswith("/"):
        prefix += "/"
    if not prefix or not records.inside_root(prefix) or not prefix.startswith(records.raw_root()):
        raise DatasetError(f"raw_prefix must sit inside {records.raw_root()} (the sample's raw root)")
    return prefix


def requested_item_count(req: DatasetCreate) -> int:
    return req.item_count if req.source == "synthetic" else 0


def create_dataset(req: DatasetCreate) -> Dataset:
    dataset, _ = _queue_creation(req, BridgeImport())
    return dataset


def queue_bridge_dataset(req: DatasetCreate, options: BridgeImport) -> tuple[Dataset, Future[BridgePreparation | None]]:
    """Queue an explicitly selected BridgeData import for preparation or verification."""
    if req.source != "bridgedata":
        raise DatasetError("BridgeData preparation requires the bridgedata source")
    return _queue_creation(req, options)


def _queue_creation(req: DatasetCreate, bridge: BridgeImport) -> tuple[Dataset, Future]:
    with _enqueue_lock:
        return _create_and_submit(req, bridge)


def _create_and_submit(req: DatasetCreate, bridge: BridgeImport) -> tuple[Dataset, Future]:
    dataset_id = records.slugify(req.name)
    if not records.valid_id(dataset_id):
        raise DatasetError("Name must contain at least two letters or digits")
    if records.read_dataset(dataset_id) is not None:
        raise DatasetConflictError(f"A dataset named '{dataset_id}' already exists")
    if req.source == "bridgedata":
        raw_prefix = records.bridge_raw_prefix(dataset_id)
    elif req.source == "synthetic":
        raw_prefix = records.synthetic_raw_prefix(dataset_id)
    else:
        raw_prefix = _validated_raw_prefix(req.raw_prefix)
    record = {
        "dataset_id": dataset_id,
        "name": req.name.strip(),
        "description": req.description.strip(),
        "source": req.source,
        "raw_prefix": raw_prefix,
        "item_count": requested_item_count(req),
        "robots": req.robots,
        "sessions_per_robot": req.sessions_per_robot,
        "seed": req.seed,
        "labels": list(LABELS),
        "created_at": records.now().isoformat(),
        "versions": [jobs.queued_version(dataset_id, 1, req.chunk_bytes)],
    }
    records.write_dataset(record)
    prefix = records.dataset_prefix(dataset_id)
    records.set_status(prefix, "queued", "waiting for the job worker", 0.0)
    ref = JobRef(kind="dataset", id=dataset_id, label=f"pack {dataset_id} v1")
    job, args = (
        (jobs.bridge_dataset_job, (bridge,)) if req.source == "bridgedata" else (jobs.create_dataset_job, ())
    )
    future = jobs.submit(job, record, req.chunk_bytes, req.optimize_workers, *args, prefix=prefix, ref=ref)
    logger.info("Dataset queued: %s (%s, %d items)", dataset_id, req.source, record["item_count"])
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
    require_record(dataset_id)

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
    record = require_record(dataset_id)
    prefix = records.dataset_prefix(dataset_id)
    with _enqueue_lock:  # two fast clicks must not both pass the idle check
        _ensure_idle(dataset_id)
        if not any(v["status"] == "succeeded" for v in record["versions"]) and not records.read_manifest(dataset_id):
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
