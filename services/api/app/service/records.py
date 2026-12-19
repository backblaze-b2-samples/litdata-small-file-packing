"""Key layout and JSON records in B2: the sample's only state store.

    <root>raw/<robot>/<session>/<item>.png|.npy|.json
    <root>raw/bridgedata/<dataset_id>/<upstream_path>.jpg
    <root>raw/bridgedata/<dataset_id>/<shard>/<record>/<step>/image_N.jpg | step.json
    <root>optimized/<dataset_id>/dataset.json | raw-manifest.jsonl | status.json
    <root>optimized/<dataset_id>/v<n>/chunk-*.bin | index.json | version.json
    <root>reports/<run-id>/report.json | metrics.jsonl | checkpoint.pt | status.json

Job status is also mirrored in memory so the UI's 2-second poll does not
re-read B2 while a job in this process is running; B2 stays the durable copy.
"""

import json
import re
import threading
from collections.abc import Sequence
from datetime import UTC, datetime
from functools import lru_cache

from app.repo import b2_bulk
from app.repo.litdata_storage import key_prefix, version_prefix
from app.types.bridgedata import BridgeManifestItem, BridgeStepManifestItem
from app.types.datasets import JobRef, JobState, JobStatus
from app.types.errors import StorageAccessDeniedDetail

_SLUG_RE = re.compile(r"[^a-z0-9]+")
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,48}[a-z0-9]$")


def slugify(name: str) -> str:
    return _SLUG_RE.sub("-", name.lower()).strip("-")[:50].strip("-")


def valid_id(value: str) -> bool:
    return bool(_ID_RE.fullmatch(value))


def now() -> datetime:
    return datetime.now(UTC)


# --- keys -----------------------------------------------------------------

def raw_root() -> str:
    return key_prefix("raw")


def bridge_raw_prefix(dataset_id: str) -> str:
    return key_prefix("raw", "bridgedata", dataset_id)


def bridge_step_prefix(raw_prefix: str, shard: int, record: int, step: int) -> str:
    if not 0 <= record < 100_000 or not 0 <= step < 10_000:
        raise ValueError("BridgeData record or step ordinal is out of range")
    return f"{raw_prefix}{shard:05d}/{record:05d}/{step:04d}/"


def dataset_prefix(dataset_id: str) -> str:
    return key_prefix("optimized", dataset_id)


def dataset_key(dataset_id: str) -> str:
    return dataset_prefix(dataset_id) + "dataset.json"


def manifest_key(dataset_id: str) -> str:
    return dataset_prefix(dataset_id) + "raw-manifest.jsonl"


def version_key(dataset_id: str, version_no: int) -> str:
    return version_prefix(dataset_id, version_no) + "version.json"


def index_key(dataset_id: str, version_no: int) -> str:
    return version_prefix(dataset_id, version_no) + "index.json"


def reports_root() -> str:
    return key_prefix("reports")


def optimized_root() -> str:
    return key_prefix("optimized")


def report_prefix(run_id: str) -> str:
    return key_prefix("reports", run_id)



# --- dataset record and manifest -------------------------------------------

def read_dataset(dataset_id: str) -> dict | None:
    data = b2_bulk.get_json(dataset_key(dataset_id))
    return data if isinstance(data, dict) else None


def write_dataset(record: dict) -> None:
    b2_bulk.put_json(dataset_key(record["dataset_id"]), record)


_record_lock = threading.Lock()


def update_dataset(dataset_id: str, change) -> dict | None:
    """Read-modify-write `dataset.json` under a process lock (jobs and PATCH both edit it)."""
    with _record_lock:
        record = read_dataset(dataset_id)
        if record is None:
            return None
        change(record)
        write_dataset(record)
        return record


def write_manifest(dataset_id: str, entries: Sequence[BridgeManifestItem | BridgeStepManifestItem]) -> None:
    body = "\n".join(json.dumps(e, separators=(",", ":")) for e in entries) + "\n"
    b2_bulk.put_bytes(manifest_key(dataset_id), body.encode(), "application/x-ndjson")
    read_manifest.cache_clear()


class UnsupportedManifest(RuntimeError):
    """A dataset whose raw object layout predates RLDS step manifests."""


@lru_cache(maxsize=8)
def read_manifest(dataset_id: str) -> tuple[dict, ...]:
    body = b2_bulk.get_bytes(manifest_key(dataset_id))
    if body is None:
        return ()
    entries = tuple(json.loads(line) for line in body.decode().splitlines() if line.strip())
    if any("upstream_path" in entry for entry in entries):
        raise UnsupportedManifest("This legacy loose-JPEG dataset can only be deleted. Import RLDS shards to create a new dataset.")
    return entries


# --- job status ------------------------------------------------------------

_status_lock = threading.Lock()
_live_status: dict[str, JobStatus] = {}


def set_status(
    prefix: str, state: JobState, step: str, progress: float = 0.0, message: str | None = None,
    *, error: StorageAccessDeniedDetail | None = None, persist: bool = True, mirror: bool = True,
) -> JobStatus:
    """Record a job's status in memory (what the polling UI reads) and, by default, in B2.

    `persist=False` skips the B2 write, for progress ticks inside a timed loop.
    `mirror=False` skips the memory copy, for a background write of an older
    snapshot that must not rewind the newer status already in memory.
    """
    status = JobStatus(
        state=state, step=step, progress=max(0.0, min(progress, 1.0)), message=message, error=error, updated_at=now()
    )
    if mirror:
        with _status_lock:
            _live_status[prefix] = status
    if persist:
        b2_bulk.put_json(prefix + "status.json", status.model_dump(mode="json"))
    return status


# The single job worker's queue (jobs.submit fills it): prefixes waiting, in
# order, and the job running now. Read-time only; never persisted.
_pending: list[tuple[str, JobRef]] = []
_running: JobRef | None = None


def job_queued(prefix: str, ref: JobRef) -> None:
    with _status_lock:
        _pending.append((prefix, ref))


def job_started(prefix: str | None) -> None:
    """The worker picked up `prefix`'s job: it leaves the queue and shows as running at once."""
    global _running
    with _status_lock:
        entry = next((e for e in _pending if e[0] == prefix), None)
        if entry is not None:
            _pending.remove(entry)
        _running = entry[1] if entry else None
    if entry is not None:
        set_job_starting(entry[0], persist=False)


def set_job_starting(prefix: str, *, persist: bool = True) -> None:
    """Jobs persist their start inside their own failure handler."""
    set_status(prefix, "running", "starting", persist=persist)


def job_finished() -> None:
    global _running
    with _status_lock:
        _running = None


def _with_queue(prefix: str, status: JobStatus) -> JobStatus:
    if status.state != "queued":
        return status
    with _status_lock:
        ahead = next((i for i, (p, _) in enumerate(_pending) if p == prefix), None)
        if ahead is None:
            return status
        running = _running
        return status.model_copy(
            update={"queue_position": ahead + (1 if running else 0), "waiting_behind": running}
        )


def get_status(prefix: str) -> JobStatus:
    with _status_lock:
        live = _live_status.get(prefix)
    if live is not None:
        return _with_queue(prefix, live)
    data = b2_bulk.get_json(prefix + "status.json")
    if isinstance(data, dict):
        return JobStatus.model_validate(data)
    return JobStatus(state="succeeded", step="idle", progress=1.0, updated_at=now())


def forget_status(prefix: str) -> None:
    with _status_lock:
        _live_status.pop(prefix, None)
