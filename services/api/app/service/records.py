"""Key layout and JSON records in B2: the sample's only state store.

    <root>raw/<robot>/<session>/<item>.png|.npy|.json
    <root>optimized/<dataset_id>/dataset.json | raw-manifest.jsonl | status.json
    <root>optimized/<dataset_id>/v<n>/chunk-*.bin | index.json | version.json
    <root>reports/<run-id>/report.json | metrics.jsonl | checkpoint.pt | status.json

Job status is also mirrored in memory so the UI's 2-second poll does not
re-read B2 while a job in this process is running; B2 stays the durable copy.
"""

import json
import re
import threading
from datetime import UTC, datetime
from functools import lru_cache

from app.config import settings
from app.repo import b2_bulk
from app.repo.litdata_storage import key_prefix, version_prefix
from app.types.datasets import JobState, JobStatus

_SLUG_RE = re.compile(r"[^a-z0-9]+")
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,48}[a-z0-9]$")


def slugify(name: str) -> str:
    return _SLUG_RE.sub("-", name.lower()).strip("-")[:50].strip("-")


def valid_id(value: str) -> bool:
    return bool(_ID_RE.match(value))


def now() -> datetime:
    return datetime.now(UTC)


# --- keys -----------------------------------------------------------------

def raw_root() -> str:
    return key_prefix("raw")


def synthetic_raw_prefix(dataset_id: str) -> str:
    """All robots of a synthetic dataset share `<root>raw/<dataset_id>-r`."""
    return f"{raw_root()}{dataset_id}-r"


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


def inside_root(prefix: str) -> bool:
    root = settings.sample_root
    return prefix.startswith(root) and ".." not in prefix and len(prefix) > len(root)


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


def write_manifest(dataset_id: str, entries: list[dict]) -> None:
    body = "\n".join(json.dumps(e, separators=(",", ":")) for e in entries) + "\n"
    b2_bulk.put_bytes(manifest_key(dataset_id), body.encode(), "application/x-ndjson")
    read_manifest.cache_clear()


@lru_cache(maxsize=8)
def read_manifest(dataset_id: str) -> tuple[dict, ...]:
    body = b2_bulk.get_bytes(manifest_key(dataset_id))
    if body is None:
        return ()
    return tuple(json.loads(line) for line in body.decode().splitlines() if line.strip())


# --- job status ------------------------------------------------------------

_status_lock = threading.Lock()
_live_status: dict[str, JobStatus] = {}


def set_status(
    prefix: str, state: JobState, step: str, progress: float = 0.0, message: str | None = None
) -> JobStatus:
    status = JobStatus(
        state=state, step=step, progress=max(0.0, min(progress, 1.0)), message=message, updated_at=now()
    )
    with _status_lock:
        _live_status[prefix] = status
    b2_bulk.put_json(prefix + "status.json", status.model_dump(mode="json"))
    return status


def get_status(prefix: str) -> JobStatus:
    with _status_lock:
        live = _live_status.get(prefix)
    if live is not None:
        return live
    data = b2_bulk.get_json(prefix + "status.json")
    if isinstance(data, dict):
        return JobStatus.model_validate(data)
    return JobStatus(state="succeeded", step="idle", progress=1.0, updated_at=now())


def forget_status(prefix: str) -> None:
    with _status_lock:
        _live_status.pop(prefix, None)
