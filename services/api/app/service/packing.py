"""Pack small raw files into LitData chunks on B2 with LitData's own `optimize`.

`pack_item` runs inside LitData's spawned worker processes, so it is a
top-level function in a module that imports `repo.litdata_storage` (which
re-applies the boto3-only transport in each worker).
"""

import functools
import logging
import time
from pathlib import Path

from litdata import optimize

from app.repo import b2_bulk
from app.repo.litdata_storage import (
    dataset_uri,
    litdata_version,
    storage_options,
    version_prefix,
)
from app.service import records
from app.service.sensors import item_sha256

logger = logging.getLogger(__name__)

CHUNK_BYTES = {"4MB": "4MB", "16MB": "16MB", "64MB": "64MB"}


def read_raw_files(entry: dict, source: str, staging_dir: str | None) -> tuple[bytes, bytes, bytes]:
    """The three files of one manifest entry, from local staging or from B2."""
    keys = entry["keys"]
    if source == "local":
        root = Path(staging_dir or ".")
        return tuple((root / key).read_bytes() for key in keys)  # type: ignore[return-value]
    return tuple(b2_bulk.get_many(keys, concurrency=3))  # type: ignore[return-value]


def pack_item(entry: dict, source: str = "local", staging_dir: str | None = None) -> dict:
    """LitData `fn`: one manifest entry -> one chunk item (the original file bytes).

    Storing the bytes as-is (not decoded arrays) keeps the packed item
    byte-identical to the small files, so every read can recompute the raw
    manifest's sha256 and prove the round trip. Decoding happens on read.
    """
    frame_png, lidar_npy, telemetry_json = read_raw_files(entry, source, staging_dir)
    digest = item_sha256(frame_png, lidar_npy, telemetry_json)
    if entry.get("sha256") and digest != entry["sha256"]:
        raise ValueError(f"item {entry['index']}: raw files changed since the manifest was written")
    return {
        "index": int(entry["index"]),
        "frame_png": frame_png,
        "lidar_npy": lidar_npy,
        "telemetry_json": telemetry_json,
        "label": int(entry["label"]),
        "sha256": digest,
    }


def optimize_version(
    dataset_id: str,
    version_no: int,
    manifest: list[dict],
    *,
    source: str,
    staging_dir: str | None,
    chunk_bytes: str,
    num_workers: int,
) -> dict:
    """Run LitData `optimize` into `optimized/<id>/v<n>/` and write `version.json`."""
    started = time.perf_counter()
    optimize(
        fn=functools.partial(pack_item, source=source, staging_dir=staging_dir),
        inputs=list(manifest),
        output_dir=dataset_uri(dataset_id, version_no),
        chunk_bytes=CHUNK_BYTES[chunk_bytes],
        num_workers=num_workers,
        storage_options=storage_options(),
        reorder_files=False,
        start_method="spawn",
        verbose=False,
    )
    seconds = round(time.perf_counter() - started, 3)
    return write_version_record(dataset_id, version_no, chunk_bytes, seconds)


def write_version_record(dataset_id: str, version_no: int, chunk_bytes: str, seconds: float) -> dict:
    index = b2_bulk.get_json(records.index_key(dataset_id, version_no)) or {}
    chunks = index.get("chunks", []) if isinstance(index, dict) else []
    objects = b2_bulk.list_prefix(version_prefix(dataset_id, version_no))
    info = {
        "version": version_no,
        "uri": dataset_uri(dataset_id, version_no),
        "status": "succeeded",
        "chunk_bytes": chunk_bytes,
        "chunk_count": len(chunks),
        "item_count": sum(int(c.get("chunk_size", 0)) for c in chunks),
        "bytes": sum(o["Size"] for o in objects),
        "litdata_version": litdata_version(),
        "optimize_seconds": seconds,
        "created_at": records.now().isoformat(),
    }
    b2_bulk.put_json(records.version_key(dataset_id, version_no), info)
    logger.info("Optimized %s v%d: %d chunks, %d items", dataset_id, version_no, info["chunk_count"], info["item_count"])
    return info
