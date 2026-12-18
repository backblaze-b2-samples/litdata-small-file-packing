"""Pack small raw files into LitData chunks on B2 with LitData's own `optimize`.

`pack_item` runs inside LitData's spawned worker processes, so it is a
top-level function in a module that imports `repo.litdata_storage` (which
re-applies the boto3-only transport in each worker).
"""

import functools
import json
import logging
import os
import tempfile
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path

from litdata import optimize
from litdata.streaming.serializers import BytesSerializer, IntegerSerializer, StringSerializer
from litdata.streaming.writer import BinaryWriter

from app.repo import b2_bulk
from app.repo.litdata_storage import (
    dataset_uri,
    litdata_version,
    storage_options,
    version_prefix,
)
from app.service import records
from app.service.bridge_import import verified_frame
from app.service.sensors import item_sha256

logger = logging.getLogger(__name__)

CHUNK_BYTES = {"4MB": "4MB", "16MB": "16MB", "64MB": "64MB"}
BRIDGE_ITEM_FORMAT = ("bytes", "int", "str", "str", "int", "str", "str", "int", "str")
_packed_count = 0  # items packed by this (worker) process


def _report_packed(progress_dir: str) -> None:
    """Each worker process writes its own running count to `<progress_dir>/<pid>`.

    LitData's `optimize(verbose=False)` exposes no progress hook, and the
    workers are spawned processes, so a file per worker is the boring way to
    let the job thread count items while optimize runs.
    """
    global _packed_count
    _packed_count += 1
    # One tiny local write per item: cheap next to packing it, and the last
    # items count at once instead of waiting for a round batch.
    path = Path(progress_dir) / str(os.getpid())
    tmp = path.with_suffix(".tmp")
    tmp.write_text(str(_packed_count))
    tmp.replace(path)


def items_packed(progress_dir: str) -> int:
    """Items the optimize workers have packed so far."""
    root = Path(progress_dir)
    if not root.is_dir():
        return 0
    total = 0
    for path in root.iterdir():
        if path.suffix != ".tmp":
            try:
                total += int(path.read_text() or 0)
            except (OSError, ValueError):
                continue
    return total


def read_raw_files(entry: dict, source: str, staging_dir: str | None) -> tuple[bytes, bytes, bytes]:
    """The three files of one manifest entry, from local staging or from B2."""
    keys = entry["keys"]
    if source == "local":
        root = Path(staging_dir or ".")
        return tuple((root / key).read_bytes() for key in keys)  # type: ignore[return-value]
    return tuple(b2_bulk.get_many(keys, concurrency=3))  # type: ignore[return-value]


def pack_item(entry: dict, source: str = "local", staging_dir: str | None = None, progress_dir: str | None = None) -> dict:
    """LitData `fn`: one manifest entry -> one chunk item (the original file bytes).

    Storing the bytes as-is (not decoded arrays) keeps the packed item
    byte-identical to the small files, so every read can recompute the raw
    manifest's sha256 and prove the round trip. Decoding happens on read.
    """
    if "raw_key" in entry:
        if source != "local" or staging_dir is None:
            raise ValueError("BridgeData packing requires local staging")
        image = verified_frame(entry, Path(staging_dir))
        return {
            "image": image,
            "index": int(entry["index"]),
            "upstream_path": str(entry["upstream_path"]),
            "episode": str(entry["episode"]),
            "step": int(entry["step"]),
            "task": str(entry["task"]),
            "raw_key": str(entry["raw_key"]),
            "byte_size": int(entry["byte_size"]),
            "sha256": str(entry["sha256"]),
        }
    frame_png, lidar_npy, telemetry_json = read_raw_files(entry, source, staging_dir)
    digest = item_sha256(frame_png, lidar_npy, telemetry_json)
    if entry.get("sha256") and digest != entry["sha256"]:
        raise ValueError(f"item {entry['index']}: raw files changed since the manifest was written")
    if progress_dir:
        _report_packed(progress_dir)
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
    on_progress: Callable[[int], None] | None = None,
) -> dict:
    """Run LitData `optimize` into `optimized/<id>/v<n>/` and write `version.json`.

    `on_progress(items_packed)` is called about once a second while optimize runs.
    """
    if manifest and "raw_key" in manifest[0]:
        if source != "local" or staging_dir is None:
            raise ValueError("BridgeData packing requires local staging")
        return _pack_bridge_version(
            dataset_id, version_no, manifest, Path(staging_dir), chunk_bytes, num_workers, on_progress,
        )
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="litpack-progress-") as progress_dir:
        done = threading.Event()

        def watch() -> None:
            while not done.wait(1.0):
                on_progress(items_packed(progress_dir))  # type: ignore[misc]

        watcher = threading.Thread(target=watch, daemon=True) if on_progress else None
        if watcher:
            watcher.start()
        try:
            optimize(
                fn=functools.partial(pack_item, source=source, staging_dir=staging_dir, progress_dir=progress_dir),
                inputs=list(manifest),
                output_dir=dataset_uri(dataset_id, version_no),
                chunk_bytes=CHUNK_BYTES[chunk_bytes],
                num_workers=num_workers,
                storage_options=storage_options(),
                reorder_files=False,
                start_method="spawn",
                verbose=False,
            )
        finally:
            done.set()
            if watcher:
                watcher.join()
    seconds = round(time.perf_counter() - started, 3)
    return write_version_record(dataset_id, version_no, chunk_bytes, seconds)


def _pack_bridge_version(
    dataset_id: str, version_no: int, manifest: list[dict], staging: Path, chunk_bytes: str,
    workers: int, on_progress: Callable[[int], None] | None,
) -> dict:
    """Serialize locally, then publish chunks before the index through the B2 boundary."""
    started = time.perf_counter()
    prefix = version_prefix(dataset_id, version_no)
    with tempfile.TemporaryDirectory(prefix="bridge-chunks-", dir=staging) as directory:
        output = Path(directory)
        writer = BinaryWriter(
            cache_dir=directory, chunk_bytes=CHUNK_BYTES[chunk_bytes],
            serializers={"bytes": BytesSerializer(), "int": IntegerSerializer(), "str": StringSerializer()},
        )
        read_item = functools.partial(pack_item, source="local", staging_dir=str(staging))
        position = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for batch in batched(manifest, 32):
                for item in pool.map(read_item, batch):
                    writer.add_item(position, item)
                    position += 1
                    if on_progress:
                        on_progress(position)
        writer.done()
        # There is one writer. Its worker index already has the final index schema.
        index_body = next(output.glob("*.index.json")).read_bytes()
        index = json.loads(index_body)
        chunks = index["chunks"]
        total = sum(chunk["chunk_size"] for chunk in chunks)
        if tuple(index["config"]["data_format"]) != BRIDGE_ITEM_FORMAT or total != len(manifest):
            raise RuntimeError("LitData produced an incomplete or unexpected BridgeData index")
        byte_count = 0
        for chunk in chunks:
            filename = chunk["filename"]
            body = (output / filename).read_bytes()
            b2_bulk.put_bytes(prefix + filename, body, "application/octet-stream")
            byte_count += len(body)
        b2_bulk.put_bytes(records.index_key(dataset_id, version_no), index_body, "application/json")
    return _write_version_record(
        dataset_id, version_no, chunk_bytes, time.perf_counter() - started, len(chunks), total, byte_count,
    )


def write_version_record(dataset_id: str, version_no: int, chunk_bytes: str, seconds: float) -> dict:
    index = b2_bulk.get_json(records.index_key(dataset_id, version_no)) or {}
    chunks = index.get("chunks", []) if isinstance(index, dict) else []
    objects = b2_bulk.list_prefix(version_prefix(dataset_id, version_no))
    return _write_version_record(
        dataset_id, version_no, chunk_bytes, seconds, len(chunks),
        sum(int(c.get("chunk_size", 0)) for c in chunks), sum(o["Size"] for o in objects),
    )


def _write_version_record(
    dataset_id: str, version_no: int, chunk_bytes: str, seconds: float,
    chunk_count: int, item_count: int, byte_count: int,
) -> dict:
    info = {
        "version": version_no,
        "uri": dataset_uri(dataset_id, version_no),
        "status": "succeeded",
        "chunk_bytes": chunk_bytes,
        "chunk_count": chunk_count,
        "item_count": item_count,
        "bytes": byte_count,
        "litdata_version": litdata_version(),
        "optimize_seconds": seconds,
        "created_at": records.now().isoformat(),
    }
    b2_bulk.put_json(records.version_key(dataset_id, version_no), info)
    logger.info("Optimized %s v%d: %d chunks, %d items", dataset_id, version_no, info["chunk_count"], info["item_count"])
    return info
