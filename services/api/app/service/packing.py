"""Pack verified BridgeData RLDS steps into LitData chunks in manifest order."""

import functools
import json
import logging
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path

from litdata.streaming.serializers import (
    BytesSerializer,
    FloatSerializer,
    IntegerSerializer,
    StringSerializer,
)
from litdata.streaming.writer import BinaryWriter

from app.repo import b2_bulk
from app.repo.litdata_storage import dataset_uri, litdata_version, version_prefix
from app.service import bridge_steps, records
from app.service.packed_index import validate_index
from app.types.bridgedata import BRIDGE_ITEM_SCHEMA, CAMERA_SLOTS, STEP_FLAGS, STEP_PROVENANCE

logger = logging.getLogger(__name__)
CHUNK_BYTES = {f"{size}MB": size * 1024 * 1024 for size in (4, 16, 64)}


def pack_item(entry: dict, staging: Path) -> dict:
    objects = bridge_steps.step_objects(entry)
    bodies = [(staging / obj["key"]).read_bytes() for _, obj in objects]
    bridge_steps.verify_bodies(entry, bodies, strict=True)
    raw_json, *jpegs = bodies
    metadata = json.loads(raw_json)
    slots = [camera["slot"] for camera in entry["cameras"]]
    images = dict(zip(slots, jpegs, strict=True))
    item = {
        **{f"image_{slot}": images.get(slot, b"") for slot in CAMERA_SLOTS},
        "index": entry["index"],
        **{field: entry[field] for field in STEP_PROVENANCE},
        **{field: int(metadata[field]) for field in STEP_FLAGS},
        **{f"{vector}_{i}": float(value) for vector in ("state", "action")
           for i, value in enumerate(metadata[vector])},
        "cameras": ",".join(map(str, slots)),
        "checksum": entry["checksum"],
    }
    if (
        item.keys() != BRIDGE_ITEM_SCHEMA.keys()
        or bridge_steps.canonical_step_json(bridge_steps.packed_metadata(item)) != raw_json
    ):
        raise ValueError(f"BridgeData step {entry['index']} has inconsistent canonical metadata")
    return item


def optimize_version(
    dataset_id: str, version_no: int, manifest: list[dict], *, staging: Path, chunk_bytes: str,
    num_workers: int, on_progress: Callable[[int], None] | None = None,
    on_upload: Callable[[int, int], None] | None = None,
) -> dict:
    """Serialize locally, then publish chunks before the index through the B2 boundary.

    `on_progress(items)` counts packed items; `on_upload(done, total)` counts chunks uploaded to B2.
    """
    started = time.perf_counter()
    prefix = version_prefix(dataset_id, version_no)
    raw_prefix = records.bridge_raw_prefix(dataset_id)
    for entry in manifest:
        bridge_steps.validate_objects(entry, raw_prefix)
    with tempfile.TemporaryDirectory(prefix="bridge-chunks-", dir=staging) as directory:
        output = Path(directory)
        writer = BinaryWriter(
            cache_dir=directory, chunk_bytes=CHUNK_BYTES[chunk_bytes],
            serializers={
                "bytes": BytesSerializer(), "int": IntegerSerializer(),
                "str": StringSerializer(), "float": FloatSerializer(),
            },
        )
        read_item = functools.partial(pack_item, staging=staging)
        position = 0
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            for batch in batched(manifest, 32):
                for item in pool.map(read_item, batch):
                    writer.add_item(position, item)
                    position += 1
                    if on_progress:
                        on_progress(position)
        writer.done()
        # There is one writer. Its worker index already has the final index schema.
        index_path = next(output.glob("*.index.json"))
        index = validate_index(index_path)
        index_body = index_path.read_bytes()
        chunks = index["chunks"]
        total = sum(chunk["chunk_size"] for chunk in chunks)
        if index["config"]["data_format"] != list(BRIDGE_ITEM_SCHEMA.values()) or total != len(manifest):
            raise RuntimeError("LitData produced an incomplete or unexpected BridgeData index")
        byte_count = 0
        for done, chunk in enumerate(chunks, start=1):
            filename = chunk["filename"]
            body = (output / filename).read_bytes()
            b2_bulk.put_bytes(prefix + filename, body, "application/octet-stream")
            byte_count += len(body)
            if on_upload:
                on_upload(done, len(chunks))
        b2_bulk.put_bytes(records.index_key(dataset_id, version_no), index_body, "application/json")
    return _write_version_record(
        dataset_id, version_no, chunk_bytes, time.perf_counter() - started, len(chunks), total, byte_count + len(index_body),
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
