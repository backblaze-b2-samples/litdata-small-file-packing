"""Read-side views of one dataset (chunk explorer, raw files, item inspector) and dashboard totals."""

import base64
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from io import BytesIO

from PIL import Image

from app.config import settings
from app.repo import b2_bulk
from app.repo.litdata_storage import version_prefix
from app.service import records, reports, streaming
from app.service.bridge_import import manifest_keys
from app.service.datasets import DatasetError, DatasetNotFoundError, list_datasets, require_record
from app.types.bridgedata import MAX_JPEG_BYTES
from app.types.datasets import LABELS, ChunkInfo, ChunkList, ItemView, RawFile, RawFileList
from app.types.runs import BenchmarkSummary, DatasetStats

logger = logging.getLogger(__name__)

RECENT_REPORTS = 25
MAX_FRAME_DIMENSION = 2048
BRIDGEDATA_URL = "https://rail-berkeley.github.io/bridgedata/"
BRIDGEDATA_LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"


def _require_version(record: dict, version_no: int) -> dict:
    for v in record["versions"]:
        if v["version"] == version_no:
            if v["status"] != "succeeded":
                raise DatasetError(f"Version v{version_no} is {v['status']}, not ready to read")
            return v
    raise DatasetNotFoundError(f"Version v{version_no} not found")


@lru_cache(maxsize=32)
def _index_chunks(dataset_id: str, version_no: int) -> tuple[tuple[str, int], ...]:
    """(filename, item count) per chunk, in LitData's global index order. Immutable once packed."""
    index = b2_bulk.get_json(records.index_key(dataset_id, version_no))
    if not isinstance(index, dict):
        raise DatasetNotFoundError(f"index.json missing for v{version_no}")
    return tuple((c["filename"], int(c["chunk_size"])) for c in index.get("chunks", []))


def list_chunks(dataset_id: str, version_no: int) -> ChunkList:
    _require_version(require_record(dataset_id), version_no)
    prefix = version_prefix(dataset_id, version_no)
    sizes = {o["Key"][len(prefix) :]: o["Size"] for o in b2_bulk.list_prefix(prefix)}
    chunks: list[ChunkInfo] = []
    first = 0
    for filename, count in _index_chunks(dataset_id, version_no):
        chunks.append(
            ChunkInfo(
                key=prefix + filename, filename=filename, size_bytes=sizes.get(filename, 0),
                item_count=count, first_item=first, last_item=first + count - 1,
            )
        )
        first += count
    return ChunkList(
        version=version_no,
        chunks=chunks,
        index_key=records.index_key(dataset_id, version_no),
        version_key=records.version_key(dataset_id, version_no),
        index_size_bytes=sizes.get("index.json", 0),
    )


def list_raw(dataset_id: str, cursor: str | None, limit: int = 60) -> RawFileList:
    record = require_record(dataset_id)
    limit = max(1, min(limit, 300))
    prefix = record["raw_prefix"]
    own = re.compile(rf"^{re.escape(records.raw_root() + dataset_id)}-r\d{{2}}/") if record["source"] == "synthetic" else None
    objects, nxt = b2_bulk.list_page(prefix, cursor, limit)
    items = [
        RawFile(
            key=o["Key"], relative_path="raw/" + o["Key"].removeprefix(prefix),
            size_bytes=o["Size"], last_modified=o["LastModified"],
        )
        for o in objects
        if o["Key"].startswith(prefix) and (own is None or own.match(o["Key"]))
    ]
    return RawFileList(items=items, next_cursor=nxt)


def _jpeg_preview(body: bytes) -> bytes:
    if len(body) > MAX_JPEG_BYTES:
        raise RuntimeError("Packed JPEG exceeds the preview byte limit")
    try:
        with Image.open(BytesIO(body), formats=["JPEG"]) as image:
            if not 0 < min(image.size) <= max(image.size) <= MAX_FRAME_DIMENSION:
                raise RuntimeError("Packed JPEG exceeds the preview dimensions")
            png = BytesIO()
            image.convert("RGB").save(png, format="PNG")
            return png.getvalue()
    except (OSError, ValueError, Image.DecompressionBombError):
        raise RuntimeError("Packed JPEG cannot be decoded within the preview dimensions") from None


def get_item(dataset_id: str, version_no: int, position: int) -> ItemView:
    """Random access `ds[position]` through StreamingDataset, checked against the raw manifest.

    optimize's workers share one queue (keep_data_ordered=False), so the LitData
    position and the item's own generated index can differ. Both are returned:
    label, frame and checksum belong to the stored item (`index`), and the chunk
    is the one holding `position`.
    """
    record = require_record(dataset_id)
    _require_version(record, version_no)
    try:
        item = streaming.read_item(dataset_id, version_no, position)
    except IndexError as e:
        raise DatasetError(str(e)) from None
    item_index = int(item["index"])
    if item_index != position:
        logger.info("ds[%d] in %s v%d holds item index %d", position, dataset_id, version_no, item_index)
    entry = next((e for e in records.read_manifest(dataset_id) if int(e["index"]) == item_index), {})
    expected = entry.get("sha256", "")
    chunk = item.get("chunk_filename")
    common = dict(
        position=position,
        index=item_index,
        sha256=item["sha256"],
        manifest_sha256=expected,
        checksum_ok=bool(item["checksum_ok"]) and item["sha256"] == expected,
        chunk_filename=chunk,
        packed_uri=f"v{version_no}/{chunk}" if chunk else None,
    )
    if "image" in item:
        preview = _jpeg_preview(item["image"])
        raw_uri = None
        if "raw_key" in entry:
            manifest_keys(entry, records.bridge_raw_prefix(dataset_id))
            raw_uri = f"raw/{entry['upstream_path']}"
        return ItemView(
            **common, frame_png_base64=base64.b64encode(preview).decode(),
            episode=item["episode"], step=item["step"], task=item["task"], raw_uri=raw_uri,
            source_url=BRIDGEDATA_URL, license_url=BRIDGEDATA_LICENSE_URL,
        )
    lidar = item["lidar"]
    return ItemView(
        **common, label=LABELS[item["label"]], frame_png_base64=base64.b64encode(item["frame_png"]).decode(),
        lidar_xy=[(round(float(x), 3), round(float(y), 3)) for x, y in lidar[:, :2]],
        telemetry=item["telemetry_dict"],
    )


def get_stats() -> DatasetStats:
    # The three reads are independent B2 round trips: overlap them.
    with ThreadPoolExecutor(max_workers=3) as pool:
        page_f = pool.submit(list_datasets, None, 1000)
        stored_f = pool.submit(b2_bulk.stored_bytes, settings.sample_root)
        recent_f = pool.submit(lambda: reports.read_reports(reports.list_run_ids()[:RECENT_REPORTS]))
        page, stored, recent = page_f.result(), stored_f.result(), recent_f.result()
    items = sum(d.item_count for d in page.items)
    chunks = sum(v.chunk_count or 0 for d in page.items for v in d.versions if v.status == "succeeded")
    latest_run = reports.to_summary(recent[0]) if recent else None
    latest_benchmark = None
    for r in recent:
        if r.get("kind") == "benchmark" and r.get("packed") and r.get("per_object"):
            p, o = r["packed"], r["per_object"]
            latest_benchmark = BenchmarkSummary(
                run_id=r["run_id"], dataset_id=r["dataset_id"], version=r["version"], items=p["items"],
                packed_seconds=p["seconds"], per_object_seconds=o["seconds"],
                speedup=round(o["seconds"] / p["seconds"], 2) if p["seconds"] else 0.0,
            )
            break
    return DatasetStats(
        datasets=len(page.items), items=items, chunks=chunks, bytes=stored,
        latest_run=latest_run, latest_benchmark=latest_benchmark,
    )
