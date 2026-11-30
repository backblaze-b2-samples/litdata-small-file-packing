"""Read comparison on the same items: one cold packed epoch vs one GET per raw file.

Numbers are "measured on this run" on this host and network; nothing here
claims anything about B2 service limits.
"""

import math
import time
from collections.abc import Callable
from pathlib import Path

from app.repo import b2_bulk
from app.service.streaming import (
    cache_dir_for,
    check_exactly_once,
    clear_cache,
    epoch_digest,
    not_checked,
)
from app.types.runs import ReadSide

# boto3 `download_file` (what LitData's S3Downloader calls) sends one HeadObject,
# then one GetObject below the multipart threshold or one ranged GetObject per
# part above it. Both thresholds default to 8 MiB in s3transfer.
MULTIPART_BYTES = 8 * 1024 * 1024
PACKED_METHOD = (
    "derived from the files LitData fetched into its cold cache: per file 1 HEAD + "
    "1 GET, or 1 ranged GET per 8 MiB part above 8 MiB (boto3 download_file defaults)"
)
PER_OBJECT_METHOD = "exact: botocore before-send events counted on the sample's S3 client"


def packed_requests(cache_dir: Path) -> tuple[int, int, int]:
    """(requests, bytes, files) for everything LitData downloaded into `cache_dir`."""
    requests = total = files = 0
    for path in cache_dir.rglob("*"):
        if not path.is_file() or not (path.suffix == ".bin" or path.name == "index.json"):
            continue
        size = path.stat().st_size
        files += 1
        total += size
        requests += 1 + max(1, math.ceil(size / MULTIPART_BYTES))
    return requests, total, files


def _side(method: str, items: int, nbytes: int, requests: int, how: str, seconds: float) -> ReadSide:
    return ReadSide(
        method=method,
        items=items,
        bytes=nbytes,
        requests=requests,
        request_count_method=how,
        seconds=round(seconds, 4),
        items_per_second=round(items / seconds, 2) if seconds > 0 else 0.0,
    )


def run_benchmark(
    dataset_id: str,
    version_no: int,
    manifest: tuple[dict, ...] | list[dict],
    *,
    items: int | None,
    batch_size: int = 64,
    num_workers: int = 2,
    concurrency: int = 32,
    on_progress: Callable[[str, float], None] | None = None,
) -> dict:
    """Packed side first (cold cache), then fetch exactly the items it yielded, one GET per file.

    `on_progress(phase, fraction)` reports each phase ("packed", "per_object") from 0 to 1.
    """
    report = on_progress or (lambda _phase, _fraction: None)
    cache_dir = cache_dir_for("bench", dataset_id, version_no)
    clear_cache(cache_dir)
    limit = items if items is not None and items < len(manifest) else None
    expected = limit if limit is not None else len(manifest)
    digest = epoch_digest(
        dataset_id, version_no, cache_dir,
        batch_size=batch_size, num_workers=num_workers, shuffle=False, limit=limit,
        on_items=lambda n: report("packed", min(1.0, n / max(expected, 1))),
    )
    pairs = digest["pairs"]
    p_requests, p_bytes, chunk_files = packed_requests(cache_dir)
    packed = _side("packed", len(pairs), p_bytes, p_requests, PACKED_METHOD, digest["seconds"])

    by_index = {int(e["index"]): e for e in manifest}
    keys = [k for idx, _, _ in pairs for k in by_index[idx]["keys"]]
    counter = b2_bulk.RequestCounter()
    report("per_object", 0.0)
    started = time.perf_counter()
    bodies = b2_bulk.get_many(
        keys, concurrency=concurrency, counter=counter,
        on_done=lambda n: report("per_object", n / max(len(keys), 1)),
    )
    per_seconds = time.perf_counter() - started
    per_object = _side(
        "per_object", len(pairs), sum(len(b) for b in bodies), counter.requests,
        PER_OBJECT_METHOD, per_seconds,
    )
    exactly_once = (
        check_exactly_once(pairs, manifest)
        if limit is None
        else not_checked(f"benchmark read {len(pairs)} of {len(manifest)} items")
    )
    return {
        "packed": packed,
        "per_object": per_object,
        "exactly_once": exactly_once,
        "chunk_files_fetched": chunk_files,
        "dataset_len": digest["dataset_len"],
    }
