"""Read comparison on the same items: one cold packed epoch vs one GET per raw file.

Numbers are "measured on this run" on this host and network; nothing here
claims anything about B2 service limits.
"""

import math
import time
from collections.abc import Callable
from hashlib import sha256
from itertools import batched
from pathlib import Path

from app.repo import b2_bulk
from app.service import bridge_steps, records
from app.service.streaming import (
    cache_dir_for,
    check_exactly_once,
    clear_cache,
    epoch_digest,
)
from app.types.runs import ReadSide

# boto3 `download_file` (what LitData's S3Downloader calls) sends one HeadObject,
# then one GetObject below the multipart threshold or one ranged GetObject per
# part above it. Both thresholds default to 8 MiB in s3transfer.
MULTIPART_BYTES = 8 * 1024 * 1024
PACKED_METHOD = (
    "1 bounded index GET at the storage boundary, plus estimated chunk requests from the LitData cold cache: "
    "1 HEAD and 1 GET per chunk, or 1 ranged GET per 8 MiB part above 8 MiB. Retries are excluded."
)
PER_OBJECT_METHOD = "exact: botocore before-send events counted on the sample's S3 client"


def packed_requests(cache_dir: Path) -> tuple[int, int, int]:
    """(requests, bytes, chunk files) for the index and chunks in the cold cache."""
    requests = total = files = 0
    for path in cache_dir.rglob("*"):
        if not path.is_file() or not (path.suffix == ".bin" or path.name == "index.json"):
            continue
        size = path.stat().st_size
        total += size
        if path.name == "index.json":
            requests += 1
        else:
            files += 1
            requests += 1 + max(1, math.ceil(size / MULTIPART_BYTES))
    return requests, total, files


def _side(
    method: str, pairs: list[tuple[int, str, bool]], nbytes: int, requests: int, how: str,
    seconds: float, expected: dict[int, str],
) -> ReadSide:
    items = len(pairs)
    digest = sha256()
    for _, item_digest, _ in sorted(pairs):
        digest.update(bytes.fromhex(item_digest))
    return ReadSide(
        method=method,
        items=items,
        bytes=nbytes,
        requests=requests,
        request_count_method=how,
        seconds=round(seconds, 4),
        items_per_second=round(items / seconds, 2) if seconds > 0 else 0.0,
        sha256=digest.hexdigest(),
        checksum_mismatches=sum(not ok or expected.get(idx) != item_digest for idx, item_digest, ok in pairs),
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
    """Compare the cold packed stream against the same manifest items, one GET per file.

    `on_progress(phase, fraction)` reports each phase ("packed", "per_object") from 0 to 1.
    """
    report = on_progress or (lambda _phase, _fraction: None)
    cache_dir = cache_dir_for("bench", dataset_id, version_no)
    clear_cache(cache_dir)
    limit = items if items is not None and items < len(manifest) else None
    expected_items = limit if limit is not None else len(manifest)
    digest = epoch_digest(
        dataset_id, version_no, cache_dir,
        batch_size=batch_size, num_workers=num_workers, shuffle=False, limit=limit,
        on_items=lambda n: report("packed", min(1.0, n / max(expected_items, 1))),
    )
    pairs = digest["pairs"]
    p_requests, p_bytes, chunk_files = packed_requests(cache_dir)
    expected_digests = {int(entry["index"]): entry["checksum"] for entry in manifest}
    packed = _side("packed", pairs, p_bytes, p_requests, PACKED_METHOD, digest["seconds"], expected_digests)

    selected_ids = {idx for idx, _, _ in pairs}
    selected = [entry for entry in manifest if limit is None or int(entry["index"]) in selected_ids]
    raw_prefix = records.bridge_raw_prefix(dataset_id)
    for entry in selected:
        bridge_steps.validate_objects(entry, raw_prefix)
    total_keys = sum(1 + len(entry["cameras"]) for entry in selected)
    counter = b2_bulk.RequestCounter()
    report("per_object", 0.0)
    started = time.perf_counter()
    raw_pairs = []
    raw_bytes = offset = 0
    for batch in batched(selected, concurrency):
        keys = [obj["key"] for entry in batch for _, obj in bridge_steps.step_objects(entry)]
        bodies = b2_bulk.get_many(
            keys, concurrency=concurrency, counter=counter,
            on_done=lambda n, done=offset: report("per_object", (done + n) / max(total_keys, 1)),
        )
        offset += len(keys)
        raw_bytes += sum(map(len, bodies))
        body_offset = 0
        for entry in batch:
            end = body_offset + 1 + len(entry["cameras"])
            value, ok = bridge_steps.verify_bodies(entry, bodies[body_offset:end])
            raw_pairs.append((int(entry["index"]), value, ok))
            body_offset = end
    per_seconds = time.perf_counter() - started
    per_object = _side(
        "per_object", raw_pairs, raw_bytes, counter.requests, PER_OBJECT_METHOD, per_seconds, expected_digests,
    )
    raw_integrity = check_exactly_once(raw_pairs, selected)
    raw_ok = {idx: ok and value == expected_digests[idx] for idx, value, ok in raw_pairs}
    verified_pairs = [(idx, value, ok and raw_ok.get(idx, False)) for idx, value, ok in pairs]
    exactly_once = check_exactly_once(verified_pairs, selected)
    exactly_once.passed &= raw_integrity.passed and digest["dataset_len"] == len(manifest)
    if limit is not None:
        exactly_once.note = f"Benchmark selected {len(selected)} of {len(manifest)} manifest items."
        exactly_once.passed &= len(selected) == limit
    return {
        "packed": packed,
        "per_object": per_object,
        "exactly_once": exactly_once,
        "chunk_files_fetched": chunk_files,
        "dataset_len": digest["dataset_len"],
    }
