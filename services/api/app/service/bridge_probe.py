"""Run and verify the queued RLDS import used by the CLI and live probe."""

import json
import os
import platform
import re
import subprocess
import time
from contextlib import suppress
from importlib.metadata import version
from math import isfinite
from pathlib import Path
from random import Random
from uuid import uuid4

from app.config import settings
from app.repo import b2_bulk, bridgedata, rlds
from app.service import bridge_steps, datasets, records, streaming
from app.service.bridge_import import BridgePreparation, StageTiming
from app.service.gpu_preparation import STAGES, project_gpu_tiers, tier_prefix
from app.service.packing import CHUNK_BYTES
from app.types.bridgedata import (
    CAMERA_SLOTS,
    DEFAULT_SHARD_COUNT,
    GPU_TIERS,
    RLDS_UPLOAD_CONCURRENCY,
    BridgeShard,
)
from app.types.datasets import DatasetCreate

DEFAULT_RATES = {
    "download_mb_per_s": 20.0,
    "upload_mb_per_s": 20.0,
    "upload_objects_per_s": 100.0,
    "pack_mb_per_s": 20.0,
}
REPO_ROOT = Path(__file__).resolve().parents[4]


def require_probe_scope() -> str:
    scope = os.environ.get("SAMPLE_ROOT_PREFIX", "")
    if scope != os.environ.get("ALLOWED_KEY_PREFIX") or not re.fullmatch(r"(?:[A-Za-z0-9][A-Za-z0-9._-]*/)+", scope):
        raise ValueError("bridge-probe requires equal, nonempty, slash-terminated SAMPLE_ROOT_PREFIX and ALLOWED_KEY_PREFIX")
    if scope != settings.sample_root or scope != settings.allowed_key_prefix:
        raise ValueError("bridge-probe prefix does not match the active B2 configuration")
    return scope


def _host() -> dict:
    system, machine = platform.system(), platform.machine()
    model, os_version = machine, platform.release()
    if system == "Darwin":
        os_version = platform.mac_ver()[0] or os_version
        with suppress(OSError, subprocess.SubprocessError):
            model = subprocess.check_output(["sysctl", "-n", "hw.model"], text=True, timeout=5).strip() or machine
    return {"model": model, "os": system, "os_version": os_version, "machine": machine}


def _projection(shards: tuple[BridgeShard, ...], chunk_bytes: int) -> dict:
    path = os.environ.get("RLDS_PROBE_RATES")
    rates = json.loads(Path(path).read_text(encoding="utf-8")) if path else DEFAULT_RATES
    if not isinstance(rates, dict) or rates.keys() != DEFAULT_RATES.keys() or any(
        type(value) not in (int, float) or not isfinite(value) or value <= 0 for value in rates.values()
    ):
        raise ValueError("RLDS_PROBE_RATES must supply the four finite, positive probe rates")
    nbytes = sum(shard.size_bytes for shard in shards)
    steps = sum(shard.steps for shard in shards)
    objects = steps * 4
    mb = nbytes / 1_000_000
    packed_objects = (nbytes + chunk_bytes - 1) // chunk_bytes + 1
    object_rate = rates["upload_objects_per_s"]
    return {
        "inputs": {
            **rates, "rate_source": "file" if path else "defaults", "catalog_bytes": nbytes,
            "catalog_shards": len(shards), "source_steps": steps, "estimated_raw_objects": objects,
            "object_estimate": "Three real JPEGs and one step.json per step; camera counts are unknown before decoding.",
            "estimated_packed_objects": packed_objects, "chunk_bytes": chunk_bytes,
            "byte_estimate": "Catalog shard bytes proxy for stage bytes.",
            "packed_object_estimate": "Catalog bytes rounded up to target chunks, plus the index.",
            "object_rate_estimate": "Use upload_objects_per_s for raw PUTs and packed PUTs, and as a proxy for shard GETs.",
        },
        "per_stage": {
            "download": max(mb / rates["download_mb_per_s"], len(shards) / object_rate),
            "upload": max(mb / rates["upload_mb_per_s"], objects / object_rate),
            "pack": max(mb / rates["pack_mb_per_s"], packed_objects / object_rate),
        },
    }


def _stage(stage: StageTiming, steps: int) -> dict:
    return {
        "seconds": stage.seconds, "bytes": stage.bytes, "objects": stage.objects, "steps": steps,
        "mb_per_s": stage.bytes / stage.seconds / 1_000_000,
        "objects_per_s": stage.objects / stage.seconds, "steps_per_s": steps / stage.seconds,
    }


def _sample_positions(count: int, sample_size: int | None, rng: Random) -> set[int] | range:
    if sample_size is None or count <= sample_size:
        return range(count)
    return {0, count - 1, *rng.sample(range(1, count - 1), sample_size - 2)}


VERIFY_BATCH_STEPS = 64


def _verify_samples(pending: list[tuple[dict, dict, rlds.RldsStep, dict[int, bytes]]]) -> None:
    """Fetch the raw objects of the pending steps in one concurrent pass, then compare each step.

    One pass per batch keeps B2 latency out of the per-step cost: a pool per step
    paid a full round trip for every step checked.
    """
    keys = [obj["key"] for _, entry, _, _ in pending for _, obj in bridge_steps.step_objects(entry)]
    bodies = iter(b2_bulk.get_many(keys, concurrency=RLDS_UPLOAD_CONCURRENCY))
    for packed, entry, source, images in pending:
        raw = [next(bodies) for _ in bridge_steps.step_objects(entry)]
        checksum, _ = bridge_steps.verify_bodies(entry, raw, strict=True)
        metadata = bridge_steps.source_metadata(entry["shard"], entry["record"], source, images)
        canonical = bridge_steps.canonical_step_json(metadata)
        if (
            raw[0] != canonical or packed["step_json"] != canonical or raw[1:] != list(images.values())
            or any(packed[f"image_{slot}"] != images.get(slot, b"") for slot in CAMERA_SLOTS)
            or packed["index"] != entry["index"] or not packed["checksum_ok"] or packed["sha256"] != checksum
        ):
            raise RuntimeError(f"BridgeData source, raw and packed data disagree at step {entry['index']}")
    pending.clear()


def verify_dataset(
    dataset_id: str, preparation: BridgePreparation, *, sample_size: int | None = 8,
) -> dict:
    """Check the complete inventory and independently compare selected shard, raw and packed bodies."""
    manifest = records.read_manifest(dataset_id)
    prefix = records.bridge_raw_prefix(dataset_id)
    raw_sizes = {obj["Key"]: obj["Size"] for obj in b2_bulk.list_prefix(prefix)}
    placeholders = 0
    for key, size in raw_sizes.items():
        if key.endswith(".jpg") and size == bridgedata.PLACEHOLDER_JPEG_BYTES:
            body = b2_bulk.get_bytes(key, max_bytes=size)
            if body is None or len(body) != size:
                raise RuntimeError("BridgeData camera disappeared or changed during raw inventory verification")
            placeholders += bridgedata.is_placeholder(body)
    json_objects = jpeg_objects = episodes = sampled_steps = 0
    position = 0
    rng = Random(0)
    pending: list[tuple[dict, dict, rlds.RldsStep, dict[int, bytes]]] = []
    with streaming.temporary_dataset("probe", dataset_id, 1) as packed:
        if len(packed) != len(manifest):
            raise RuntimeError("BridgeData packed item count differs from the manifest")
        # Checking every step reads the chunks whole, in order; indexing one item
        # costs two ranged GETs, which only suits a small sample.
        packed_items = iter(packed) if sample_size is None else None
        for pin, path in preparation.shards:
            selected = _sample_positions(pin.steps, sample_size, rng)
            start = position
            shard_episodes = 0
            for episode in rlds.iter_shard(path, include_file_path=False):
                shard_episodes += 1
                for source in episode.steps:
                    if position >= len(manifest):
                        raise RuntimeError("BridgeData manifest is missing source steps")
                    entry = manifest[position]
                    images = bridgedata.source_cameras(source)
                    bridge_steps.validate_objects(entry, prefix)
                    if (
                        (entry["index"], entry["shard"], entry["record"], entry["step"])
                        != (position, pin.name, episode.record_ordinal, source.index)
                        or [c["slot"] for c in entry["cameras"]] != list(images)
                    ):
                        raise RuntimeError(f"BridgeData manifest does not match source step {position}")
                    for role, obj in bridge_steps.step_objects(entry):
                        if raw_sizes.pop(obj["key"], None) != obj["size"]:
                            raise RuntimeError(f"BridgeData raw inventory differs at step {position}")
                        if role == "step.json":
                            json_objects += 1
                        else:
                            jpeg_objects += 1
                    if position - start in selected:
                        item = next(packed_items) if packed_items is not None else packed[position]
                        pending.append((item, entry, source, images))
                        sampled_steps += 1
                        if len(pending) >= VERIFY_BATCH_STEPS:
                            _verify_samples(pending)
                    position += 1
            if (shard_episodes, position - start) != (pin.episodes, pin.steps):
                raise RuntimeError("BridgeData readback counts differ from the pinned shard")
            episodes += shard_episodes
        if pending:
            _verify_samples(pending)
        if raw_sizes or placeholders or position != len(manifest):
            raise RuntimeError("BridgeData raw inventory contains unexpected objects, placeholders or steps")
        return {
            "steps": position, "episodes": episodes, "json_objects": json_objects,
            "jpeg_objects": jpeg_objects, "raw_objects": json_objects + jpeg_objects,
            "placeholder_objects": placeholders, "placeholders_omitted": position * len(CAMERA_SLOTS) - jpeg_objects,
            "packed_steps": len(packed), "checksums_match": True,
            "sampled_shards": len(preparation.shards), "sampled_steps": sampled_steps,
        }


def run_probe(report_path: Path, *, shard_count: int = DEFAULT_SHARD_COUNT, name: str | None = None) -> dict:
    """Write the projection before queue submission and retain partial evidence on failure."""
    return _run_probe(report_path, shard_count=shard_count, name=name)


def run_gpu_probe(report_path: Path, *, tier: int | None = None) -> dict:
    """Measure one fresh shard or prepare the complete prefix for a selected step tier."""
    return _run_probe(report_path, shard_count=1, gpu=True, tier=tier)


def _run_probe(
    report_path: Path, *, shard_count: int, name: str | None = None, gpu: bool = False, tier: int | None = None,
) -> dict:
    report: dict = {}

    def write_report():
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    try:
        scope = require_probe_scope()
        now = records.now()
        report.update(
            sha=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True, timeout=5).strip(),
            phase=os.environ.get("RLDS_PROBE_PHASE", "mac-rlds"), b2_prefix=scope, host=_host(), date=now.isoformat(),
            versions={"litdata": version("litdata"), "torch": version("torch"), "python": platform.python_version()},
        )
        catalog = bridgedata.load_shard_catalog() if gpu else ()
        if tier is not None:
            if tier not in GPU_TIERS:
                raise ValueError("Unknown GPU step tier")
            shards = tier_prefix(catalog, tier)
            if sum(pin.steps for pin in shards) < tier:
                raise ValueError(f"GPU tier {tier} is unavailable in the pinned shard catalog")
            report["tier"] = tier
        elif gpu:
            if not catalog:
                raise ValueError("GPU probing requires a pinned shard")
            shards = catalog[:1]
        else:
            shards = datasets.select_shards(shard_count)
        req = DatasetCreate(name=name or f"bridge-probe-{uuid4().hex}", source="bridgedata", shard_count=len(shards))
        if not gpu:
            projection = _projection(shards, CHUNK_BYTES[req.chunk_bytes])
            report.update(projected_create_seconds=sum(projection["per_stage"].values()), projection=projection)
        concurrency = int(os.environ.get("RLDS_UPLOAD_CONCURRENCY", str(RLDS_UPLOAD_CONCURRENCY)))
        if not 4 <= concurrency <= 64:
            raise ValueError("RLDS_UPLOAD_CONCURRENCY must be between 4 and 64")
        source_steps = sum(pin.steps for pin in shards)
        report.update(
            shards=[
                dict(name=pin.name, bytes=pin.size_bytes, sha256=pin.sha256,
                     episodes=pin.episodes, steps=pin.steps, cache="pending")
                for pin in shards
            ],
            source_steps=source_steps, upload_concurrency=concurrency, dataset_id=records.slugify(req.name),
        )
        if not gpu:
            report["checksums_match"] = False
        write_report()
        started = time.perf_counter()
        dataset, future = datasets.queue_bridge_dataset(
            req, force_fresh=True, upload_concurrency=concurrency, shards=shards,
        )
        preparation = future.result()
        elapsed = time.perf_counter() - started
        if preparation is None:
            raise RuntimeError(datasets.get_dataset(dataset.dataset_id).status.message or "BridgeData import failed")
        if tuple(pin for pin, _ in preparation.shards) != shards:
            raise RuntimeError("BridgeData queued import differed from the pinned shard selection")
        for shard in report["shards"]:
            shard["cache"] = "fresh"
        report.update(
            actual_create_seconds=elapsed,
            download={
                **_stage(preparation.download, source_steps), "decode_seconds": preparation.decode_seconds,
                "decode_steps_per_s": source_steps / preparation.decode_seconds,
            },
            upload=_stage(preparation.upload, source_steps),
            pack={**_stage(preparation.pack, source_steps), "chunk_bytes": CHUNK_BYTES[req.chunk_bytes]},
        )
        if gpu:
            for stage in STAGES:
                timing = report[stage]
                timing["bytes_per_s"] = timing["bytes"] / timing["seconds"]
            report.update(steps=source_steps, episodes=sum(pin.episodes for pin in shards), packed_steps=source_steps)
            if tier is None:
                report["tiers"], report["selected_tier"] = project_gpu_tiers(catalog, report)
        else:
            report.update(verify_dataset(dataset.dataset_id, preparation))
    except Exception as error:
        report["error"] = str(error)
        raise
    finally:
        write_report()
    return report
