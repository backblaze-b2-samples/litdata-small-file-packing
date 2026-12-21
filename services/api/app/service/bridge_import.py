"""Stage and upload verified raw BridgeData V2 RLDS steps."""

import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from app.repo import b2_bulk, bridgedata, rlds
from app.service import bridge_steps, records
from app.types.bridgedata import (
    RLDS_UPLOAD_CONCURRENCY,
    BridgeCameraObject,
    BridgeRawObject,
    BridgeShard,
    BridgeStepManifestItem,
    shard_ordinal,
)


@dataclass(frozen=True)
class StageTiming:
    seconds: float
    bytes: int
    objects: int


@dataclass(frozen=True)
class BridgePreparation:
    shards: tuple[tuple[BridgeShard, Path], ...]
    download: StageTiming
    decode_seconds: float
    upload: StageTiming
    pack: StageTiming


def _owned_raw_prefix(dataset_id: str) -> str:
    if not records.valid_id(dataset_id):
        raise ValueError("Invalid BridgeData dataset ID")
    return records.bridge_raw_prefix(dataset_id)


def _stage_object(staging: Path, key: str, body: bytes) -> BridgeRawObject:
    path = staging / key
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    return BridgeRawObject(key=key, size=len(body), sha256=sha256(body).hexdigest())


def _stage_step(
    staging: Path, raw_prefix: str, shard: BridgeShard, record: int, step: rlds.RldsStep, index: int,
) -> BridgeStepManifestItem:
    prefix = records.bridge_step_prefix(raw_prefix, shard.ordinal, record, step.index)
    images = bridgedata.source_cameras(step)
    if not images:
        raise bridgedata.BridgeDataError("BridgeData RLDS step has no real camera images")
    cameras = [
        BridgeCameraObject(slot=slot, **_stage_object(staging, prefix + f"image_{slot}.jpg", body))
        for slot, body in images.items()
    ]
    metadata = bridge_steps.source_metadata(shard.name, record, step, images)
    step_json = _stage_object(staging, prefix + "step.json", bridge_steps.canonical_step_json(metadata))
    entry = BridgeStepManifestItem(
        index=index, step_json=step_json, cameras=cameras, checksum="",
        episode=metadata["episode"], step=step.index, shard=shard.name, record=record,
        instruction=step.instruction,
    )
    entry["checksum"] = bridge_steps.aggregate_checksum(
        (role, obj["sha256"]) for role, obj in bridge_steps.step_objects(entry)
    )
    return entry


def stage_rlds_steps(
    shards: Iterable[tuple[BridgeShard, Path]], dataset_id: str, staging: Path, on_done: Callable[[int], None],
    *, on_decode: Callable[[float], None] | None = None,
) -> list[BridgeStepManifestItem]:
    """Stage local, verified shards in catalog order, keeping every step."""
    raw_prefix = _owned_raw_prefix(dataset_id)
    manifest: list[BridgeStepManifestItem] = []
    previous_shard = -1
    for shard, path in shards:
        if shard.ordinal <= previous_shard:
            raise bridgedata.BridgeDataError("BridgeData shard ordinals must be strictly increasing")
        previous_shard = shard.ordinal
        start = len(manifest)
        episodes = 0
        for episode in rlds.iter_shard(path, include_file_path=False, on_decode=on_decode):
            episodes += 1
            for step in episode.steps:
                manifest.append(_stage_step(staging, raw_prefix, shard, episode.record_ordinal, step, len(manifest)))
                on_done(len(manifest))
        if (episodes, len(manifest) - start) != (shard.episodes, shard.steps):
            raise bridgedata.BridgeDataError("BridgeData shard differs from its pinned episode or step count")
    return manifest


def upload_rlds_steps(
    manifest: list[BridgeStepManifestItem], dataset_id: str, staging: Path, progress: Callable[[int, int], None],
    *, concurrency: int = RLDS_UPLOAD_CONCURRENCY,
) -> StageTiming:
    """Check object ownership before PUTs and verify each body as the uploader reads it.

    `progress(done, total)` counts uploaded objects.
    """
    started = time.perf_counter()
    raw_prefix = _owned_raw_prefix(dataset_id)
    count = total_bytes = 0
    previous = (-1, -1, -1)
    for index, entry in enumerate(manifest):
        position = (shard_ordinal(entry["shard"]), entry["record"], entry["step"])
        bridge_steps.validate_objects(entry, raw_prefix)
        if entry["index"] != index or position <= previous:
            raise ValueError("BridgeData raw step manifest contains an invalid entry order")
        previous = position
        for _, obj in bridge_steps.step_objects(entry):
            count += 1
            total_bytes += obj["size"]

    def uploads():
        for entry in manifest:
            objects = bridge_steps.step_objects(entry)
            bodies = [(staging / obj["key"]).read_bytes() for _, obj in objects]
            bridge_steps.verify_bodies(entry, bodies, strict=True)
            for (role, obj), body in zip(objects, bodies, strict=True):
                yield obj["key"], body, "application/json" if role == "step.json" else "image/jpeg"

    uploaded = b2_bulk.put_many(uploads(), concurrency=concurrency, on_done=lambda n: progress(n, count))
    if uploaded != count:
        raise RuntimeError("BridgeData raw step upload is incomplete")
    return StageTiming(time.perf_counter() - started, total_bytes, count)
