"""Stage BridgeData frames or RLDS steps and upload their verified raw objects."""

import json
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from hashlib import sha256
from itertools import batched
from pathlib import Path

from app.repo import b2_bulk, bridgedata, rlds
from app.service import records
from app.types.bridgedata import (
    DEFAULT_SELECTION,
    FRAME_PATH,
    BridgeCameraObject,
    BridgeInventory,
    BridgeManifestItem,
    BridgeRawObject,
    BridgeSelection,
    BridgeShard,
    BridgeStepManifestItem,
    BridgeStepProvenance,
    shard_ordinal,
)

PLACEHOLDER_JPEG_BYTES = 1651
PLACEHOLDER_JPEG_SHA256 = "4e207474f920185432bbf3c9a1701c25fba703ebbaabc4aabf4c7c2ca0609309"
_CAMERA_SLOTS = range(4)


@dataclass(frozen=True)
class BridgeImport:
    selection: BridgeSelection | None = DEFAULT_SELECTION
    frame_budget: int | None = None


@dataclass(frozen=True)
class StageTiming:
    seconds: float
    bytes: int
    objects: int


@dataclass(frozen=True)
class BridgePreparation:
    inventory: BridgeInventory
    download: StageTiming
    upload: StageTiming
    pack: StageTiming


def stage_frames(
    source: bridgedata.BridgeDataSource, inventory: BridgeInventory, raw_prefix: str,
    staging: Path, on_done: Callable[[int], None],
) -> list[BridgeManifestItem]:
    manifest: list[BridgeManifestItem] = []
    for episode in inventory.episodes:
        task = source.language(episode)
        for batch in batched(episode.frames, bridgedata.CONCURRENCY):
            for frame, body in zip(batch, source.download_batch(batch), strict=True):
                key = raw_prefix + frame.path
                local = staging / key
                local.parent.mkdir(parents=True, exist_ok=True)
                local.write_bytes(body)
                entry = BridgeManifestItem(
                    index=len(manifest), upstream_path=frame.path, episode=episode.path, step=frame.step,
                    task=task, raw_key=key, byte_size=len(body), sha256=sha256(body).hexdigest(),
                )
                manifest.append(entry)
                on_done(len(manifest))
    return manifest


def verified_frame(entry: dict, staging: Path) -> bytes:
    key, path = entry["raw_key"], entry["upstream_path"]
    frame = FRAME_PATH.fullmatch(path)
    if (
        frame is None or not key.endswith("/" + path) or Path(key).is_absolute()
        or any(part in ("", ".", "..") for part in key.split("/"))
        or entry["episode"] != path.split("/images0/", 1)[0] or entry["step"] != int(frame[1])
    ):
        raise ValueError("BridgeData raw manifest contains an invalid frame path")
    return _verified_object(staging, key, entry["byte_size"], entry["sha256"], entry["index"])


def _verified_object(staging: Path, key: str, size: int, digest: str, index: int) -> bytes:
    body = (staging / key).read_bytes()
    if len(body) != size or sha256(body).hexdigest() != digest:
        raise ValueError(f"BridgeData item {index} failed SHA-256 verification")
    return body


def measure_upload(
    manifest: list[dict], staging: Path, total_bytes: int, progress: Callable[[float], None],
) -> StageTiming:
    started = time.perf_counter()
    count = len(manifest)
    uploads = ((e["raw_key"], verified_frame(e, staging), "image/jpeg") for e in manifest)
    b2_bulk.put_many(uploads, concurrency=16, on_done=lambda n: progress(0.45 + 0.15 * n / count))
    return StageTiming(time.perf_counter() - started, total_bytes, count)


def manifest_key(entry: dict, raw_prefix: str) -> str:
    path = entry["upstream_path"]
    if not FRAME_PATH.fullmatch(path) or entry["raw_key"] != raw_prefix + path:
        raise ValueError("BridgeData raw manifest contains an invalid frame key")
    return entry["raw_key"]


def _owned_raw_prefix(dataset_id: str) -> str:
    if not records.valid_id(dataset_id):
        raise ValueError("Invalid BridgeData dataset ID")
    return records.bridge_raw_prefix(dataset_id)


def _stage_object(staging: Path, key: str, body: bytes, digest: str | None = None) -> BridgeRawObject:
    path = staging / key
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    return BridgeRawObject(key=key, size=len(body), sha256=digest or sha256(body).hexdigest())


def _stage_step(
    staging: Path, raw_prefix: str, shard: BridgeShard, record: int, step: rlds.RldsStep, index: int,
) -> BridgeStepManifestItem:
    prefix = records.bridge_step_prefix(raw_prefix, shard.ordinal, record, step.index)
    cameras: list[BridgeCameraObject] = []
    for slot, body in enumerate((step.image_0, step.image_1, step.image_2, step.image_3)):
        digest = sha256(body).hexdigest() if len(body) == PLACEHOLDER_JPEG_BYTES else None
        if digest == PLACEHOLDER_JPEG_SHA256:
            continue
        obj = _stage_object(staging, prefix + f"image_{slot}.jpg", body, digest)
        cameras.append(BridgeCameraObject(slot=slot, **obj))
    if not cameras:
        raise bridgedata.BridgeDataError("BridgeData RLDS step has no real camera images")

    fields = BridgeStepProvenance(
        episode=f"{shard.name}#{record}", step=step.index, shard=shard.name,
        record=record, instruction=step.instruction,
    )
    metadata = {
        **fields, "state": step.state, "action": step.action, "is_first": step.is_first,
        "is_last": step.is_last, "is_terminal": step.is_terminal,
        "camera_slots": [camera["slot"] for camera in cameras],
    }
    body = json.dumps(metadata, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    step_json = _stage_object(staging, prefix + "step.json", body)
    return BridgeStepManifestItem(index=index, step_json=step_json, cameras=cameras, **fields)


def stage_rlds_steps(
    shards: Iterable[tuple[BridgeShard, Path]], dataset_id: str, staging: Path, on_done: Callable[[int], None],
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
        for episode in rlds.iter_shard(path, include_file_path=False):
            episodes += 1
            for step in episode.steps:
                manifest.append(_stage_step(staging, raw_prefix, shard, episode.record_ordinal, step, len(manifest)))
                on_done(len(manifest))
        if (episodes, len(manifest) - start) != (shard.episodes, shard.steps):
            raise bridgedata.BridgeDataError("BridgeData shard differs from its pinned episode or step count")
    return manifest


def _step_objects(entry: BridgeStepManifestItem) -> Iterator[tuple[BridgeRawObject, str]]:
    yield entry["step_json"], "application/json"
    for camera in entry["cameras"]:
        yield camera, "image/jpeg"


def upload_rlds_steps(
    manifest: list[BridgeStepManifestItem], dataset_id: str, staging: Path, progress: Callable[[float], None],
) -> StageTiming:
    """Check object ownership before PUTs and verify each body as the uploader reads it."""
    started = time.perf_counter()
    raw_prefix = _owned_raw_prefix(dataset_id)
    count = total_bytes = 0
    previous = (-1, -1, -1)
    for index, entry in enumerate(manifest):
        position = (shard_ordinal(entry["shard"]), entry["record"], entry["step"])
        prefix = records.bridge_step_prefix(raw_prefix, *position)
        slots = [camera["slot"] for camera in entry["cameras"]]
        if (
            entry["index"] != index or position <= previous
            or entry["episode"] != f"{entry['shard']}#{entry['record']}"
            or not slots or slots != sorted(set(slots)) or any(slot not in _CAMERA_SLOTS for slot in slots)
            or entry["step_json"]["key"] != prefix + "step.json"
            or any(camera["key"] != prefix + f"image_{camera['slot']}.jpg" for camera in entry["cameras"])
        ):
            raise ValueError("BridgeData raw step manifest contains an invalid object key or entry")
        previous = position
        for obj, _ in _step_objects(entry):
            count += 1
            total_bytes += obj["size"]

    uploads = (
        (obj["key"], _verified_object(staging, obj["key"], obj["size"], obj["sha256"], entry["index"]), media_type)
        for entry in manifest
        for obj, media_type in _step_objects(entry)
    )
    uploaded = b2_bulk.put_many(uploads, concurrency=16, on_done=lambda n: progress(0.45 + 0.15 * n / count))
    if uploaded != count:
        raise RuntimeError("BridgeData raw step upload is incomplete")
    return StageTiming(time.perf_counter() - started, total_bytes, count)
