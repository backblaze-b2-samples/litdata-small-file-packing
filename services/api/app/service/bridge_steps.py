"""Canonical RLDS step metadata and verification shared by storage and packed reads."""

import json
from collections.abc import Iterable, Sequence
from hashlib import sha256

from app.repo.rlds import RldsStep
from app.service import records
from app.types.bridgedata import (
    CAMERA_SLOTS,
    STEP_FLAGS,
    STEP_PROVENANCE,
    BridgeRawObject,
    BridgeStepManifestItem,
    shard_ordinal,
)

PLACEHOLDER_JPEG_BYTES = 1651
PLACEHOLDER_JPEG_SHA256 = "4e207474f920185432bbf3c9a1701c25fba703ebbaabc4aabf4c7c2ca0609309"


def is_placeholder(body: bytes) -> bool:
    return len(body) == PLACEHOLDER_JPEG_BYTES and sha256(body).hexdigest() == PLACEHOLDER_JPEG_SHA256


def source_cameras(step: RldsStep) -> dict[int, bytes]:
    return {
        slot: body for slot, body in enumerate((step.image_0, step.image_1, step.image_2, step.image_3))
        if not is_placeholder(body)
    }


def source_metadata(shard: str, record: int, step: RldsStep, slots: Iterable[int]) -> dict:
    return {
        "episode": f"{shard}#{record}", "step": step.index, "shard": shard, "record": record,
        "instruction": step.instruction, "state": step.state, "action": step.action,
        **{key: getattr(step, key) for key in STEP_FLAGS}, "camera_slots": list(slots),
    }


def canonical_step_json(metadata: dict) -> bytes:
    return json.dumps(
        metadata, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False,
    ).encode("utf-8")


def aggregate_checksum(digests: Iterable[tuple[str, str]]) -> str:
    return sha256("".join(f"{role}:{digest}\n" for role, digest in digests).encode("ascii")).hexdigest()


def step_objects(entry: BridgeStepManifestItem) -> list[tuple[str, BridgeRawObject]]:
    return [("step.json", entry["step_json"]), *[(f"image_{c['slot']}", c) for c in entry["cameras"]]]


def validate_objects(entry: BridgeStepManifestItem, raw_prefix: str) -> None:
    record, step = entry["record"], entry["step"]
    prefix = records.bridge_step_prefix(raw_prefix, shard_ordinal(entry["shard"]), record, step)
    slots = [camera["slot"] for camera in entry["cameras"]]
    if (
        entry["episode"] != f"{entry['shard']}#{record}"
        or not slots or slots != sorted(set(slots)) or any(type(slot) is not int or slot not in CAMERA_SLOTS for slot in slots)
        or entry["step_json"]["key"] != prefix + "step.json"
        or any(camera["key"] != prefix + f"image_{camera['slot']}.jpg" for camera in entry["cameras"])
    ):
        raise ValueError("BridgeData raw step manifest contains an invalid object key or entry")


def verify_bodies(entry: BridgeStepManifestItem, bodies: Sequence[bytes], *, strict: bool = False) -> tuple[str, bool]:
    digests = []
    objects_ok = True
    for (role, obj), body in zip(step_objects(entry), bodies, strict=True):
        digest = sha256(body).hexdigest()
        digests.append((role, digest))
        objects_ok &= len(body) == obj["size"] and digest == obj["sha256"]
    checksum = aggregate_checksum(digests)
    if strict and not objects_ok:
        raise ValueError(f"BridgeData step {entry['index']} failed object SHA-256 verification")
    if strict and checksum != entry["checksum"]:
        raise ValueError(f"BridgeData step {entry['index']} failed aggregate checksum verification")
    return checksum, objects_ok and checksum == entry["checksum"]


def packed_metadata(item: dict) -> dict:
    return {
        **{field: item[field] for field in STEP_PROVENANCE},
        **{field: bool(item[field]) for field in STEP_FLAGS},
        **{vector: [float(item[f"{vector}_{i}"]) for i in range(7)] for vector in ("state", "action")},
        "camera_slots": [slot for slot in CAMERA_SLOTS if item[f"image_{slot}"]],
    }
