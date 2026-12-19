"""Release shard pins and validated raw step manifest types."""

import re
from dataclasses import dataclass
from typing import TypedDict

GPU_TIERS = (25_000, 50_000, 100_000, 200_000)
MAX_JPEG_BYTES = 2 * 1024 * 1024
DEFAULT_SHARD_COUNT = 3
RLDS_UPLOAD_CONCURRENCY = 32
_TRAIN_SHARDS = 1024
_TRAIN_SHARD_NAME = re.compile(r"bridge_dataset-train[.]tfrecord-([0-9]{5})-of-01024")
CAMERA_SLOTS = range(4)
STEP_PROVENANCE = ("episode", "step", "shard", "record", "instruction")
STEP_FLAGS = ("is_first", "is_last", "is_terminal")
BRIDGE_ITEM_SCHEMA = {
    **{f"image_{slot}": "bytes" for slot in CAMERA_SLOTS},
    "index": "int",
    "episode": "str",
    "step": "int",
    "shard": "str",
    "record": "int",
    "instruction": "str",
    **dict.fromkeys(STEP_FLAGS, "int"),
    **{f"{vector}_{i}": "float" for vector in ("state", "action") for i in range(7)},
    "cameras": "str",
    "checksum": "str",
}


@dataclass(frozen=True)
class BridgeShard:
    name: str
    size_bytes: int
    sha256: str
    episodes: int
    steps: int

    def __post_init__(self):
        shard_ordinal(self.name)
        if not re.fullmatch("[0-9a-fA-F]{64}", self.sha256):
            raise ValueError("Invalid BridgeData shard SHA-256")
        if min(self.size_bytes, self.episodes, self.steps) <= 0:
            raise ValueError("BridgeData shard size and counts must be positive")
        object.__setattr__(self, "sha256", self.sha256.lower())

    @property
    def ordinal(self) -> int:
        return shard_ordinal(self.name)


def shard_ordinal(name: str) -> int:
    match = _TRAIN_SHARD_NAME.fullmatch(name)
    if match is None:
        raise ValueError("Invalid BridgeData train shard name")
    ordinal = int(match[1])
    if ordinal >= _TRAIN_SHARDS:
        raise ValueError("BridgeData shard ordinal is out of range")
    return ordinal


class BridgeRawObject(TypedDict):
    key: str
    size: int
    sha256: str


class BridgeCameraObject(BridgeRawObject):
    slot: int


class BridgeStepProvenance(TypedDict):
    episode: str
    step: int
    shard: str
    record: int
    instruction: str


class BridgeStepManifestItem(BridgeStepProvenance):
    index: int
    step_json: BridgeRawObject
    cameras: list[BridgeCameraObject]
    checksum: str
