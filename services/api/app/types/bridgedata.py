"""Validated selections, inventories, and release shard pins."""

import re
from dataclasses import dataclass
from typing import TypedDict

DIRECTORY_NAME = r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}"
GROUP_NAME = r"[0-9]{2}"
DATE_NAME = r"[0-9]{4}-[0-9]{2}-[0-9]{2}_[0-9]{2}-[0-9]{2}-[0-9]{2}"
NUMBER = r"(?:0|[1-9][0-9]{0,5})"
EPISODE_PATH = (
    rf"{DIRECTORY_NAME}/{DIRECTORY_NAME}/{GROUP_NAME}/{DATE_NAME}/raw/"
    rf"traj_group{NUMBER}/traj{NUMBER}"
)
FRAME_PATH = re.compile(rf"{EPISODE_PATH}/images0/im_({NUMBER})\.jpg")
MAX_FRAMES = 200_000
MAX_JPEG_BYTES = 2 * 1024 * 1024
DEFAULT_SHARD_COUNT = 3
_TRAIN_SHARDS = 1024
_TRAIN_SHARD_NAME = re.compile(r"bridge_dataset-train[.]tfrecord-([0-9]{5})-of-01024")
GPU_TIERS = (25_000, 50_000, 100_000, MAX_FRAMES)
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
class BridgeSelection:
    collection: str
    task: str
    first_group: int
    last_group: int

    def __post_init__(self):
        if (
            not re.fullmatch(DIRECTORY_NAME, self.collection)
            or not re.fullmatch(DIRECTORY_NAME, self.task)
            or not 0 <= self.first_group <= self.last_group <= 99
        ):
            raise ValueError("Invalid BridgeData subset")

    def __str__(self) -> str:
        return f"{self.collection}/{self.task}/{self.first_group:02d}..{self.last_group:02d}"

    def contains(self, frame_path: str) -> bool:
        collection, task, group, _ = frame_path.split("/", 3)
        return (collection, task) == (self.collection, self.task) and self.first_group <= int(group) <= self.last_group


DEFAULT_SELECTION = BridgeSelection("datacol2_robot_desk", "fold_cloth", 25, 30)


@dataclass(frozen=True)
class BridgeFrame:
    path: str
    step: int


@dataclass(frozen=True)
class BridgeEpisode:
    path: str
    frames: tuple[BridgeFrame, ...]


@dataclass(frozen=True)
class BridgeInventory:
    episodes: tuple[BridgeEpisode, ...]
    frame_count: int
    next_episode_frames: int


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


class BridgeManifestItem(TypedDict):
    index: int
    upstream_path: str
    episode: str
    step: int
    task: str
    raw_key: str
    byte_size: int
    sha256: str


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
