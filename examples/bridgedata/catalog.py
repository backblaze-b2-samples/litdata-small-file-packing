"""Read the pinned shard catalog and verify cached files."""

import os
import re
import stat
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

CATALOG_PATH = Path(__file__).with_name("bridgedata-v2-shards.tsv")
CACHE_DIR = Path(__file__).resolve().parents[2] / ".work" / "bridgedata" / "shards"
DEFAULT_SHARD_COUNT = 12
BLOCK_BYTES = 64 * 1024
_HEADER = "name\tbytes\tsha256\tepisodes\tsteps"
_MAX_CATALOG_BYTES = 256 * 1024
_SHARD_NAME = re.compile(r"bridge_dataset-train[.]tfrecord-([0-9]{5})-of-01024")


class BridgeDataError(RuntimeError):
    """A shard or input error safe to show on the command line."""


@dataclass(frozen=True)
class BridgeShard:
    name: str
    size_bytes: int
    sha256: str
    episodes: int
    steps: int

    def __post_init__(self):
        if not 0 <= self.ordinal < 1024:
            raise ValueError("BridgeData shard ordinal is out of range")
        if not re.fullmatch("[0-9a-fA-F]{64}", self.sha256):
            raise ValueError("Invalid BridgeData shard SHA-256")
        if min(self.size_bytes, self.episodes, self.steps) <= 0:
            raise ValueError("BridgeData shard size and counts must be positive")
        object.__setattr__(self, "sha256", self.sha256.lower())

    @property
    def ordinal(self) -> int:
        match = _SHARD_NAME.fullmatch(self.name)
        if match is None:
            raise ValueError("Invalid BridgeData train shard name")
        return int(match[1])


def load_shard_catalog(path: Path | None = None) -> tuple[BridgeShard, ...]:
    try:
        with (path or CATALOG_PATH).open("rb") as stream:
            contents = stream.read(_MAX_CATALOG_BYTES + 1)
        if len(contents) > _MAX_CATALOG_BYTES:
            raise ValueError
        header, _, body = contents.decode("ascii").partition("\n")
        if header.rstrip("\r") != _HEADER:
            raise ValueError
    except (OSError, ValueError):
        raise BridgeDataError("BridgeData has a missing or invalid shard catalog") from None

    shards: list[BridgeShard] = []
    for line_number, line in enumerate(body.splitlines(), start=2):
        try:
            name, size, digest, episodes, steps = line.split("\t")
            if any(not re.fullmatch("[0-9]+", value) for value in (size, episodes, steps)):
                raise ValueError
            shard = BridgeShard(name, int(size), digest, int(episodes), int(steps))
        except ValueError:
            raise BridgeDataError(f"BridgeData has an invalid shard catalog row at line {line_number}") from None
        if shards and shard.ordinal <= shards[-1].ordinal:
            raise BridgeDataError("BridgeData shard catalog ordinals must be strictly increasing")
        shards.append(shard)
    return tuple(shards)


def select_shards(count: int) -> tuple[BridgeShard, ...]:
    pins = load_shard_catalog()
    if not 1 <= count <= len(pins):
        raise ValueError(f"--shards must be between 1 and {len(pins)}")
    return pins[:count]


def shard_path(cache_dir: Path, shard: BridgeShard) -> Path:
    return cache_dir / f"{shard.sha256}.tfrecord"


def check_pins(shard: BridgeShard, size: int, digest: str) -> None:
    if size != shard.size_bytes:
        raise BridgeDataError("BridgeData shard size differs from its pinned size")
    if digest != shard.sha256:
        raise BridgeDataError("BridgeData shard failed SHA-256 verification")


def verify_shard(path: Path, shard: BridgeShard) -> None:
    """Check the size and digest without modifying the file."""
    if not stat.S_ISREG(path.lstat().st_mode):
        raise BridgeDataError("BridgeData shard cache entry must be a regular file")
    with path.open("rb") as stream:
        if os.fstat(stream.fileno()).st_size != shard.size_bytes:
            raise BridgeDataError("BridgeData cached shard size differs from its pinned size")
        digest = sha256()
        size = 0
        while block := stream.read(min(BLOCK_BYTES, shard.size_bytes - size + 1)):
            size += len(block)
            if size > shard.size_bytes:
                raise BridgeDataError("BridgeData cached shard exceeds its pinned size")
            digest.update(block)
    check_pins(shard, size, digest.hexdigest())
