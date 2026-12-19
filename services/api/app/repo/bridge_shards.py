"""Local catalog and verified cache for BridgeData V2 RLDS train shards."""

import os
import re
import threading
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import httpx

from app.repo.bridge_http import BridgeDataError
from app.types.bridgedata import BridgeShard

EXAMPLES_DIR = Path(__file__).resolve().parents[4] / "examples"
CATALOG_PATH = EXAMPLES_DIR / "bridgedata-v2-shards.tsv"
CACHE_DIR = EXAMPLES_DIR / "bridgedata-v2"
_HEADER = "name\tbytes\tsha256\tepisodes\tsteps"
_MAX_CATALOG_BYTES = 256 * 1024
_CACHE_LOCK = threading.Lock()


def load_shard_catalog(path: Path = CATALOG_PATH) -> tuple[BridgeShard, ...]:
    try:
        with path.open("rb") as stream:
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


def _verify_pins(shard: BridgeShard, size: int, digest: str) -> None:
    if size != shard.size_bytes:
        raise BridgeDataError("BridgeData shard size differs from its pinned size")
    if digest != shard.sha256:
        raise BridgeDataError("BridgeData shard failed SHA-256 verification")


def verify_shard(path: Path, shard: BridgeShard) -> None:
    """Check the size and digest without modifying the file."""
    if path.is_symlink():
        raise BridgeDataError("BridgeData shard cache entry is a symbolic link")
    with path.open("rb") as stream:
        if os.fstat(stream.fileno()).st_size != shard.size_bytes:
            raise BridgeDataError("BridgeData cached shard size differs from its pinned size")
        digest = sha256()
        size = 0
        while block := stream.read(min(64 * 1024, shard.size_bytes - size + 1)):
            size += len(block)
            if size > shard.size_bytes:
                raise BridgeDataError("BridgeData cached shard exceeds its pinned size")
            digest.update(block)
    _verify_pins(shard, size, digest.hexdigest())


def verified_cache_hit(path: Path, shard: BridgeShard, allow_download: bool) -> bool:
    with _CACHE_LOCK:
        try:
            verify_shard(path, shard)
        except FileNotFoundError:
            return False
        except BridgeDataError:
            path.unlink(missing_ok=True)
            if not allow_download:
                raise
            return False
    return True


async def publish_shard(
    response: httpx.Response, shard: BridgeShard, destination: Path, remaining: Callable[[], float],
) -> Path:
    length = response.headers.get("content-length")
    if length is not None and (
        not re.fullmatch("[0-9]+", length) or length.lstrip("0") != str(shard.size_bytes)
    ):
        raise BridgeDataError("BridgeData shard Content-Length differs from its pinned size")

    staging = None
    try:
        with NamedTemporaryFile(dir=destination.parent, prefix=".rlds-", suffix=".part", delete=False) as stream:
            staging = Path(stream.name)
            digest = sha256()
            size = 0
            async for block in response.aiter_bytes():
                if remaining() <= 0:
                    raise TimeoutError
                size += len(block)
                if size > shard.size_bytes:
                    raise BridgeDataError("BridgeData shard response exceeds its pinned size")
                digest.update(block)
                stream.write(block)
        _verify_pins(shard, size, digest.hexdigest())
        with _CACHE_LOCK:
            if remaining() <= 0:
                raise TimeoutError
            staging.replace(destination)
        return destination
    finally:
        if staging is not None:
            staging.unlink(missing_ok=True)
