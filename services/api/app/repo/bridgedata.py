"""Bounded, anonymous access to official BridgeData V2 RLDS train shards."""

import asyncio
import time
from functools import partial
from hashlib import sha256
from pathlib import Path

import httpx

from app.repo.bridge_http import USER_AGENT as USER_AGENT
from app.repo.bridge_http import BridgeDataError as BridgeDataError
from app.repo.bridge_http import read_archive, retry_request
from app.repo.bridge_shards import CACHE_DIR, publish_shard, verified_cache_hit
from app.repo.bridge_shards import load_shard_catalog as load_shard_catalog
from app.repo.rlds import RldsStep
from app.types.bridgedata import DEFAULT_SHARD_COUNT as DEFAULT_SHARD_COUNT
from app.types.bridgedata import BridgeShard

RLDS_BASE_URL = "https://rail.eecs.berkeley.edu/datasets/bridge_release/data/tfds/bridge_dataset/1.0.0/"
PLACEHOLDER_JPEG_BYTES = 1651
PLACEHOLDER_JPEG_SHA256 = "4e207474f920185432bbf3c9a1701c25fba703ebbaabc4aabf4c7c2ca0609309"


def is_placeholder(body: bytes) -> bool:
    return len(body) == PLACEHOLDER_JPEG_BYTES and sha256(body).hexdigest() == PLACEHOLDER_JPEG_SHA256


def source_cameras(step: RldsStep) -> dict[int, bytes]:
    return {
        slot: body for slot, body in enumerate((step.image_0, step.image_1, step.image_2, step.image_3))
        if not is_placeholder(body)
    }

def download_shard(
    shard: BridgeShard,
    *,
    cache_dir: Path = CACHE_DIR,
    transport: httpx.AsyncBaseTransport | None = None,
    allow_download: bool = True,
    total_seconds: float = 900,
    force_fresh: bool = False,
) -> Path:
    """Return a verified local shard, downloading it on a cache miss if enabled."""
    deadline = time.monotonic() + total_seconds
    destination = cache_dir / f"{shard.sha256}.tfrecord"

    def remaining() -> float:
        return deadline - time.monotonic()

    async def download() -> Path:
        async with httpx.AsyncClient(transport=transport, trust_env=False, follow_redirects=False) as client:
            consume = partial(publish_shard, shard=shard, destination=destination, remaining=remaining)
            request = partial(read_archive, client, RLDS_BASE_URL + shard.name, consume)
            return await retry_request(request, remaining)

    try:
        if not force_fresh and verified_cache_hit(destination, shard, allow_download):
            return destination
        if not allow_download:
            raise BridgeDataError("BridgeData shard is absent from the cache and download is disabled")
        cache_dir.mkdir(parents=True, exist_ok=True)
        return asyncio.run(download())
    except OSError:
        raise BridgeDataError("BridgeData shard cache could not be read or written") from None
