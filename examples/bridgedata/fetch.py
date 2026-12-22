"""Download and verify complete, pinned BridgeData V2 shards."""

import argparse
import re
from hashlib import sha256
from http.client import HTTPException, HTTPResponse, HTTPSConnection, IncompleteRead
from pathlib import Path
from random import uniform
from tempfile import NamedTemporaryFile
from time import monotonic, sleep

from . import catalog
from ._cli import emit
from .catalog import BridgeDataError, BridgeShard

_ARCHIVE_HOST = "rail.eecs.berkeley.edu"
_ARCHIVE_PATH = "/datasets/bridge_release/data/tfds/bridge_dataset/1.0.0/"
_HEADERS = {"User-Agent": "litdata-small-file-packing-sample/1.0", "Accept-Encoding": "identity"}
_MAX_ATTEMPTS = 8


def _retry_delay(retry_after: str, attempt: int) -> float:
    if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", retry_after):
        return min(float(retry_after), 120)
    return uniform(0, min(2 * 2**attempt, 60))


def _save_response(response: HTTPResponse, shard: BridgeShard, destination: Path, deadline: float) -> None:
    length = response.getheader("Content-Length")
    if length is not None and (
        not re.fullmatch("[0-9]+", length) or length.lstrip("0") != str(shard.size_bytes)
    ):
        raise BridgeDataError("BridgeData shard Content-Length differs from its pinned size")
    if response.getheader("Content-Encoding", "identity").lower() != "identity":
        raise BridgeDataError("BridgeData returned an unexpected transfer encoding")

    staging = None
    try:
        with NamedTemporaryFile(dir=destination.parent, prefix=".shard-", suffix=".part", delete=False) as stream:
            staging = Path(stream.name)
            digest = sha256()
            size = 0
            while monotonic() < deadline:
                block = response.read1(min(catalog.BLOCK_BYTES, shard.size_bytes - size + 1))
                if not block:
                    break
                size += len(block)
                if size > shard.size_bytes:
                    raise BridgeDataError("BridgeData shard response exceeds its pinned size")
                digest.update(block)
                stream.write(block)
        if monotonic() >= deadline:
            raise TimeoutError
        if length is not None and size < shard.size_bytes:
            raise IncompleteRead(b"", shard.size_bytes - size)
        catalog.check_pins(shard, size, digest.hexdigest())
        staging.replace(destination)
    finally:
        if staging is not None:
            staging.unlink(missing_ok=True)


def download_shard(shard: BridgeShard, *, cache_dir: Path | None = None, total_seconds: float = 900) -> Path:
    """Reuse a verified shard or download it to the local cache."""
    cache_dir = cache_dir if cache_dir is not None else catalog.CACHE_DIR
    destination = catalog.shard_path(cache_dir, shard)
    try:
        catalog.verify_shard(destination, shard)
    except (FileNotFoundError, BridgeDataError):
        pass
    else:
        return destination

    cache_dir.mkdir(parents=True, exist_ok=True)
    deadline = monotonic() + total_seconds
    failure = "BridgeData request failed or timed out"
    for attempt in range(_MAX_ATTEMPTS):
        remaining = deadline - monotonic()
        if remaining <= 0:
            break
        retry_after = ""
        # A direct HTTPS connection sends only the headers declared here and follows no redirects.
        connection = HTTPSConnection(_ARCHIVE_HOST, timeout=min(remaining, 5))
        try:
            connection.request("GET", _ARCHIVE_PATH + shard.name, headers=_HEADERS)
            with connection.getresponse() as response:
                if response.status in (429, 503):
                    retry_after = response.getheader("Retry-After", "").strip()
                    failure = "BridgeData is rate limiting requests; try again later"
                elif response.status != 200:
                    raise BridgeDataError(f"BridgeData request was refused (HTTP {response.status})")
                else:
                    _save_response(response, shard, destination, deadline)
                    return destination
        except (ConnectionError, HTTPException, TimeoutError):
            failure = "BridgeData request failed or timed out"
        finally:
            connection.close()
        if attempt + 1 == _MAX_ATTEMPTS:
            break
        delay = _retry_delay(retry_after, attempt)
        if delay >= deadline - monotonic():
            failure = "BridgeData request failed or timed out"
            break
        sleep(delay)
    raise BridgeDataError(failure)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=int, default=catalog.DEFAULT_SHARD_COUNT, help="Number of catalog shards")
    parser.add_argument("--cache-dir", type=Path, default=catalog.CACHE_DIR, help="Directory for verified shards")
    args = parser.parse_args(argv)
    try:
        shards = catalog.select_shards(args.shards)
        size = sum(shard.size_bytes for shard in shards)
        emit(f"Fetching {len(shards)} BridgeData shards ({size:,} bytes) into {args.cache_dir}", progress=True)
        for i, shard in enumerate(shards, start=1):
            emit(f"[{i}/{len(shards)}] Verifying or downloading {shard.name}", progress=True)
            download_shard(shard, cache_dir=args.cache_dir)
    except ValueError as error:
        emit(str(error), progress=True)
        return 2
    except (BridgeDataError, OSError) as error:
        emit(f"Fetch failed: {error}", progress=True)
        return 1
    except KeyboardInterrupt:
        emit("Fetch interrupted", progress=True)
        return 130
    emit(f"Verified {len(shards)} shards ({size:,} bytes) in {args.cache_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
