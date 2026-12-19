"""Bounded, anonymous access to the official BridgeData V2 archives."""

import asyncio
import re
import time
from collections.abc import Iterator, Sequence
from functools import partial
from hashlib import sha256
from html.parser import HTMLParser
from pathlib import Path

import httpx

from app.repo.bridge_http import CONCURRENCY, MAX_ATTEMPTS, read_archive, retry_request
from app.repo.bridge_http import USER_AGENT as USER_AGENT
from app.repo.bridge_http import BridgeDataError as BridgeDataError
from app.repo.bridge_shards import CACHE_DIR, EXAMPLES_DIR, publish_shard, verified_cache_hit
from app.repo.bridge_shards import load_shard_catalog as load_shard_catalog
from app.types.bridgedata import (
    DATE_NAME,
    DEFAULT_SELECTION,
    DIRECTORY_NAME,
    EPISODE_PATH,
    FRAME_PATH,
    GROUP_NAME,
    MAX_FRAMES,
    MAX_JPEG_BYTES,
    NUMBER,
    BridgeEpisode,
    BridgeFrame,
    BridgeInventory,
    BridgeSelection,
    BridgeShard,
)
from app.types.bridgedata import DEFAULT_SHARD_COUNT as DEFAULT_SHARD_COUNT

BASE_URL = "https://rail.eecs.berkeley.edu/datasets/bridge_release/raw/bridge_data_v2/"
RLDS_BASE_URL = "https://rail.eecs.berkeley.edu/datasets/bridge_release/data/tfds/bridge_dataset/1.0.0/"
MANIFEST_PATH = EXAMPLES_DIR / "bridgedata-v2.sha256"
# Allow a frame and language request per frame, plus separately bounded discovery.
_MAX_INDEX_REQUESTS = 30_000
_MAX_REQUESTS = MAX_ATTEMPTS * (2 * MAX_FRAMES + _MAX_INDEX_REQUESTS)
_MAX_EPISODE_FRAMES = 2_000


class _Index(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links: set[str] = set()

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            hrefs = [v for k, v in attrs if k == "href"]
            if len(hrefs) == 1 and hrefs[0]:
                self.links.add(hrefs[0])


def _read_manifest(path: Path) -> dict[str, str]:
    try:
        with path.open("rb") as manifest_file:
            body = manifest_file.read(2 * 1024 * 1024 + 1)
        if len(body) > 2 * 1024 * 1024:
            raise ValueError
        entries: dict[str, str] = {}
        for line in body.decode("ascii").splitlines():
            digest, _, relpath = line.partition("  ")
            if not re.fullmatch("[0-9a-f]{64}", digest) or not FRAME_PATH.fullmatch(relpath) or relpath in entries:
                raise ValueError
            entries[relpath] = digest
        if not entries:
            raise ValueError
        return entries
    except (OSError, ValueError):
        raise BridgeDataError("BridgeData SHA-256 manifest is missing or invalid") from None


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


class BridgeDataSource:
    """Single-use source session. Use from a synchronous worker with its own deadline."""

    def __init__(
        self,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        manifest_path: Path | None = None,
        max_index_bytes: int = 2 * 1024 * 1024,
        max_frame_bytes: int = MAX_JPEG_BYTES,
        total_seconds: float = 7_200,
    ):
        self._client = httpx.AsyncClient(transport=transport, trust_env=False, follow_redirects=False)
        self._runner = asyncio.Runner()
        self._deadline = time.monotonic() + total_seconds
        self._requests = 0
        self._index_requests = 0
        self._manifest_path = manifest_path if manifest_path is not None else MANIFEST_PATH
        self._digests: dict[str, str] | None = None
        self._max_index_bytes = max_index_bytes
        self._max_frame_bytes = max_frame_bytes

    def __enter__(self):
        return self

    def __exit__(self, *_):
        try:
            self._runner.run(self._client.aclose())
        finally:
            self._runner.close()

    async def _get(self, path: str, limit: int, media_type: str | None = None) -> bytes:
        async def request():
            if self._requests >= _MAX_REQUESTS:
                raise BridgeDataError("BridgeData request limit exceeded")
            self._requests += 1
            return await self._request(path, limit, media_type)

        return await retry_request(request, lambda: self._deadline - time.monotonic())

    async def _request(self, path: str, limit: int, media_type: str | None = None) -> tuple[bytes | None, str | None]:
        async def read_body(response: httpx.Response) -> bytes:
            if media_type and response.headers.get("content-type", "").split(";", 1)[0].strip().lower() != media_type:
                raise BridgeDataError("BridgeData returned an unexpected content type")
            body = bytearray()
            async for block in response.aiter_bytes():
                if len(body) + len(block) > limit:
                    raise BridgeDataError("BridgeData response exceeds its byte limit")
                body.extend(block)
            return bytes(body)

        return await read_archive(self._client, BASE_URL + path, read_body, attempt_seconds=20)

    def _children(self, parent: str, pattern: str) -> list[str]:
        self._index_requests += 1
        if self._index_requests > _MAX_INDEX_REQUESTS:
            raise BridgeDataError("BridgeData index request limit exceeded")
        page = self._runner.run(self._get(parent, self._max_index_bytes))
        index = _Index()
        try:
            index.feed(page.decode("utf-8", errors="replace"))
            index.close()
        except (ValueError, AssertionError):
            raise BridgeDataError("BridgeData index is malformed") from None
        return sorted(link for link in index.links if re.fullmatch(pattern, link))

    def _groups(self, selection: BridgeSelection | None) -> Iterator[str]:
        if selection is not None:
            task = f"{selection.collection}/{selection.task}/"
            for group in self._children(task, rf"{GROUP_NAME}/"):
                if selection.first_group <= int(group[:-1]) <= selection.last_group:
                    yield task + group
            return
        for collection in self._children("", rf"{DIRECTORY_NAME}/"):
            for task in self._children(collection, rf"{DIRECTORY_NAME}/"):
                root = collection + task
                yield from (root + group for group in self._children(root, rf"{GROUP_NAME}/"))

    def _episodes(self, selection: BridgeSelection | None) -> Iterator[BridgeEpisode]:
        # Each traversal level uses its own exact child grammar, with no URL joining or recursive descent.
        for group in self._groups(selection):
            for date in self._children(group, rf"{DATE_NAME}/"):
                dated = group + date
                for raw_link in self._children(dated, "raw/"):
                    raw = dated + raw_link
                    for traj_group in sorted(self._children(raw, rf"traj_group{NUMBER}/"), key=lambda n: int(n[10:-1])):
                        parent = raw + traj_group
                        for traj in sorted(self._children(parent, rf"traj{NUMBER}/"), key=lambda n: int(n[4:-1])):
                            path = parent + traj
                            links = self._children(path, r"images0/|lang\.txt")
                            if links != ["images0/", "lang.txt"]:
                                continue
                            images = sorted(
                                self._children(path + "images0/", rf"im_{NUMBER}\.jpg"),
                                key=lambda n: int(n[3:-4]),
                            )
                            frames = tuple(BridgeFrame(path + "images0/" + name, int(name[3:-4])) for name in images)
                            if len(frames) > _MAX_EPISODE_FRAMES:
                                raise BridgeDataError("BridgeData episode exceeds its frame limit")
                            if frames:
                                yield BridgeEpisode(path[:-1], frames)

    def select(
        self, selection: BridgeSelection | None = DEFAULT_SELECTION, *, frame_budget: int | None = None,
    ) -> BridgeInventory:
        """Return a whole-episode prefix. Pass selection=None to traverse the official tree."""
        if frame_budget is not None and not 1 <= frame_budget <= MAX_FRAMES:
            raise ValueError("BridgeData frame budget must be between 1 and 200,000")
        episodes: list[BridgeEpisode] = []
        count = 0
        for episode in self._episodes(selection):
            size = len(episode.frames)
            if frame_budget is not None and count + size > frame_budget:
                return BridgeInventory(tuple(episodes), count, size)
            count += size
            if count > MAX_FRAMES:
                raise BridgeDataError("BridgeData selection exceeds its frame limit")
            episodes.append(episode)
            if count == frame_budget:
                break
        if selection == DEFAULT_SELECTION and frame_budget is None:
            pinned = {path for path in self._manifest() if DEFAULT_SELECTION.contains(path)}
            discovered = {frame.path for episode in episodes for frame in episode.frames}
            if not pinned or not pinned <= discovered:
                raise BridgeDataError("BridgeData inventory is missing frames from the SHA-256 manifest")
        return BridgeInventory(tuple(episodes), count, 0)

    def _manifest(self) -> dict[str, str]:
        if self._digests is None:
            self._digests = _read_manifest(self._manifest_path)
        return self._digests

    def language(self, episode: BridgeEpisode) -> str:
        if not re.fullmatch(EPISODE_PATH, episode.path):
            raise BridgeDataError("BridgeData episode path is invalid")
        body = self._runner.run(self._get(episode.path + "/lang.txt", 4096))
        first, _, _ = body.partition(b"\n")
        try:
            task = first.decode("utf-8").strip()
        except UnicodeError:
            raise BridgeDataError("BridgeData task text is invalid") from None
        if not task or not task.isprintable():
            raise BridgeDataError("BridgeData task text is invalid")
        return task

    async def _download(self, frame: BridgeFrame) -> bytes:
        match = FRAME_PATH.fullmatch(frame.path)
        if match is None or int(match[1]) != frame.step:
            raise BridgeDataError("BridgeData frame path is invalid")
        expected = self._manifest().get(frame.path)
        if expected is None and DEFAULT_SELECTION.contains(frame.path):
            raise BridgeDataError("BridgeData frame is missing from the SHA-256 manifest")
        body = await self._get(frame.path, self._max_frame_bytes, "image/jpeg")
        if not body.startswith(b"\xff\xd8\xff"):
            raise BridgeDataError("BridgeData frame is not a JPEG")
        if expected is not None and sha256(body).hexdigest() != expected:
            raise BridgeDataError("BridgeData frame failed SHA-256 verification")
        return body

    def download(self, frame: BridgeFrame) -> bytes:
        return self.download_batch([frame])[0]

    def download_batch(self, frames: Sequence[BridgeFrame]) -> list[bytes]:
        if len(frames) > CONCURRENCY:
            raise ValueError("BridgeData batch exceeds the concurrency limit")

        async def fetch():
            return await asyncio.gather(*(self._download(frame) for frame in frames), return_exceptions=True)

        bodies = self._runner.run(fetch())
        for body in bodies:
            if isinstance(body, BaseException):
                raise body
        return bodies
