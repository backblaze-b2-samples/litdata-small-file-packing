"""Read packed items back from B2 with LitData `StreamingDataset` / `StreamingDataLoader`.

`BridgeStreamingDataset` lives here (not in `__main__`) so spawned DataLoader
workers re-import this module, which re-applies the boto3-only LitData
transport (see `repo/litdata_storage.py`) before any chunk is fetched.
"""

import shutil
import tempfile
import threading
import time
import weakref
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from litdata import StreamingDataLoader, StreamingDataset
from litdata.streaming.resolver import Dir
from PIL import Image

from app.repo import b2_bulk
from app.repo.litdata_storage import cache_root, dataset_uri, storage_options
from app.service import bridge_steps
from app.service.packed_index import MAX_INDEX_BYTES, InvalidIndex, validate_index
from app.service.records import index_key
from app.types.bridgedata import MAX_JPEG_BYTES, STEP_FLAGS
from app.types.runs import ExactlyOnce

MAX_FRAME_DIMENSION = 2048


def decode_frame(body: bytes) -> Image.Image:
    if len(body) > MAX_JPEG_BYTES:
        raise RuntimeError("Packed JPEG exceeds the frame byte limit")
    try:
        with Image.open(BytesIO(body), formats=["JPEG"]) as image:
            if not 0 < min(image.size) <= max(image.size) <= MAX_FRAME_DIMENSION:
                raise RuntimeError("Packed JPEG exceeds the frame dimensions")
            return image.convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError):
        raise RuntimeError("Packed JPEG cannot be decoded within the frame dimensions") from None


class BridgeStreamingDataset(StreamingDataset):
    """Read verified steps or return their aggregate checksum for benchmarking."""

    def __init__(self, *args, digest_only: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.digest_only = digest_only

    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        metadata = bridge_steps.packed_metadata(item)
        body = bridge_steps.canonical_step_json(metadata)
        slots = metadata["camera_slots"]
        digests = [
            ("step.json", sha256(body).hexdigest()),
            *((f"image_{slot}", sha256(item[f"image_{slot}"]).hexdigest()) for slot in slots),
        ]
        digest = bridge_steps.aggregate_checksum(digests)
        checked = {
            "index": item["index"],
            "sha256": digest,
            "checksum_ok": (
                bool(slots) and item["cameras"] == ",".join(map(str, slots))
                and all(item[field] in (0, 1) for field in STEP_FLAGS)
                and digest == item["checksum"]
            ),
        }
        return checked if self.digest_only else {**item, **metadata, **checked, "step_json": body}


def cache_dir_for(purpose: str, dataset_id: str, version_no: int) -> Path:
    return cache_root() / purpose / dataset_id / f"v{version_no}"


def clear_cache(path: Path) -> None:
    """Empty a LitData cache directory so the next epoch is a cold read from B2."""
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)


def open_dataset(
    dataset_id: str, version_no: int, cache_dir: Path, *, shuffle: bool = False, keep_snapshot: bool = False,
    digest_only: bool = False, max_cache_size: str | None = None,
) -> BridgeStreamingDataset:
    uri = dataset_uri(dataset_id, version_no)
    cache_dir.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="snapshot-", dir=cache_dir)).resolve()
    path = root / "index.json"
    try:
        remote = uri.startswith("s3://")
        if remote:
            body = b2_bulk.get_bytes(index_key(dataset_id, version_no), max_bytes=MAX_INDEX_BYTES)
            if body is None or len(body) > MAX_INDEX_BYTES:
                raise InvalidIndex("LitData index is missing or exceeds the size limit")
            path.write_bytes(body)
        else:
            try:
                with (Path(uri) / path.name).open("rb") as source:
                    path.write_bytes(source.read(MAX_INDEX_BYTES + 1))
            except OSError:
                raise InvalidIndex("LitData index could not be read") from None
        path.chmod(0o400)
        index = validate_index(path)
        if not remote:
            for chunk in index["chunks"]:
                name = chunk["filename"]
                (root / name).symlink_to(Path(uri).resolve() / name)
        # Dir's explicit local path bypasses LitData's remote index discovery.
        # Worker readers use the same directory and its read-only index.
        ds = BridgeStreamingDataset(
            input_dir=Dir(path=str(root), url=uri if remote else None),
            cache_dir=str(root), index_path=str(path),
            storage_options=storage_options(validated_index=path) if remote else None,
            shuffle=shuffle, digest_only=digest_only, max_cache_size=max_cache_size,
        )
    except BaseException:
        shutil.rmtree(root, ignore_errors=True)
        raise
    if keep_snapshot:
        weakref.finalize(ds, shutil.rmtree, root, ignore_errors=True)
    return ds


@contextmanager
def temporary_dataset(purpose: str, dataset_id: str, version_no: int) -> Iterator[BridgeStreamingDataset]:
    parent = cache_dir_for(purpose, dataset_id, version_no)
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as directory:
        yield open_dataset(dataset_id, version_no, Path(directory))


def make_loader(ds: StreamingDataset, batch_size: int, num_workers: int) -> StreamingDataLoader:
    return StreamingDataLoader(ds, batch_size=batch_size, num_workers=num_workers)


def epoch_digest(
    dataset_id: str,
    version_no: int,
    cache_dir: Path,
    *,
    batch_size: int = 64,
    num_workers: int = 2,
    shuffle: bool = True,
    limit: int | None = None,
    on_items: Callable[[int], None] | None = None,
) -> dict:
    """Stream one epoch (or the first `limit` items) and return per-item (index, sha256, ok).

    `on_items(n)` is called after each batch with the number of items read so far.
    """
    pairs: list[tuple[int, str, bool]] = []
    started = time.perf_counter()
    ds = open_dataset(dataset_id, version_no, cache_dir, shuffle=shuffle, digest_only=True)
    for batch in make_loader(ds, batch_size, num_workers):
        for idx, digest, ok in zip(batch["index"].tolist(), batch["sha256"], batch["checksum_ok"].tolist(), strict=True):
            pairs.append((int(idx), str(digest), bool(ok)))
        if on_items is not None:
            on_items(len(pairs))
        if limit is not None and len(pairs) >= limit:
            break
    seconds = time.perf_counter() - started
    if limit is not None:
        pairs = pairs[:limit]
    return {"pairs": pairs, "seconds": seconds, "dataset_len": len(ds)}


def check_exactly_once(pairs: list[tuple[int, str, bool]], manifest: tuple[dict, ...] | list[dict]) -> ExactlyOnce:
    """Each item read once, none missing, every recomputed sha256 equal to the raw manifest."""
    expected = {int(e["index"]): e["checksum"] for e in manifest}
    indices = [p[0] for p in pairs]
    mismatches = sum(1 for idx, digest, ok in pairs if not ok or expected.get(idx) != digest)
    unique = len(set(indices))
    passed = len(indices) == len(expected) == unique and mismatches == 0
    return ExactlyOnce(
        checked=True,
        expected=len(expected),
        yielded=len(indices),
        unique=unique,
        checksum_mismatches=mismatches,
        passed=passed,
    )


# --- random access for the item inspector -----------------------------------

_inspect_lock = threading.Lock()
_inspect_cache: "OrderedDict[tuple[str, int], BridgeStreamingDataset]" = OrderedDict()


def read_item(dataset_id: str, version_no: int, position: int) -> dict:
    """`ds[position]` through StreamingDataset random access.

    LitData 0.2.76 opens a StreamingDataset with on-demand bytes on, so indexing
    it outside an iteration does not download the chunk: it issues two ranged
    GETs against the chunk on B2 (the item's offset pair from the chunk header,
    then that item's bytes) and caches nothing. Iterating the dataset (a
    `StreamingDataLoader` epoch) switches this off and downloads whole chunks
    into the cache instead.
    """
    key = (dataset_id, version_no)
    with _inspect_lock:
        ds = _inspect_cache.get(key)
        if ds is None:
            ds = open_dataset(dataset_id, version_no, cache_dir_for("inspect", *key), keep_snapshot=True)
            _inspect_cache[key] = ds
            while len(_inspect_cache) > 4:
                _inspect_cache.popitem(last=False)
        _inspect_cache.move_to_end(key)
        if position < 0 or position >= len(ds):
            raise IndexError(f"position {position} outside 0..{len(ds) - 1}")
        item = ds[position]
        remaining = position
        for filename, (start, end) in zip(ds.subsampled_files, ds.region_of_interest, strict=True):
            if remaining < end - start:
                item["chunk_filename"] = filename
                break
            remaining -= end - start
    return item


def forget_dataset(dataset_id: str) -> None:
    with _inspect_lock:
        for key in [k for k in _inspect_cache if k[0] == dataset_id]:
            del _inspect_cache[key]
