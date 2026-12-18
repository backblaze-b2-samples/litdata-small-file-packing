"""Read packed items back from B2 with LitData `StreamingDataset` / `StreamingDataLoader`.

`SensorStreamingDataset` lives here (not in `__main__`) so spawned DataLoader
workers re-import this module, which re-applies the boto3-only LitData
transport (see `repo/litdata_storage.py`) before any chunk is fetched.
"""

import shutil
import tempfile
import threading
import time
import weakref
from collections import OrderedDict
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path

from litdata import StreamingDataLoader, StreamingDataset
from litdata.streaming.resolver import Dir

from app.repo import b2_bulk
from app.repo.litdata_storage import cache_root, dataset_uri, storage_options
from app.service.packed_index import MAX_INDEX_BYTES, InvalidIndex, validate_index
from app.service.records import index_key
from app.service.sensors import decode_files, item_sha256
from app.types.runs import ExactlyOnce


class SensorStreamingDataset(StreamingDataset):
    """Decodes the packed file bytes and re-hashes them on every read.

    `raw=True` also returns the original bytes and named telemetry (the item
    inspector); training keeps batches to arrays only.
    """

    def __init__(self, *args, raw: bool = False, digest_only: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.raw = raw
        self.digest_only = digest_only

    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        if "image" in item:
            digest = sha256(item["image"]).hexdigest()
            checked = self._checked(item, digest)
            checked["checksum_ok"] &= item["byte_size"] == len(item["image"])
            return checked if self.digest_only else {**item, **checked}
        files = (bytes(item["frame_png"]), bytes(item["lidar_npy"]), bytes(item["telemetry_json"]))
        digest = item_sha256(*files)
        checked = self._checked(item, digest)
        if self.digest_only:
            return checked
        decoded = decode_files(*files)
        out = {
            **checked,
            "label": int(item["label"]),
            "frame": decoded["frame"],
            "lidar": decoded["lidar"],
            "telemetry": decoded["telemetry"],
        }
        if self.raw:
            out["frame_png"] = files[0]
            out["telemetry_dict"] = decoded["telemetry_dict"]
        return out

    @staticmethod
    def _checked(item: dict, digest: str) -> dict:
        return {"index": int(item["index"]), "sha256": digest, "checksum_ok": digest == item["sha256"]}


def cache_dir_for(purpose: str, dataset_id: str, version_no: int) -> Path:
    return cache_root() / purpose / dataset_id / f"v{version_no}"


def clear_cache(path: Path) -> None:
    """Empty a LitData cache directory so the next epoch is a cold read from B2."""
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)


def open_dataset(
    dataset_id: str, version_no: int, cache_dir: Path, *, shuffle: bool = False, raw: bool = False,
    digest_only: bool = False,
) -> SensorStreamingDataset:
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
        ds = SensorStreamingDataset(
            input_dir=Dir(path=str(root), url=uri if remote else None),
            cache_dir=str(root), index_path=str(path),
            storage_options=storage_options(validated_index=path) if remote else None,
            shuffle=shuffle, raw=raw, digest_only=digest_only,
        )
    except BaseException:
        shutil.rmtree(root, ignore_errors=True)
        raise
    if raw:
        weakref.finalize(ds, shutil.rmtree, root, ignore_errors=True)
    return ds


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
    expected = {int(e["index"]): e["sha256"] for e in manifest}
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


def not_checked(note: str) -> ExactlyOnce:
    return ExactlyOnce(
        checked=False, expected=0, yielded=0, unique=0, checksum_mismatches=0, passed=False, note=note
    )


# --- random access for the item inspector -----------------------------------

_inspect_lock = threading.Lock()
_inspect_cache: "OrderedDict[tuple[str, int], SensorStreamingDataset]" = OrderedDict()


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
            ds = open_dataset(dataset_id, version_no, cache_dir_for("inspect", *key), raw=True)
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
