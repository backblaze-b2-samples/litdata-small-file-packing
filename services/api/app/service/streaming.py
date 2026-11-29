"""Read packed items back from B2 with LitData `StreamingDataset` / `StreamingDataLoader`.

`SensorStreamingDataset` lives here (not in `__main__`) so spawned DataLoader
workers re-import this module, which re-applies the boto3-only LitData
transport (see `repo/litdata_storage.py`) before any chunk is fetched.
"""

import shutil
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path

from litdata import StreamingDataLoader, StreamingDataset

from app.repo.litdata_storage import cache_root, dataset_uri, storage_options
from app.service.sensors import decode_files, item_sha256
from app.types.runs import ExactlyOnce


class SensorStreamingDataset(StreamingDataset):
    """Decodes the packed file bytes and re-hashes them on every read.

    `raw=True` also returns the original bytes and named telemetry (the item
    inspector); training keeps batches to arrays only.
    """

    def __init__(self, *args, raw: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.raw = raw

    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        files = (bytes(item["frame_png"]), bytes(item["lidar_npy"]), bytes(item["telemetry_json"]))
        digest = item_sha256(*files)
        decoded = decode_files(*files)
        out = {
            "index": int(item["index"]),
            "label": int(item["label"]),
            "frame": decoded["frame"],
            "lidar": decoded["lidar"],
            "telemetry": decoded["telemetry"],
            "sha256": digest,
            "checksum_ok": digest == item["sha256"],
        }
        if self.raw:
            out["frame_png"] = files[0]
            out["telemetry_dict"] = decoded["telemetry_dict"]
        return out


def cache_dir_for(purpose: str, dataset_id: str, version_no: int) -> Path:
    return cache_root() / purpose / dataset_id / f"v{version_no}"


def clear_cache(path: Path) -> None:
    """Empty a LitData cache directory so the next epoch is a cold read from B2."""
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)


def open_dataset(
    dataset_id: str, version_no: int, cache_dir: Path, *, shuffle: bool = False, raw: bool = False
) -> SensorStreamingDataset:
    return SensorStreamingDataset(
        input_dir=dataset_uri(dataset_id, version_no),
        cache_dir=str(cache_dir),
        storage_options=storage_options(),
        shuffle=shuffle,
        raw=raw,
    )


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
    ds = open_dataset(dataset_id, version_no, cache_dir, shuffle=shuffle)
    pairs: list[tuple[int, str, bool]] = []
    started = time.perf_counter()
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
    return item


def forget_dataset(dataset_id: str) -> None:
    with _inspect_lock:
        for key in [k for k in _inspect_cache if k[0] == dataset_id]:
            del _inspect_cache[key]
