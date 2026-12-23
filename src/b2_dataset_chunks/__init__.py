"""Pack small files into LitData chunks on Backblaze B2 and stream them back."""

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from litdata import StreamingDataset


def open_dataset(
    dataset: str, version: str | None = None, *, prefix: str | None = None, **streaming_dataset_options,
) -> "StreamingDataset":
    """Open a verified packed version for LitData readers and data loaders.

    The returned dataset exposes the resolved version as `packed_version`
    and its B2 object prefix as `packed_prefix`. It owns a temporary chunk
    cache, which is removed when the dataset is released. Opening a new dataset
    downloads the chunks it needs again.

    Common LitData options include `shuffle`, `seed`, `transform`,
    `max_cache_size`, and `max_pre_download`. Use `cache_dir` to choose the
    parent directory for the temporary cache.
    """
    from .catalog import Catalog
    from .litdata_io import open_verified_dataset
    from .storage import B2Storage, load_config

    catalog = Catalog(B2Storage(load_config(prefix)))
    return open_verified_dataset(catalog, dataset, version, **streaming_dataset_options)


def check_item(dataset: "StreamingDataset", item: dict) -> None:
    """Verify an unmodified item from open_dataset against its packed version's manifest."""
    from .integrity import check_item as verify

    verify(dataset, item)


def compare_sources(
    dataset: str, version: str | None = None, *, prefix: str | None = None,
    batch_size: int = 64, seed: int = 42, shuffle: bool = False,
    packed_workers: int = 8, raw_workers: int = 12, raw_threads: int = 32, repeats: int = 3, cooldown: float = 65,
    cache_limit: str | int | None = None,
    from_packed: Callable[[dict], object], from_raw: Callable[[dict[str, bytes]], object],
    collate: Callable[[list], object], make_consumer: Callable[[], Callable[[object], None]],
    note: Callable[[str], None] | None = None,
    report: Callable[[str, int, int, int, int | None], None] | None = None,
) -> dict:
    """Compare cold reads over the same dataset and batch sizes.

    Supply picklable transforms and a collate function for worker processes.
    Raw file keys are basenames with extensions, for file, stem, and folder
    grouping. Each group contains files from one directory. A worker count of
    zero runs that reader in the calling process.

    Packed data use LitData's native worker sharding and shuffle, so the reads
    can deliver the same items in different orders. The packed cache limit is
    in bytes or size units such as `512MB`. The default is the larger of 512 MB
    and three largest chunks per packed worker.

    The factory runs once per read, before timing, and returns a batch
    consumer. The result includes the effective configuration, read order, B2
    region, and a summary and per-run timings and counts for each source.
    """
    from .catalog import Catalog
    from .comparison import _compare, _parse_cache_limit, _resolve_sources, _validate_options
    from .storage import B2Storage, StorageError, load_config

    options = {
        "packed_workers": packed_workers, "raw_workers": raw_workers, "raw_threads": raw_threads,
        "repeats": repeats, "cooldown": cooldown,
    }
    _validate_options(options, batch_size)
    limit = _parse_cache_limit(cache_limit) if cache_limit is not None else None
    sources = _resolve_sources(Catalog(B2Storage(load_config(prefix))), dataset, version)

    def start_consumer(source: str):
        try:
            consume = make_consumer()
        except Exception:
            raise StorageError(f"Could not prepare the {source} batch consumer. Check make_consumer and try again.") from None

        def consume_batch(indices, batch):
            try:
                consume(batch)
            except Exception:
                raise StorageError(f"The {source} batch consumer failed. Check the consumer and try again.") from None

        return consume_batch

    return _compare(
        sources, batch_size=batch_size, seed=seed, shuffle=shuffle,
        from_packed=from_packed, from_raw=from_raw, collate=collate, make_consumer=start_consumer,
        note=note, report=report, options=options, cache_limit=limit,
    )


def save_run(
    dataset: str, record: dict, files: Mapping[str, bytes | Path], *, prefix: str | None = None,
) -> dict:
    """Save a completed run and its files under the dataset's run prefix."""
    from .catalog import Catalog
    from .runs import publish_run
    from .storage import B2Storage, load_config

    return publish_run(Catalog(B2Storage(load_config(prefix))), dataset, record, files)


def read_run_file(dataset: str, run: str, name: str = "run.json", *, prefix: str | None = None) -> bytes:
    """Read the receipt or a file declared by a completed run."""
    from .runs import read_run_file as read

    return read(dataset, run, name, prefix=prefix)
