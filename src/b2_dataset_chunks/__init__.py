"""Pack small files into LitData chunks on Backblaze B2 and stream them back."""

from collections.abc import Mapping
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
