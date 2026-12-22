"""Pack small files into LitData chunks on Backblaze B2 and stream them back."""

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from litdata import StreamingDataset


def open_dataset(
    dataset: str, version: str | None = None, *, prefix: str | None = None, **streaming_dataset_options,
) -> "StreamingDataset":
    """Open a verified packed version for LitData readers and data loaders."""
    from .catalog import Catalog
    from .litdata_io import open_verified_dataset
    from .storage import B2Storage, load_config

    catalog = Catalog(B2Storage(load_config(prefix)))
    return open_verified_dataset(catalog, dataset, version, **streaming_dataset_options)


def save_run(
    dataset: str, record: dict, files: Mapping[str, bytes | Path], *, prefix: str | None = None,
) -> dict:
    """Save a completed run and its files under the dataset's run prefix."""
    from .runs import save_run as publish

    return publish(dataset, record, files, prefix=prefix)


def read_run_file(dataset: str, run: str, name: str = "run.json", *, prefix: str | None = None) -> bytes:
    """Read the receipt or a file declared by a completed run."""
    from .runs import read_run_file as read

    return read(dataset, run, name, prefix=prefix)
