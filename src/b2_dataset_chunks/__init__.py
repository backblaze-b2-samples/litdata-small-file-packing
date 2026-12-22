"""Pack small files into LitData chunks on Backblaze B2 and stream them back."""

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
