from collections.abc import Callable
from pathlib import Path

from .catalog import Catalog
from .integrity import check_item
from .litdata_io import open_verified_dataset
from .local_files import export_files
from .storage import InputError, StorageError


def _describe(value: bytes | str | int | float) -> dict:
    if isinstance(value, bytes):
        return {"type": "bytes", "size": len(value)}
    if isinstance(value, str):
        preview = value[:72] + ("..." if len(value) > 72 else "")
        return {"type": "str", "size": len(value.encode("utf-8")), "preview": preview}
    return {"type": type(value).__name__, "size": 8, "preview": value}


def inspect_item(
    catalog: Catalog, dataset: str, version: str | None, position: int,
    destination: Path | None, *, note: Callable[[str], None],
) -> dict:
    reader = open_verified_dataset(catalog, dataset, version, max_pre_download=1)
    count = reader.packed_item_count
    if not 0 <= position < count:
        raise InputError(f"Use an item index from 0 to {count - 1:,} for version {reader.packed_version}.")
    note(f"Reading item {position:,} under prefix {reader.packed_prefix!r}.")
    # Initialize chunk caching without advancing the iterator or prefetching other chunks.
    iter(reader)
    item = reader[position]
    if item.get("index") != position:
        raise StorageError(f"Packed item {position:,} differs from the source manifest.")
    check_item(reader, item)
    exported = []
    if destination is not None:
        if not reader._receipt["custom"]:
            files = {item["path"]: item["data"]}
        else:
            files = {name: value for name, value in item.items() if isinstance(value, bytes)}
            if any("/" in name for name in files):
                raise InputError("Byte field names must be filenames for export.")
        if files:
            export_files(destination, files, overwrite_hint=" Choose a new --export-dir.")
            exported = list(files)
        else:
            note("Nothing to export. This item has no byte fields.")
    fields = {name: _describe(value) for name, value in item.items()}
    fields["checksum"]["description"] = "SHA-256 of the ordered source file paths, byte sizes, and SHA-256 hashes."
    return {
        "prefix": reader.packed_prefix, "version": reader.packed_version,
        "items": count, "index": position, "fields": fields,
        "exported": exported,
    }
