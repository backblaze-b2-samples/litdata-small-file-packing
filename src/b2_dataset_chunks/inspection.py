import hashlib
from collections.abc import Callable
from pathlib import Path

from .catalog import MANIFEST, Catalog
from .litdata_io import VerifiedDataset, open_verified_dataset
from .local_files import export_files
from .storage import InputError, StorageError, decode_json


def _manifest_item(catalog: Catalog, reader: VerifiedDataset, position: int) -> dict:
    prefix = reader.packed_prefix
    body = catalog.storage.read_bytes(prefix + MANIFEST, scope=prefix)
    if body is None or hashlib.sha256(body).hexdigest() != reader._receipt.get("manifest_sha256"):
        raise StorageError(f"Packed manifest is missing or has the wrong digest under prefix {prefix!r}.")
    try:
        manifest = decode_json(body)
        entry = manifest["items"][position]
        if entry["index"] == position and isinstance(entry["files"], list) and entry["files"]:
            return entry
    except (IndexError, KeyError, TypeError, ValueError, RecursionError):
        pass
    raise StorageError(f"Invalid manifest entry for item {position:,} under prefix {prefix!r}.")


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
    exported = []
    if destination is not None:
        entry = _manifest_item(catalog, reader, position)
        if len(entry["files"]) == 1 and set(item) == {"path", "data", "index", "checksum"}:
            files = {item["path"]: item["data"]}
        else:
            files = {name: value for name, value in item.items() if isinstance(value, bytes)}
            if any("/" in name for name in files):
                raise InputError("Byte field names must be filenames for export.")
        export_files(destination, files)
        exported = list(files)
    return {
        "prefix": reader.packed_prefix, "version": reader.packed_version,
        "items": count, "index": position, "fields": {name: _describe(value) for name, value in item.items()},
        "exported": exported,
    }
