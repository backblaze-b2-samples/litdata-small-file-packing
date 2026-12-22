import hashlib
import json
import math
import os
import struct
from threading import Lock
from typing import TYPE_CHECKING
from weakref import WeakKeyDictionary

from .storage import B2Storage, StorageError, decode_json

if TYPE_CHECKING:
    from .litdata_io import VerifiedDataset


RESERVED_FIELDS = {"index", "checksum", "packed_checksum"}
FIELD_SERIALIZERS = {bytes: "file", str: "text", int: "int", float: "float"}


def item_layout(item: dict) -> dict[str, str]:
    """Validate types before selecting serializers, including the numeric wire limits."""
    fields = {}
    for name, value in item.items():
        kind = type(value)
        if type(name) is not str or not name:
            raise StorageError("field <name>: expected a nonempty string name.")
        if kind not in FIELD_SERIALIZERS:
            label = kind.__name__ if kind.__name__.isidentifier() else "unknown type"
            raise StorageError(f"field {name!r}: {label} is unsupported. Use bytes, str, int, or finite float.")
        if kind is float and not math.isfinite(value):
            raise StorageError(f"field {name!r}: expected a finite float.")
        if kind is int and not -(2**63) <= value < 2**63:
            raise StorageError(f"field {name!r}: expected a signed 64-bit integer.")
        try:
            name.encode("utf-8")
            if kind is str:
                value.encode("utf-8")
        except UnicodeError:
            raise StorageError(f"field {name!r}: expected valid UTF-8 text.") from None
        fields[name] = FIELD_SERIALIZERS[kind]
    return fields


def group_checksum(files: list[dict]) -> str:
    body = json.dumps(files, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(body).hexdigest()


def packed_checksum(fields: dict) -> str:
    """Hash ordered, length-delimited names and typed values without buffering another item."""
    digest = hashlib.sha256()
    encoders = {
        bytes: (b"b", bytes),
        str: (b"s", lambda value: value.encode("utf-8")),
        int: (b"i", lambda value: struct.pack(">q", value)),
        float: (b"f", lambda value: struct.pack(">d", value)),
    }
    for name, value in sorted(fields.items()):
        tag, encode = encoders[type(value)]
        encoded_name, encoded_value = name.encode("utf-8"), encode(value)
        digest.update(struct.pack(">Q", len(encoded_name)))
        digest.update(encoded_name)
        digest.update(tag)
        digest.update(struct.pack(">Q", len(encoded_value)))
        digest.update(encoded_value)
    return digest.hexdigest()


def verify_item(item: dict, entry: dict, *, custom: bool) -> None:
    position = entry["index"]
    files = entry["files"]
    if (
        item.get("index") != position or item.get("checksum") != entry["checksum"]
        or group_checksum(files) != entry["checksum"]
    ):
        raise StorageError(f"Packed item {position:,} differs from the source manifest.")
    if custom:
        fields = {name: value for name, value in item.items() if name not in RESERVED_FIELDS}
        expected = entry.get("packed_checksum")
        if item.get("packed_checksum") != expected or packed_checksum(fields) != expected:
            raise StorageError(f"Item {position:,} failed packed checksum verification.")
    else:
        (file,) = files
        data = item.get("data")
        if (
            item.get("path") != file["path"] or type(data) is not bytes
            or len(data) != file["size"] or hashlib.sha256(data).hexdigest() != file["sha256"]
        ):
            raise StorageError(f"Packed item {position:,} differs from the source manifest.")


def read_manifest(storage: B2Storage, prefix: str, receipt: dict) -> dict:
    from .catalog import MANIFEST

    body = storage.read_bytes(prefix + MANIFEST, scope=prefix)
    if body is None or hashlib.sha256(body).hexdigest() != receipt.get("manifest_sha256"):
        raise StorageError(f"Packed manifest is missing or has the wrong digest under prefix {prefix!r}.")
    try:
        manifest = decode_json(body)
        if (
            isinstance(manifest["items"], list) and len(manifest["items"]) == receipt["item_count"]
            and manifest["fields"] == receipt["fields"]
        ):
            return manifest
    except (KeyError, TypeError, ValueError, RecursionError):
        pass
    raise StorageError(f"Invalid packed manifest under prefix {prefix!r}.")


# Keep the client and cached manifest out of the dataset serialized to loader workers.
_manifests: WeakKeyDictionary["VerifiedDataset", tuple[int, B2Storage, dict | None]] = WeakKeyDictionary()
_manifest_lock = Lock()


def bind_manifest(dataset: "VerifiedDataset", storage: B2Storage) -> None:
    with _manifest_lock:
        _manifests[dataset] = (os.getpid(), storage, None)


def check_item(dataset: "VerifiedDataset", item: dict) -> None:
    from .litdata_io import VerifiedDataset

    if not isinstance(dataset, VerifiedDataset):
        raise StorageError("Check items using a dataset from open_dataset.")
    position = item.get("index") if isinstance(item, dict) else None
    if type(position) is not int or not 0 <= position < dataset.packed_item_count:
        raise StorageError("Packed item has an invalid manifest position.")
    receipt = dataset._receipt
    with _manifest_lock:
        owner, storage, manifest = _manifests.get(dataset, (0, None, None))
        if owner != os.getpid():
            raise StorageError("Check items in the process that opened the packed dataset.")
        if manifest is None:
            manifest = read_manifest(storage, dataset.packed_prefix, receipt)
            _manifests[dataset] = (owner, storage, manifest)
    try:
        entry = manifest["items"][position]
        if entry["index"] == position and item_layout(item) == receipt["fields"]:
            verify_item(item, entry, custom=receipt["custom"])
            return
    except (KeyError, TypeError, ValueError, RecursionError):
        pass
    raise StorageError(f"Packed item {position:,} differs from the source manifest.")
