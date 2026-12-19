"""Allow only the flat RLDS index schema with bytes, str, int and float serializers."""

import json
import os
import re
import stat
from pathlib import Path

from app.repo.bridge_shards import CATALOG_PATH, load_shard_catalog
from app.types.bridgedata import BRIDGE_ITEM_SCHEMA

# Leave room for the final whole shard at the largest supported dataset size.
# API-only deployments without the example catalog retain the base bound.
_PINS = load_shard_catalog() if CATALOG_PATH.exists() else ()
MAX_STEPS = 200_000 + max((pin.steps for pin in _PINS), default=0)
MAX_INDEX_BYTES = 32 * 1024 * 1024
_CHUNK_FILENAME = re.compile(r"chunk-[0-9]+-[0-9]+\.bin")
_NULL_CONFIG_FIELDS = {
    "compression", "compression_level", "compression_batch_size",
    "ipc_compression", "chunk_size", "encryption",
}
_CONFIG_FIELDS = _NULL_CONFIG_FIELDS | {"chunk_bytes", "data_format", "data_spec", "item_loader", "types"}
_CHUNK_FIELDS = {"filename", "chunk_size", "chunk_bytes", "dim"}
_LEAF = {"type": None, "context": None, "children_spec": []}


class InvalidIndex(RuntimeError):
    """A missing, malformed or unsupported packed index."""


def _unique_fields(pairs: list[tuple[str, object]]) -> dict:
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("duplicate JSON field")
    return out


def _json(body: str | bytes):
    return json.loads(body, object_pairs_hook=_unique_fields)


def _valid_schema(config: dict) -> bool:
    schema = BRIDGE_ITEM_SCHEMA
    if config["types"] != schema or config["data_format"] != list(schema.values()):
        return False
    spec = _json(config["data_spec"])
    if not isinstance(spec, list) or len(spec) != 2 or type(spec[0]) is not int or spec[0] != 1:
        return False
    tree = spec[1]
    return (
        isinstance(tree, dict)
        and tree.keys() == _LEAF.keys()
        and tree["type"] == "builtins.dict"
        and _json(tree["context"]) == list(schema)
        and tree["children_spec"] == [_LEAF] * len(schema)
    )


def _bounded_int(value: object, upper: int) -> bool:
    return type(value) is int and 0 < value <= upper


def validate_index(path: Path) -> dict:
    """Check a regular local file before passing its exact path to LitData."""
    try:
        with open(path, "rb", opener=lambda name, flags: os.open(
            name, flags | os.O_NOFOLLOW | os.O_NONBLOCK,
        )) as file:
            info = os.fstat(file.fileno())
            if not stat.S_ISREG(info.st_mode) or not _bounded_int(info.st_size, MAX_INDEX_BYTES):
                raise ValueError
            body = file.read(MAX_INDEX_BYTES + 1)
        if len(body) > MAX_INDEX_BYTES:
            raise ValueError
        index = _json(body.decode("utf-8"))
        if not isinstance(index, dict) or index.keys() - {"chunks", "config", "updated_at"}:
            raise ValueError
        if "updated_at" in index and (
            not isinstance(index["updated_at"], str)
            or not re.fullmatch(r"[0-9]{1,20}(?:\.[0-9]{1,20})?", index["updated_at"])
        ):
            raise ValueError
        config, chunks = index["config"], index["chunks"]
        if (
            not isinstance(config, dict)
            or config.keys() != _CONFIG_FIELDS
            or any(config[key] is not None for key in _NULL_CONFIG_FIELDS)
            or config["item_loader"] != "PyTreeLoader"
            or not _bounded_int(config["chunk_bytes"], 2**32 - 1)
            or not _valid_schema(config)
            or not isinstance(chunks, list)
            or not 0 < len(chunks) <= MAX_STEPS
        ):
            raise ValueError
        seen = set()
        count = 0
        for chunk in chunks:
            if (
                not isinstance(chunk, dict)
                or chunk.keys() != _CHUNK_FIELDS
                or not isinstance(chunk["filename"], str)
                or not _CHUNK_FILENAME.fullmatch(chunk["filename"])
                or chunk["filename"] in seen
                or not _bounded_int(chunk["chunk_size"], MAX_STEPS)
                or not _bounded_int(chunk["chunk_bytes"], 2**32 - 1)
                or chunk["dim"] is not None
            ):
                raise ValueError
            seen.add(chunk["filename"])
            count += chunk["chunk_size"]
        if count > MAX_STEPS:
            raise ValueError
        return index
    except (OSError, ValueError, TypeError, KeyError, RecursionError):
        raise InvalidIndex("LitData index is missing, malformed, or unsupported") from None
