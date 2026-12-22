import math
import os
import re
import signal
import stat
import subprocess
import sys
from contextlib import suppress
from functools import partial
from pathlib import Path
from time import monotonic, sleep

from .catalog import INDEX
from .local_files import open_local_file
from .storage import InputError, StorageError, decode_json

MAX_INDEX_BYTES = 32 * 1024 * 1024
MAX_CHUNK_BYTES = 2**32 - 1
MAX_ITEMS = 2**32 - 1
_SERIALIZERS = {bytes: "file", str: "text", int: "int", float: "float"}
_NULL_CONFIG = {
    "compression", "compression_level", "compression_batch_size",
    "ipc_compression", "chunk_size", "encryption",
}
_CONFIG_FIELDS = _NULL_CONFIG | {"chunk_bytes", "data_format", "data_spec", "item_loader", "types"}
_CHUNK_FIELDS = {"filename", "chunk_size", "chunk_bytes", "dim"}
_LEAF = {"type": None, "context": None, "children_spec": []}


class InvalidIndex(StorageError):
    """A missing, malformed, or unsupported LitData index."""


def parse_chunk_size(value: str | int) -> int:
    # The pinned library exposes the size parser through optimize(), without a public validator.
    from litdata.utilities.format import _convert_bytes_to_int

    try:
        if isinstance(value, str):
            size = int(value) if value.isdecimal() else _convert_bytes_to_int(value)
        else:
            size = value
        if _bounded_int(size, MAX_CHUNK_BYTES):
            return size
    except (ValueError, OverflowError):
        pass
    raise InputError("Use a positive chunk size below 4 GiB, such as 16MB.")


def _bounded_int(value: object, limit: int) -> bool:
    return type(value) is int and 0 < value <= limit


def _flat_fields(config: dict) -> list[str]:
    spec = decode_json(config["data_spec"])
    if not isinstance(spec, list) or len(spec) != 2 or type(spec[0]) is not int or spec[0] != 1:
        raise ValueError
    tree = spec[1]
    if not isinstance(tree, dict) or tree.keys() != _LEAF.keys() or tree["type"] != "builtins.dict":
        raise ValueError
    names = decode_json(tree["context"])
    if (
        not isinstance(names, list) or not names
        or any(type(name) is not str or not name for name in names)
        or len(names) != len(set(names))
        or tree["children_spec"] != [_LEAF] * len(names)
    ):
        raise ValueError
    types = config["types"]
    if (
        not isinstance(types, dict) or set(types) != set(names)
        or [types[name] for name in names] != config["data_format"]
        or any(serializer not in _SERIALIZERS.values() for serializer in types.values())
    ):
        raise ValueError
    return names


def validate_index(body: bytes, *, items: int | None = None) -> dict:
    """Check the index before LitData selects its loader or serializers."""
    try:
        if not 0 < len(body) <= MAX_INDEX_BYTES:
            raise ValueError
        index = decode_json(body.decode("utf-8"))
        if not isinstance(index, dict) or index.keys() - {"config", "chunks", "updated_at"}:
            raise ValueError
        if "updated_at" in index and not re.fullmatch(r"[0-9]{1,20}(?:\.[0-9]{1,20})?", index["updated_at"]):
            raise ValueError
        config, chunks = index["config"], index["chunks"]
        if (
            not isinstance(config, dict) or config.keys() != _CONFIG_FIELDS
            or any(config[key] is not None for key in _NULL_CONFIG)
            or config["item_loader"] != "PyTreeLoader"
            or not _bounded_int(config["chunk_bytes"], MAX_CHUNK_BYTES)
            or not isinstance(chunks, list) or not chunks
        ):
            raise ValueError
        _flat_fields(config)
        seen = set()
        count = 0
        for chunk in chunks:
            if (
                not isinstance(chunk, dict) or chunk.keys() != _CHUNK_FIELDS
                or not re.fullmatch(r"chunk-[0-9]{1,20}-[0-9]{1,20}\.bin", chunk["filename"])
                or chunk["filename"] in seen or chunk["dim"] is not None
                or not _bounded_int(chunk["chunk_size"], MAX_ITEMS)
                or not _bounded_int(chunk["chunk_bytes"], MAX_CHUNK_BYTES)
                or chunk["chunk_bytes"] < 4 * (chunk["chunk_size"] + 2)
            ):
                raise ValueError
            seen.add(chunk["filename"])
            count += chunk["chunk_size"]
        if count > MAX_ITEMS:
            raise ValueError
    except (KeyError, TypeError, ValueError, RecursionError):
        raise InvalidIndex("LitData index is malformed or uses an unsupported format.") from None
    if items is not None and count != items:
        raise InvalidIndex("LitData index item count differs from the manifest.")
    return index


def read_index(directory: Path, *, items: int) -> tuple[bytes, dict]:
    try:
        with open_local_file(directory, INDEX) as file:
            body = file.read(MAX_INDEX_BYTES + 1)
    except OSError:
        raise InvalidIndex("LitData index is missing. Packing produced incomplete output.") from None
    return body, validate_index(body, items=items)


def verify_chunks(directory: Path, index: dict) -> None:
    for chunk in index["chunks"]:
        path = directory / chunk["filename"]
        try:
            info = path.lstat()
            if stat.S_ISREG(info.st_mode) and info.st_size == chunk["chunk_bytes"]:
                continue
        except OSError:
            pass
        raise InvalidIndex(f"LitData chunk {path.name!r} is missing or has the wrong size.")


def item_layout(item: dict) -> dict[str, str]:
    """Validate types before selecting serializers, including the numeric wire limits."""
    fields = {}
    for name, value in item.items():
        kind = type(value)
        if (
            type(name) is not str or not name or kind not in _SERIALIZERS
            or (kind is float and not math.isfinite(value))
            or (kind is int and not -(2**63) <= value < 2**63)
        ):
            raise StorageError(f"Packed field {name!r} has an unsupported name or value.")
        fields[name] = _SERIALIZERS[kind]
    return fields


def wrap_item(item: dict) -> dict:
    from litdata import File, Text

    item_layout(item)
    wrappers = {bytes: lambda value: File(bytes=value), str: lambda value: Text(text=value)}
    return {name: wrappers[type(value)](value) if type(value) in wrappers else value for name, value in item.items()}


def _group_exists(group: int) -> bool:
    try:
        os.killpg(group, 0)
    except ProcessLookupError:
        return False
    return True


def _stop_group(child: subprocess.Popen) -> None:
    if not _group_exists(child.pid):
        child.wait()
        return
    with suppress(ProcessLookupError):
        os.killpg(child.pid, signal.SIGTERM)
    deadline = monotonic() + 2
    while monotonic() < deadline:
        child.poll()
        if not _group_exists(child.pid):
            break
        sleep(0.03)
    else:
        with suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGKILL)
    child.wait()


def run_optimizer(work: Path, *, items: int, chunk_bytes: int, workers: int) -> tuple[bytes, dict]:
    """Run one ordered optimizer in its own session and verify exit completeness."""
    env = {
        **os.environ,
        "DATA_OPTIMIZER_CACHE_FOLDER": str(work / "optimizer-chunks"),
        "DATA_OPTIMIZER_DATA_CACHE_FOLDER": str(work / "optimizer-data"),
    }
    child = subprocess.Popen(
        [sys.executable, "-m", "b2_dataset_chunks.litdata_io", str(work),
         str(items), str(chunk_bytes), str(min(workers, items))],
        env=env, stdout=2, start_new_session=True,
    )
    try:
        code = child.wait()
    finally:
        _stop_group(child)
    if code:
        raise StorageError("LitData packing failed. Check the input files and available disk space.")
    return read_index(work / "packed", items=items)


def _child() -> int:
    from litdata import optimize

    from .packing import build_item

    directory, items, size, workers = sys.argv[1:]
    work = Path(directory)
    optimize(
        fn=partial(build_item, work=str(work)),
        inputs=list(range(int(items))),
        output_dir=str(work / "packed"),
        chunk_bytes=int(size),
        num_workers=int(workers),
        keep_data_ordered=True,
        reorder_files=False,
        start_method="spawn",
        verbose=False,
    )
    return 0


def local_items(directory: Path, index: dict):
    """Open the private, validated output and read every position in index order."""
    from litdata import StreamingDataset

    names = _flat_fields(index["config"])
    dataset = StreamingDataset(str(directory), cache_dir=str(directory), shuffle=False)
    for position in range(len(dataset)):
        item = dataset[position]
        if type(item) is not dict or list(item) != names or item_layout(item) != index["config"]["types"]:
            raise InvalidIndex(f"LitData item {position:,} does not match the verified field layout.")
        yield item


if __name__ == "__main__":
    raise SystemExit(_child())
