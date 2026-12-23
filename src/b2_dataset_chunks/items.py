import ast
import errno
import hashlib
import importlib.util
import json
import os
import shutil
import sys
from collections.abc import Callable
from contextlib import redirect_stderr, redirect_stdout
from functools import lru_cache
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from types import FunctionType

from .integrity import RESERVED_FIELDS, group_checksum, item_layout, packed_checksum
from .litdata_io import wrap_item
from .local_files import hash_file
from .storage import InputError, StorageError, encode_json

GROUPS = "groups.json"
BUILT_ITEMS = "built-items"
USER_OUTPUT = "item-output"
_LAYOUT = "item-layout-"
_FAILURES = "item-error-*"
DEFAULT_FIELDS = {"path": "text", "data": "file", "index": "int", "checksum": "text"}
# LitData treats these names as schema markers when merging worker indexes.
_CUSTOM_RESERVED_FIELDS = RESERVED_FIELDS | {"type", "kind"}


def group_paths(paths: list[str], mode: str) -> list[list[str]]:
    if mode == "file":
        return [[path] for path in sorted(paths)]
    if mode not in {"stem", "folder"}:
        raise InputError("Choose file, stem, or folder grouping.")
    groups: dict[tuple[str, ...], list[str]] = {}
    for path in sorted(paths):
        relative = PurePosixPath(path)
        parent = path.rpartition("/")[0]
        key = (parent, relative.stem) if mode == "stem" else (parent,)
        groups.setdefault(key, []).append(path)
    return [groups[key] for key in sorted(groups)]


def resolve_item_function(value: str) -> tuple[str, str]:
    filename, separator, name = value.rpartition(":")
    if not separator or not filename or not name.isidentifier():
        raise InputError("Use --item-fn FILE:FUNCTION, for example --item-fn item.py:build_item.")
    path = Path(filename)
    try:
        path = path.resolve(strict=True)
        if path.suffix != ".py" or not path.is_file():
            raise InputError(f"Item function path {str(path)!r} must be a Python file.")
        source = ast.parse(path.read_bytes(), filename=str(path))
    except (OSError, SyntaxError, ValueError):
        raise InputError(f"Could not read a valid Python item function from {filename!r}.") from None
    if not any(isinstance(node, ast.FunctionDef) and node.name == name for node in source.body):
        raise InputError(f"Define the item function {name!r} at the top-level of {str(path)!r}.")
    return str(path), name


def write_groups(
    work: Path, files: list[dict], ordered: list[list[str]], function: tuple[str, str] | None,
) -> list[dict]:
    by_name = {file["path"]: (position, file) for position, file in enumerate(files)}
    groups = []
    for index, names in enumerate(ordered):
        entries = [by_name[name] for name in names]
        inventory = [file for _, file in entries]
        item = {"index": index, "files": inventory, "checksum": group_checksum(inventory)}
        groups.append({"item": item, "staged": [f"{position:08x}" for position, _ in entries]})
    (work / GROUPS).write_bytes(encode_json({"groups": groups, "function": function}))
    return [group["item"] for group in groups]


@lru_cache(maxsize=1)
def _groups(work: str) -> dict:
    return json.loads((Path(work) / GROUPS).read_bytes())


def _item_label(entry: dict) -> str:
    return f"Item {entry['index']:,} ({entry['files'][0]['path']!r})"


def validate_custom_item(item, entry: dict, filename: str, function: str) -> dict[str, str]:
    label = _item_label(entry)
    if type(item) is not dict:
        raise StorageError(
            f"{label}, field <result>: {function} in {Path(filename).name!r} "
            f"returned type {type(item).__name__!r}. Return a dictionary."
        )
    if not item:
        raise StorageError(f"{label}, field <result>: the dictionary is empty.")
    for name in item:
        if type(name) is str and name in _CUSTOM_RESERVED_FIELDS:
            raise StorageError(f"{label}, field {name!r}: the name is reserved.")
    try:
        return item_layout(item)
    except StorageError as error:
        raise StorageError(f"{label}, {error}") from None


def _user_error(error: BaseException, source: str, entry: dict) -> StorageError:
    line = 0
    tb = error.__traceback__
    while tb is not None:
        if tb.tb_frame.f_code.co_filename == source:
            line = tb.tb_lineno
        tb = tb.tb_next
    if isinstance(error, SyntaxError) and error.filename == source:
        line = error.lineno or 0
    error_type = type(error).__name__
    if not error_type.isidentifier() or len(error_type) > 64:
        error_type = "Exception"
    files = ", ".join(repr(file["path"]) for file in entry["files"])
    location = f" at line {line}" if line else ""
    return StorageError(f"Item {entry['index']:,} files {files}: item function raised {error_type}{location}.")


@lru_cache(maxsize=1)
def _load_item_function(filename: str, name: str) -> Callable:
    alias = "_b2_user_" + hashlib.sha256(filename.encode()).hexdigest()
    spec = importlib.util.spec_from_file_location(alias, filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    spec.loader.exec_module(module)
    function = getattr(module, name, None)
    if (
        not isinstance(function, FunctionType)
        or function.__qualname__ != name or function.__code__.co_filename != filename
    ):
        raise TypeError
    return function


@lru_cache(maxsize=1)
def _worker_layout(work: Path) -> dict:
    return {}


def _check_layout(layout: dict, expected: dict, entry: dict) -> None:
    if layout != expected:
        changed = next(name for name in sorted(layout.keys() | expected.keys()) if layout.get(name) != expected.get(name))
        raise StorageError(
            f"{_item_label(entry)}, field {changed!r}: expected {expected.get(changed, 'absent')}, "
            f"got {layout.get(changed, 'absent')}. Keep the same fields and types for every item."
        )


def _verify_inputs(paths: list[Path], files: list[dict]) -> None:
    for path, file in zip(paths, files, strict=True):
        try:
            with path.open("rb") as body:
                if hash_file(body) == (file["size"], file["sha256"]):
                    continue
        except OSError:
            pass
        raise StorageError(f"Staged file {file['path']!r} failed size or SHA-256 verification.")


def _build_custom(work: Path, source: list[str], paths: list[Path], entry: dict) -> dict:
    with TemporaryDirectory(prefix="item-", dir=work) as directory:
        materialized = []
        for staged, file in zip(paths, entry["files"], strict=True):
            relative = file["path"]
            name = relative.rsplit("/", 1)[-1]
            if name in {"", ".", ".."} or "\x00" in name:
                raise StorageError(f"{_item_label(entry)}: Cannot create a local file for {relative!r}.")
            target = Path(directory) / name
            try:
                with staged.open("rb") as original, target.open("xb") as output:
                    shutil.copyfileobj(original, output)
            except OSError as error:
                raise StorageError(f"{_item_label(entry)}: Cannot create {relative!r} ({error.strerror}).") from None
            materialized.append(target)
        filename, name = source
        sys.path.insert(0, str(Path(filename).parent))
        try:
            with (
                (work / USER_OUTPUT).open("a", encoding="utf-8", errors="replace", buffering=1) as output,
                redirect_stdout(output), redirect_stderr(output),
            ):
                item = _load_item_function(filename, name)(materialized)
        except BaseException as error:
            if isinstance(error, OSError) and error.errno == errno.ENOSPC:
                raise
            raise _user_error(error, filename, entry) from None
        finally:
            sys.path.pop(0)
        layout = validate_custom_item(item, entry, filename, name)
        _verify_inputs(materialized, entry["files"])
        expected = _worker_layout(work)
        if not expected:
            (work / f"{_LAYOUT}{os.getpid()}.json").write_bytes(encode_json([entry["index"], layout]))
            expected.update(layout)
        _check_layout(layout, expected, entry)
        return {**dict(sorted(item.items())), "packed_checksum": packed_checksum(item)}


def build_item(position: int, *, work: str) -> dict:
    work_path = Path(work)
    recipe = _groups(work)
    group = recipe["groups"][position]
    entry = group["item"]
    paths = [work_path / "inputs" / name for name in group["staged"]]
    try:
        _verify_inputs(paths, entry["files"])
        if source := recipe.get("function"):
            item = _build_custom(work_path, source, paths, entry)
        else:
            (path,) = paths
            item = {"path": entry["files"][0]["path"], "data": path.read_bytes()}
        _verify_inputs(paths, entry["files"])
        wrapped = wrap_item({**item, "index": position, "checksum": entry["checksum"]})
        size = sum(file["size"] for file in entry["files"])
        checksum = item.get("packed_checksum", "-")
        with (work_path / BUILT_ITEMS).open("ab", buffering=0) as log:
            log.write(f"{position} {size} {checksum}\n".encode("ascii"))
        return wrapped
    except StorageError as error:
        (work_path / f"item-error-{position:08x}").write_text(str(error), encoding="utf-8")
        raise StorageError("Item packing failed.") from None


def worker_failure(work: Path) -> str | None:
    first = next(iter(sorted(work.glob(_FAILURES))), None)
    return first.read_text(encoding="utf-8") if first is not None else None


def finish_custom_records(work: Path, entries: list[dict]) -> dict:
    lines = (work / BUILT_ITEMS).read_text(encoding="ascii").splitlines()
    digests = {position: digest for position, _, digest in map(str.split, lines)}
    if len(lines) != len(entries) or set(digests) != {str(entry["index"]) for entry in entries}:
        raise StorageError("Incomplete packed checksum inventory.")
    for entry in entries:
        entry["packed_checksum"] = digests[str(entry["index"])]
    layouts = sorted(json.loads(path.read_bytes()) for path in work.glob(f"{_LAYOUT}*.json"))
    expected = layouts[0][1]
    for position, layout in layouts[1:]:
        _check_layout(layout, expected, entries[position])
    return {**expected, "index": "int", "checksum": "text", "packed_checksum": "text"}
