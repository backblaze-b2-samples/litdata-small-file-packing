import errno
import hashlib
import re
import unicodedata
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from shutil import disk_usage
from tempfile import TemporaryDirectory

from .catalog import INDEX, MANIFEST, OWNER, UPLOAD, VERSION, Catalog, Scope
from .integrity import verify_item
from .items import (
    group_paths,
    resolve_item_function,
    write_groups,
)
from .litdata_io import (
    MAX_CHUNK_BYTES,
    MAX_ITEMS,
    InvalidIndex,
    local_items,
    verify_chunks,
)
from .local_files import discover_files, file_signature, hash_file, open_local_file
from .optimizer import run_optimizer
from .storage import (
    B2Storage,
    InputError,
    StorageError,
    encode_json,
    normalize_prefix,
    transfer_many,
    valid_key_path,
)

SINGLE_PUT_LIMIT = 100_000_000

Progress = Callable[[str, int, int, int, int | None], None]


@dataclass(frozen=True)
class SourceFile:
    path: str
    size: int
    sha256: str | None = None
    etag: str | None = None


def _raw_files(catalog: Catalog, scope: Scope) -> list[SourceFile]:
    storage = catalog.storage
    owner = catalog.read_owner(scope)
    receipt = storage.read_json(scope.prefix + UPLOAD, scope=scope.prefix)
    if owner is None or receipt is None:
        raise InputError(
            f"No completed raw upload under prefix {scope.prefix!r}. Use upload, --folder, or --from-prefix."
        )
    files = receipt.get("files")
    if (
        receipt.get("dataset") != scope.dataset or receipt.get("prefix") != scope.prefix
        or not isinstance(files, list) or files != owner.get("inventory")
    ):
        raise StorageError("The raw upload receipt and owner inventory differ.")
    for entry in files:
        if (
            not isinstance(entry, dict) or entry.keys() != {"path", "size", "sha256"}
            or type(entry["path"]) is not str or not valid_key_path(entry["path"]) or entry["path"] in {OWNER, UPLOAD}
            or type(entry["size"]) is not int or entry["size"] < 0
            or not isinstance(entry["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])
        ):
            raise StorageError("The raw upload receipt contains an invalid file entry.")
    if {entry["path"] for entry in files} | {UPLOAD} != set(owner["objects"]):
        raise StorageError("The raw upload receipt contains objects outside the owner inventory.")
    return sorted((SourceFile(**entry) for entry in files), key=lambda entry: entry.path)


def _external_files(catalog: Catalog, prefix: str) -> tuple[list[SourceFile], int, bool]:
    files = []
    skipped = 0
    for entry in catalog.storage.list_objects(prefix):
        key, size, etag = entry["Key"], entry["Size"], entry.get("ETag")
        if not key.startswith(prefix):
            raise StorageError(f"B2 returned an object outside source prefix {prefix!r}.")
        if size == 0 and key.endswith("/"):
            skipped += 1
            continue
        if type(size) is not int or size < 0 or not isinstance(etag, str) or not etag:
            raise StorageError(f"B2 returned an invalid size or missing ETag under prefix {prefix!r}.")
        files.append(SourceFile(key[len(prefix):], size, etag=etag))
    managed = False
    if prefix.endswith("/raw/") and any(file.path == OWNER for file in files):
        dataset = prefix.removesuffix("/raw/").rsplit("/", 1)[-1]
        owner = catalog.read_owner(Scope(prefix, dataset, "raw", "raw"))
        managed = owner is not None and isinstance(owner.get("inventory"), list)
        if managed:
            files = [file for file in files if file.path not in {OWNER, UPLOAD}]
    return sorted(files, key=lambda entry: entry.path), skipped, managed


def _local_files(folder: Path, include_sensitive: bool, note: Callable[[str], None]) -> list[SourceFile]:
    paths, hidden = discover_files(folder, include_sensitive=include_sensitive)
    if hidden:
        note(f"Found {hidden:,} hidden {'file' if hidden == 1 else 'files'}.")
    files = []
    for path in paths:
        with open_local_file(folder, path) as file:
            files.append(SourceFile(path, file_signature(file)[2]))
    return files


def _check_input(files: list[SourceFile], scratch: Path) -> int:
    if not files:
        raise InputError("The source contains no files to pack.")
    if len(files) > MAX_ITEMS:
        raise InputError("The source has too many files for the packed format.")
    names = set()
    for file in files:
        normalized = unicodedata.normalize("NFC", file.path)
        if normalized in names:
            raise InputError(f"Input paths collide after Unicode normalization at {file.path!r}.")
        names.add(normalized)
        if file.size + len(file.path.encode("utf-8")) + 128 > MAX_CHUNK_BYTES:
            raise InputError(f"Source file {file.path!r} is too large for a LitData chunk.")
    raw_bytes = sum(file.size for file in files)
    # Stage the raw bytes and leave room for an uncompressed packed copy with metadata.
    needed = 2 * raw_bytes + sum(len(file.path.encode("utf-8")) + 256 for file in files)
    if disk_usage(scratch).free < needed:
        raise StorageError(f"Insufficient disk space for staging and packing. Need about {needed:,} bytes in TMPDIR.")
    return raw_bytes


def _stage(
    work: Path, storage: B2Storage, files: list[SourceFile], folder: Path | None, prefix: str | None,
    raw_bytes: int, report: Progress,
) -> list[dict]:
    staging = work / "inputs"
    staging.mkdir()
    records = [{"path": file.path, "size": file.size} for file in files]

    def copy_source(task: tuple[int, SourceFile]) -> int:
        index, file = task
        with (staging / f"{index:08x}").open("xb") as target:
            if folder is not None:
                with open_local_file(folder, file.path) as source:
                    before = file_signature(source)
                    received, checksum = hash_file(source, target)
                with open_local_file(folder, file.path) as current:
                    if file_signature(current) != before:
                        raise StorageError(f"Input file changed while staging {file.path!r}.")
            else:
                assert prefix is not None
                key = prefix + file.path
                with storage.open_read(key, scope=prefix, etag=file.etag) as source:
                    if source is None:
                        raise StorageError(f"Source file {file.path!r} is missing under prefix {prefix!r}.")
                    received, checksum = hash_file(source, target)
        if received != file.size or (file.sha256 is not None and checksum != file.sha256):
            raise StorageError(f"Source file {file.path!r} does not match the expected size or SHA-256.")
        records[index]["sha256"] = checksum
        return received

    report("Staging", 0, len(files), 0, raw_bytes)
    transfer_many(enumerate(files), copy_source, lambda n, size: report("Staging", n, len(files), size, raw_bytes))
    return records


def _verify_items(directory: Path, index: dict, manifest: dict, raw_bytes: int, report: Progress) -> None:
    if index["config"]["types"] != manifest["fields"]:
        raise InvalidIndex("LitData index field layout differs from the manifest.")
    verify_chunks(directory, index)
    items = manifest["items"]
    total = 0
    checked = 0
    report("Verifying", 0, len(items), 0, raw_bytes)
    for position, item in enumerate(local_items(directory, index)):
        if position >= len(items):
            raise InvalidIndex("LitData readback has more items than the manifest.")
        entry = items[position]
        verify_item(item, entry, custom=manifest["custom"])
        checked += 1
        total += sum(file["size"] for file in entry["files"])
        report("Verifying", checked, len(items), total, raw_bytes)
    if checked != len(items):
        raise InvalidIndex("LitData readback item count differs from the manifest.")


def _publish(
    catalog: Catalog, scope: Scope, directory: Path, index_body: bytes, index: dict,
    manifest: dict, raw_bytes: int, report: Progress, note: Callable[[str], None],
) -> dict:
    storage = catalog.storage
    prefix = scope.prefix
    chunks = index["chunks"]
    chunk_bytes = sum(chunk["chunk_bytes"] for chunk in chunks)
    manifest_body = encode_json(manifest)
    receipt = {
        "dataset": scope.dataset, "version": scope.name, "prefix": prefix, "source": manifest["source"],
        "item_count": len(manifest["items"]), "chunk_count": len(chunks),
        "raw_bytes": raw_bytes, "packed_bytes": chunk_bytes + len(index_body),
        "manifest_sha256": hashlib.sha256(manifest_body).hexdigest(),
        "index_sha256": hashlib.sha256(index_body).hexdigest(),
        "chunk_size": index["config"]["chunk_bytes"],
        "fields": index["config"]["types"], "litdata_version": version("litdata"),
        "group_by": manifest["group_by"], "custom": manifest["custom"],
    }

    def upload_chunk(chunk: dict) -> int:
        name = chunk["filename"]
        with open_local_file(directory, name) as file:
            storage.upload_file(prefix + name, file, scope=prefix, single_put=chunk["chunk_bytes"] <= SINGLE_PUT_LIMIT)
        return chunk["chunk_bytes"]

    catalog.write_owner(scope, [*(chunk["filename"] for chunk in chunks), MANIFEST, VERSION, INDEX])
    writing_index = False
    try:
        report("Uploading chunks", 0, len(chunks), 0, chunk_bytes)
        transfer_many(
            chunks, upload_chunk,
            lambda n, size: report("Uploading chunks", n, len(chunks), size, chunk_bytes),
            retry_uploads=True,
        )
        storage.put_bytes(prefix + MANIFEST, manifest_body, content_type="application/json", scope=prefix)
        storage.put_json(prefix + VERSION, receipt, scope=prefix)
        writing_index = True
        try:
            storage.put_bytes(prefix + INDEX, index_body, content_type="application/json", scope=prefix)
        except StorageError:
            with suppress(StorageError):
                if storage.read_bytes(prefix + INDEX, scope=prefix) == index_body:
                    return receipt
            raise
    except (Exception, KeyboardInterrupt):
        status = (
            f"Could not confirm whether version {scope.name} is ready."
            if writing_index else f"Unfinished version {scope.name} is hidden from readers."
        )
        note(
            f"{status} The next pack uses a new version. "
            f"To remove it, run {catalog.delete_command(scope)}"
        )
        raise
    return receipt


def pack_dataset(
    catalog: Catalog, dataset: str, *, folder: Path | None, from_prefix: str | None,
    chunk_bytes: int, workers: int, include_sensitive: bool,
    note: Callable[[str], None], report: Progress, group_by: str = "file", item_fn: str | None = None,
) -> dict:
    function = resolve_item_function(item_fn) if item_fn is not None else None
    dataset_prefix = catalog.dataset_prefix(dataset)
    storage = catalog.storage
    if folder is not None:
        kind, prefix = "folder", None
        files = _local_files(folder, include_sensitive, note)
    elif from_prefix is not None:
        kind, prefix = "prefix", normalize_prefix(from_prefix)
        if prefix.startswith(dataset_prefix) or dataset_prefix.startswith(prefix):
            raise InputError(
                f"The B2 source overlaps the target dataset. To use its raw upload, run pack {dataset} without --from-prefix."
            )
        files, skipped, managed = _external_files(catalog, prefix)
        if managed:
            note(f"Skipped sample raw upload records under prefix {prefix!r}.")
        if skipped:
            note(f"Skipped {skipped:,} folder placeholder{'s' if skipped != 1 else ''} under prefix {prefix!r}.")
    else:
        raw = catalog.raw_scope(dataset)
        kind, prefix = "raw", raw.prefix
        files = _raw_files(catalog, raw)
    scope = catalog.version_scope(dataset, catalog.next_version(dataset))
    ordered = group_paths([file.path for file in files], group_by)
    if function is None and any(len(group) > 1 for group in ordered):
        raise InputError("A group with several files requires a custom function, such as --item-fn item.py:build_item.")
    with TemporaryDirectory(prefix="b2-pack-") as scratch:
        work = Path(scratch)
        raw_bytes = _check_input(files, work)
        origin = f" under source prefix {prefix!r}" if prefix is not None else ""
        note(f"Staging {len(files):,} files, {raw_bytes:,} bytes{origin}.")
        try:
            staged = _stage(work, storage, files, folder, prefix, raw_bytes, report)
            items = write_groups(work, staged, ordered, function)
            note(f"Packing {len(items):,} items, {raw_bytes:,} raw bytes for prefix {scope.prefix!r}.")
            index_body, index, fields = run_optimizer(
                work, items=len(items), chunk_bytes=chunk_bytes, workers=workers,
                custom_entries=items if function is not None else None, raw_bytes=raw_bytes, report=report, note=note,
            )
            manifest = {
                "source": {"kind": kind, "prefix": prefix}, "fields": fields, "items": items,
                "custom": function is not None, "group_by": group_by,
            }
            directory = work / "packed"
            _verify_items(directory, index, manifest, raw_bytes, report)
            if kind == "prefix" and prefix is not None and _external_files(catalog, prefix) != (files, skipped, managed):
                raise StorageError(f"B2 source changed under prefix {prefix!r} during packing.")
            note(f"Publishing {len(index['chunks']):,} chunks under prefix {scope.prefix!r}.")
            return _publish(catalog, scope, directory, index_body, index, manifest, raw_bytes, report, note)
        except OSError as error:
            if error.errno in {errno.ENOSPC, errno.EDQUOT}:
                raise StorageError("Staging ran out of disk space. Use a TMPDIR with more available space.") from None
            raise
