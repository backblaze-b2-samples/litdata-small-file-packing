import argparse
import json
import sys
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryFile
from threading import Event

from .catalog import OWNER, UPLOAD, Catalog
from .local_files import discover_files, file_signature, hash_file, inventory, open_local_file
from .storage import UPLOAD_WORKERS, B2Storage, InputError, StorageError, load_config

COMMAND = "b2-dataset-chunks"


def emit(message: str, *, stderr: bool = False, end: str = "\n") -> None:
    print(message, file=sys.stderr if stderr else sys.stdout, end=end, flush=True)


class Reporter:
    def __init__(self):
        self.animated = sys.stderr.isatty()
        self.pending = False

    def progress(
        self, label: str, count: int, total: int, size: int, total_bytes: int | None = None,
    ) -> None:
        transferred = f"{size:,}" if total_bytes is None else f"{size:,} of {total_bytes:,}"
        message = f"{label} {count:,} of {total:,}, {transferred} bytes"
        emit(message, stderr=True, end="\r" if self.animated and count < total else "\n")
        self.pending = self.animated and count < total

    def note(self, message: str) -> None:
        self.finish()
        emit(message, stderr=True)

    def finish(self) -> None:
        if self.pending:
            emit("", stderr=True)
            self.pending = False


@dataclass
class Result:
    data: dict
    text: str


def _upload_object(storage: B2Storage, folder: Path, prefix: str, entry: dict) -> None:
    relative, size, checksum = entry["path"], entry["size"], entry["sha256"]
    # Upload a private snapshot so a local file change cannot alter transferred bytes.
    with TemporaryFile() as snapshot, open_local_file(folder, relative) as file:
        before = file_signature(file)
        if hash_file(file, snapshot) != (size, checksum) or before != file_signature(file):
            raise StorageError(f"Input file changed before upload at {relative!r}.")
        snapshot.seek(0)
        storage.upload_file(prefix + relative, snapshot, scope=prefix, sha256=checksum)
        with open_local_file(folder, relative) as current:
            if file_signature(current) != before:
                raise StorageError(f"Input file changed during upload at {relative!r}.")


def _upload_inventory(
    storage: B2Storage, folder: Path, prefix: str, files: list[dict], existing: set[str],
    progress: Callable[[int, int], None],
) -> None:
    stopped = Event()

    def upload_one(entry: dict) -> int | None:
        if stopped.is_set():
            return None
        try:
            key = prefix + entry["path"]
            current = storage.head(key, scope=prefix) if key in existing else None
            if current is None:
                _upload_object(storage, folder, prefix, entry)
            elif (
                current["ContentLength"] != entry["size"]
                or current.get("Metadata", {}).get("sha256") != entry["sha256"]
            ):
                raise StorageError(f"Stored file does not match the upload inventory at {entry['path']!r}.")
            return entry["size"]
        except BaseException:
            stopped.set()
            raise

    remaining = iter(files)
    pending = set()
    count = bytes_done = 0
    executor = ThreadPoolExecutor(max_workers=UPLOAD_WORKERS)
    try:
        while True:
            while len(pending) < UPLOAD_WORKERS and not stopped.is_set():
                entry = next(remaining, None)
                if entry is None:
                    break
                pending.add(executor.submit(upload_one, entry))
            if not pending:
                break
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                size = future.result()
                if size is not None:
                    count += 1
                    bytes_done += size
                    progress(count, bytes_done)
    finally:
        stopped.set()
        executor.shutdown(cancel_futures=True)


def upload(args: argparse.Namespace, catalog: Catalog, reporter: Reporter) -> Result:
    scope = catalog.raw_scope(args.dataset)
    prefix = scope.prefix
    paths, hidden = discover_files(args.folder, include_sensitive=args.include_sensitive_files)
    if OWNER in paths or UPLOAD in paths:
        raise InputError(f"Root filenames {OWNER!r} and {UPLOAD!r} are reserved for upload records.")
    reporter.note(f"Found {hidden:,} hidden {'file' if hidden == 1 else 'files'}.")
    reporter.progress("Hashing", 0, len(paths), 0)
    files = inventory(
        args.folder, paths, progress=lambda count, size: reporter.progress("Hashing", count, len(paths), size),
    )
    size = sum(entry["size"] for entry in files)
    count = len(files)
    noun = "file" if count == 1 else "files"
    reporter.note(f"Uploading {count:,} {noun}, {size:,} bytes under prefix {prefix!r}.")

    storage = catalog.storage
    versions = list(storage.list_versions(prefix))
    if any(entry.key == prefix + UPLOAD for entry in versions):
        raise InputError(f"An upload was already completed under prefix {prefix!r}.")
    if versions:
        owner = catalog.read_owner(scope)
        if owner is None or owner.get("inventory") != files or set(owner["objects"]) != {*paths, UPLOAD}:
            raise InputError(f"Cannot resume prefix {prefix!r} because the owner or local inventory differs.")
        reporter.note(f"Resuming upload under prefix {prefix!r}.")
    else:
        catalog.write_owner(scope, [*paths, UPLOAD], inventory=files)

    existing = {entry.key for entry in versions if entry.latest and not entry.delete_marker}
    reporter.progress("Uploading", 0, count, 0, size)
    _upload_inventory(
        storage, args.folder, prefix, files, existing,
        lambda done, transferred: reporter.progress("Uploading", done, count, transferred, size),
    )
    storage.put_json(prefix + UPLOAD, {"dataset": args.dataset, "prefix": prefix, "files": files}, scope=prefix)
    return Result(
        {"prefix": prefix, "dataset": args.dataset, "count": count, "bytes": size, "hidden": hidden},
        f"Uploaded {count:,} {noun}, {size:,} bytes under prefix {prefix!r}.",
    )


def list_command(args: argparse.Namespace, catalog: Catalog, reporter: Reporter) -> Result:
    prefix = catalog.root if args.dataset is None else catalog.dataset_prefix(args.dataset)
    reporter.note(f"Listing completed records under prefix {prefix!r}.")
    items = catalog.list_completed(args.dataset)
    size = sum(item["bytes"] for item in items)
    count = len(items)
    reporter.progress("Listed records", count, count, size, size)
    rows = [f"Found {count:,} completed records, {size:,} bytes under prefix {prefix!r}."]
    rows.extend(
        f"{item['kind']} {item['prefix']!r} ({item['count']:,} objects, {item['bytes']:,} bytes)"
        for item in items
    )
    return Result({"prefix": prefix, "count": count, "bytes": size, "items": items}, "\n".join(rows))


def delete(args: argparse.Namespace, catalog: Catalog, reporter: Reporter) -> Result:
    if args.version is not None:
        prefix = catalog.version_scope(args.dataset, args.version).prefix
    elif args.run is not None:
        prefix = catalog.run_scope(args.dataset, args.run).prefix
    else:
        prefix = catalog.dataset_prefix(args.dataset)
    reporter.note(f"Checking object versions under prefix {prefix!r}.")
    removal = catalog.plan_delete(args.dataset, version=args.version, run=args.run)
    count, size = removal.count, removal.bytes
    reporter.note(f"Permanently delete {count:,} object versions and delete markers, {size:,} bytes under prefix {prefix!r}.")
    for item in removal.kept:
        reporter.note(f"Keep {item.target!r} ({item.reason}, {item.count:,} entries, {item.bytes:,} bytes).")
    for dependency in removal.dependencies:
        reporter.note(f"Packed version {dependency!r} depends on the raw source.")
    if count and not args.yes:
        if not sys.stdin.isatty():
            raise StorageError("Deletion requires a terminal for confirmation or --yes.")
        emit("Proceed with permanent deletion? [y/N] ", stderr=True, end="")
        if sys.stdin.readline().strip().casefold() not in {"y", "yes"}:
            raise StorageError("Deletion declined.")
    if count:
        reporter.progress("Deleting", 0, count, 0, size)
        catalog.execute_delete(
            removal, progress=lambda done, transferred: reporter.progress("Deleting", done, count, transferred, size),
        )
    return Result(
        {
            "prefix": prefix, "count": count, "bytes": size,
            "kept": [asdict(item) for item in removal.kept], "dependencies": removal.dependencies,
        },
        f"Deleted {count:,} object versions and delete markers, {size:,} bytes under prefix {prefix!r}.",
    )


def add_command(commands, name, help_text, handler) -> argparse.ArgumentParser:
    command = commands.add_parser(name, help=help_text, description=help_text, allow_abbrev=False)
    command.add_argument("--prefix", help="B2 root prefix. Overrides B2_SAMPLE_ROOT.")
    command.add_argument("--json", action="store_true", help="Write the successful result as JSON.")
    command.set_defaults(handler=handler)
    return command


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=COMMAND, allow_abbrev=False)
    parser.add_argument("--version", action="version", version=f"{COMMAND} {version(COMMAND)}")
    commands = parser.add_subparsers(dest="command", required=True)

    upload_parser = add_command(commands, "upload", "Upload original files from a folder.", upload)
    upload_parser.add_argument("dataset")
    upload_parser.add_argument("folder", type=Path)
    upload_parser.add_argument("--include-sensitive-files", action="store_true", help="Allow .git and local environment files.")

    list_parser = add_command(commands, "list", "List raw uploads, ready versions, and completed runs.", list_command)
    list_parser.add_argument("dataset", nargs="?")

    delete_parser = add_command(commands, "delete", "Preview and permanently delete owned object versions.", delete)
    delete_parser.add_argument("dataset")
    target = delete_parser.add_mutually_exclusive_group()
    target.add_argument("--version")
    target.add_argument("--run")
    delete_parser.add_argument("--yes", action="store_true", help="Accept the deletion preview without prompting.")
    return parser


def main(argv: list[str] | None = None) -> int:
    reporter = Reporter()
    args = None
    try:
        args = build_parser().parse_args(argv)
        catalog = Catalog(B2Storage(load_config(args.prefix)))
        result = args.handler(args, catalog, reporter)
        reporter.finish()
        emit(json.dumps(result.data) if args.json else result.text)
        return 0
    except SystemExit as error:
        return int(error.code)
    except InputError as error:
        reporter.note(f"Error: {error}")
        return 2
    except StorageError as error:
        reporter.note(f"Error: {error}")
        return 1
    except OSError as error:
        reason = " ".join((error.strerror or "A local file or stream operation failed.").splitlines())
        folder = getattr(args, "folder", None)
        if folder is not None and isinstance(error.filename, (str, Path)):
            path = Path(error.filename)
            if path.absolute().is_relative_to(folder.absolute()):
                reason = f"{str(path)!r} ({reason})"
        reporter.note(f"Error: {reason}")
        return 1
    except KeyboardInterrupt:
        reporter.note("Interrupted.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
