import argparse
import json
import signal
import sys
from dataclasses import asdict, dataclass
from functools import partial
from importlib.metadata import version
from pathlib import Path
from shlex import quote
from tempfile import TemporaryFile
from threading import Lock
from time import monotonic

from .catalog import OWNER, UPLOAD, Catalog
from .local_files import discover_files, file_signature, hash_file, inventory, open_local_file
from .storage import B2Storage, InputError, StorageError, key_problem, load_config, transfer_many
from .storage_errors import TransientStorageError

COMMAND = "b2-dataset-chunks"


def emit(message: str, *, stderr: bool = False, end: str = "\n") -> None:
    print(message, file=sys.stderr if stderr else sys.stdout, end=end, flush=True)


class Reporter:
    def __init__(self):
        self.animated = sys.stderr.isatty()
        self.pending = False
        self.label = None
        self.updated = 0.0

    def progress(
        self, label: str, count: int, total: int, size: int, total_bytes: int | None = None,
    ) -> None:
        now = monotonic()
        interval = 0.25 if self.animated else 1.0
        if label == self.label and 0 < count < total and now - self.updated < interval:
            return
        self.label, self.updated = label, now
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


def _upload_object(storage: B2Storage, folder: Path, prefix: str, entry: dict) -> int:
    relative, size, checksum = entry["path"], entry["size"], entry["sha256"]
    # Upload a private snapshot so a local file change cannot alter transferred bytes.
    with TemporaryFile() as snapshot, open_local_file(folder, relative) as file:
        before = file_signature(file)
        if hash_file(file, snapshot) != (size, checksum) or before != file_signature(file):
            raise StorageError(f"Input file changed before upload at {relative!r}.")
        snapshot.seek(0)
        upload_error = None
        try:
            storage.upload_file(prefix + relative, snapshot, scope=prefix, sha256=checksum)
        except TransientStorageError as error:
            upload_error = error
        with open_local_file(folder, relative) as current:
            if file_signature(current) != before:
                raise StorageError(f"Input file changed during upload at {relative!r}.")
        if upload_error is not None:
            raise upload_error
    return size


def _check_stored_files(storage: B2Storage, prefix: str, files: list[dict], reporter: Reporter) -> list[dict]:
    missing = []
    lock = Lock()

    def check(entry: dict) -> int:
        current = storage.head(prefix + entry["path"], scope=prefix)
        if current is None:
            with lock:
                missing.append(entry)
        elif (
            current["ContentLength"] != entry["size"]
            or current.get("Metadata", {}).get("sha256") != entry["sha256"]
        ):
            raise StorageError(f"Stored file does not match the upload inventory at {entry['path']!r}.")
        return entry["size"]

    label = "Checking stored files"
    reporter.progress(label, 0, len(files), 0)
    transfer_many(
        files, check, lambda done, checked: reporter.progress(label, done, len(files), checked),
    )
    return missing


def upload(args: argparse.Namespace, catalog: Catalog, reporter: Reporter) -> Result:
    scope = catalog.raw_scope(args.dataset)
    prefix = scope.prefix
    paths, hidden = discover_files(args.folder, include_sensitive=args.include_sensitive_files)
    if OWNER in paths or UPLOAD in paths:
        raise InputError(f"Root filenames {OWNER!r} and {UPLOAD!r} are reserved for upload records.")
    for path in paths:
        if problem := key_problem(prefix + path):
            raise InputError(
                f"Cannot upload file {path!r}. Its B2 key {problem}. "
                "Use pack --folder to keep this name in the manifest and item."
            )
    for record in (OWNER, UPLOAD):
        catalog.storage.require_write_key(prefix + record)
    if hidden:
        reporter.note(f"Found {hidden:,} hidden {'file' if hidden == 1 else 'files'}.")
    reporter.progress("Hashing", 0, len(paths), 0)
    files = inventory(
        args.folder, paths, progress=lambda count, size: reporter.progress("Hashing", count, len(paths), size),
    )
    size = sum(entry["size"] for entry in files)
    count = len(files)
    noun = "file" if count == 1 else "files"

    storage = catalog.storage
    versions = list(storage.list_versions(prefix))
    if any(entry.key == prefix + UPLOAD for entry in versions):
        raise InputError(
            f"An upload was already completed under prefix {prefix!r}. "
            f"Run 'b2-dataset-chunks pack {args.dataset}' with the same sample root, "
            "or use another dataset name for a new upload."
        )
    pending = files
    stored_count = stored_bytes = 0
    if versions:
        owner = catalog.read_owner(scope)
        if owner is None or owner.get("inventory") != files or set(owner["objects"]) != {*paths, UPLOAD}:
            raise InputError(f"Cannot resume prefix {prefix!r} because the owner or local inventory differs.")
        existing = {entry.key for entry in versions if entry.latest and not entry.delete_marker}
        stored, pending = [], []
        for entry in files:
            (stored if prefix + entry["path"] in existing else pending).append(entry)
        stored_noun = "file" if len(stored) == 1 else "files"
        pending_bytes = sum(entry["size"] for entry in pending)
        reporter.note(
            f"Resuming upload under prefix {prefix!r}. "
            f"{len(stored):,} {stored_noun} stored, {len(pending):,} to upload ({pending_bytes:,} bytes)."
        )
        if stored:
            missing = _check_stored_files(storage, prefix, stored, reporter)
            pending.extend(missing)
            stored_count = count - len(pending)
            stored_bytes = size - pending_bytes - sum(entry["size"] for entry in missing)
    else:
        reporter.note(f"Uploading {count:,} {noun}, {size:,} bytes under prefix {prefix!r}.")
        catalog.write_owner(scope, [*paths, UPLOAD], inventory=files)

    if pending:
        reporter.progress("Uploading", stored_count, count, stored_bytes, size)
        transfer_many(
            pending, partial(_upload_object, storage, args.folder, prefix),
            lambda done, sent: reporter.progress("Uploading", stored_count + done, count, stored_bytes + sent, size),
        )
    storage.put_json(prefix + UPLOAD, {"dataset": args.dataset, "prefix": prefix, "files": files}, scope=prefix)
    return Result(
        {"prefix": prefix, "dataset": args.dataset, "count": count, "bytes": size, "hidden": hidden},
        f"Uploaded {count:,} {noun}, {size:,} bytes under prefix {prefix!r}.",
    )


def pack(args: argparse.Namespace, catalog: Catalog, reporter: Reporter) -> Result:
    from .packing import pack_dataset

    reporter.note(f"Checking stored objects for dataset {args.dataset!r}.")
    receipt = pack_dataset(
        catalog, args.dataset, folder=args.folder, from_prefix=args.from_prefix,
        chunk_bytes=args.chunk_size, workers=args.workers, include_sensitive=args.include_sensitive_files,
        group_by=args.group_by, item_fn=args.item_fn,
        note=reporter.note, report=reporter.progress,
    )
    prefix, version = receipt["prefix"], receipt["version"]
    items, chunks = receipt["item_count"], receipt["chunk_count"]
    raw_bytes, packed_bytes = receipt["raw_bytes"], receipt["packed_bytes"]
    return Result(
        {
            "version": version, "prefix": prefix, "items": items, "chunks": chunks,
            "raw_bytes": raw_bytes, "packed_bytes": packed_bytes,
        },
        f"Packed {version} under prefix {prefix!r}. {items:,} items, {chunks:,} chunks, "
        f"{raw_bytes:,} raw bytes, {packed_bytes:,} packed bytes.",
    )


def _chunk_size(value: str) -> int:
    from .litdata_io import parse_chunk_size

    try:
        return parse_chunk_size(value)
    except InputError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def _workers(value: str) -> int:
    if not value.isdecimal() or int(value) <= 0:
        raise argparse.ArgumentTypeError("--workers requires a positive integer.")
    return int(value)


def _cache_size(value: str) -> int:
    from .comparison import _parse_cache_limit

    try:
        return _parse_cache_limit(value)
    except InputError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def _comparison_option(name: str, value: str) -> int | float:
    from .comparison import _validate_option

    try:
        parsed = float(value) if name == "cooldown" else int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("Enter a valid number.") from None
    try:
        return _validate_option(name, parsed)
    except InputError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def inspect(args: argparse.Namespace, catalog: Catalog, reporter: Reporter) -> Result:
    from .inspection import inspect_item

    reporter.note(f"Checking stored objects for dataset {args.dataset!r}.")
    data = inspect_item(
        catalog, args.dataset, args.version, args.index, args.export_dir, note=reporter.note,
    )
    lines = [
        f"Version {data['version']} under prefix {data['prefix']!r}. Item {data['index']:,} of {data['items']:,} items."
    ]
    for name, field in data["fields"].items():
        preview = f" {field['preview']!r}" if "preview" in field else ""
        description = f". {field['description']}" if "description" in field else ""
        lines.append(f"{name!r} ({field['type']}, {field['size']:,} bytes){preview}{description}")
    if data["exported"]:
        lines.append(f"Exported {len(data['exported']):,} files to {str(args.export_dir)!r}.")
    return Result(data, "\n".join(lines))


def benchmark_command(args: argparse.Namespace, catalog: Catalog, reporter: Reporter) -> Result:
    from .benchmark import benchmark

    reporter.note(f"Checking stored objects for dataset {args.dataset!r}.")
    data = benchmark(
        catalog, args.dataset, args.version, packed_workers=args.packed_workers, raw_workers=args.raw_workers,
        raw_threads=args.raw_threads, repeats=args.repeats, cooldown=args.cooldown, report_dir=args.report_dir,
        note=reporter.note, report=reporter.progress, cache_limit=args.cache_limit,
    )
    lines = [f"Benchmarked {data['version']} under prefix {data['packed_prefix']!r} with {args.repeats:,} read(s) per source."]
    for name in ("packed", "raw"):
        side, requests = data[name], data[name]["requests"]
        lines.append(
            f"{name.title()} read {side['bytes']:,} bytes in a median of {side['seconds']:.3f} s "
            f"with a median of {requests['count']:,} {requests['label']} requests."
        )
    lines.append(data["verification"]["summary"])
    lines.append(f"Saved run under prefix {data['prefix']!r} and reports to {data['report_dir']!r}.")
    return Result(data, "\n".join(lines))


def _listing_totals(rows: list[dict]) -> dict:
    return {"count": len(rows), "objects": sum(row["count"] for row in rows), "bytes": sum(row["bytes"] for row in rows)}


def list_command(args: argparse.Namespace, catalog: Catalog, reporter: Reporter) -> Result:
    prefix = catalog.root if args.dataset is None else catalog.dataset_prefix(args.dataset)
    reporter.note(f"Listing owned records under prefix {prefix!r}.")
    items, unfinished = catalog.list_records(args.dataset)
    ready, pending = _listing_totals(items), _listing_totals(unfinished)
    rows = [f"Records under prefix {prefix!r}."]
    for status, totals, records in (("ready", ready, items), ("unfinished", pending, unfinished)):
        noun = "record" if totals["count"] == 1 else "records"
        rows.append(f"{totals['count']:,} {status} {noun}, {totals['objects']:,} objects, {totals['bytes']:,} bytes.")
        for item in records:
            rows.append(f"{item['kind']} {item['prefix']!r} ({item['status']}, {item['count']:,} objects, {item['bytes']:,} bytes)")
            if item["status"] == "damaged":
                target = "the dataset and its packed versions" if item["kind"] == "raw" else f"this damaged {item['kind']}"
                rows.append(f"  Remove {target} with {item['delete_command']}")
            elif status == "unfinished":
                target = "the dataset" if item["kind"] == "raw" else f"this {item['kind']}"
                rows.append(f"  If no command is still writing it, remove {target} with {item['delete_command']}")
    return Result({
        "prefix": prefix, "count": ready["count"], "bytes": ready["bytes"], "items": items,
        "ready": ready, "unfinished": unfinished, "unfinished_totals": pending,
    }, "\n".join(rows))


def delete(args: argparse.Namespace, catalog: Catalog, reporter: Reporter) -> Result | None:
    reporter.note("Checking object versions.")
    removal = catalog.plan_delete(args.dataset, version=args.version, run=args.run)
    prefix, count, size = removal.prefix, removal.count, removal.bytes
    summary = f"{count:,} object versions and delete markers, {size:,} bytes under prefix {prefix!r}."
    empty = f"Nothing to delete under prefix {prefix!r}."
    if not count and not removal.kept:
        target = "version" if args.version else "run" if args.run else "dataset"
        empty = f"No such {target} was found under prefix {prefix!r}. Run {COMMAND} list --prefix {quote(catalog.root)}."
    if count or args.json:
        reporter.note(f"Permanently delete {summary}" if count else empty)
    for item in removal.kept:
        reporter.note(f"Keep {item.target!r} ({item.reason}, {item.count:,} entries, {item.bytes:,} bytes).")
    for dependency in removal.dependencies:
        reporter.note(f"Packed version {dependency!r} depends on the raw source.")
    if count and not args.yes:
        if not sys.stdin.isatty():
            raise StorageError("Deletion requires a terminal for confirmation or --yes.")
        emit("Proceed with permanent deletion? [y/N] ", stderr=True, end="")
        if sys.stdin.readline().strip().casefold() not in {"y", "yes"}:
            reporter.note("Deletion cancelled. Nothing was deleted.")
            return None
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
        f"Deleted {summary}" if count else empty,
    )


def add_command(commands, name, help_text, handler) -> argparse.ArgumentParser:
    command = commands.add_parser(name, help=help_text, description=help_text, allow_abbrev=False)
    command.add_argument("--prefix", help="B2 root prefix. Overrides B2_SAMPLE_ROOT.")
    command.add_argument("--json", action="store_true", help="Write the successful result as JSON.")
    command.set_defaults(handler=handler)
    return command


def build_parser() -> argparse.ArgumentParser:
    from .comparison import _DEFAULTS

    parser = argparse.ArgumentParser(prog=COMMAND, allow_abbrev=False)
    parser.add_argument("--version", action="version", version=f"{COMMAND} {version(COMMAND)}", help="Show the installed version.")
    commands = parser.add_subparsers(dest="command", required=True)

    upload_parser = add_command(commands, "upload", "Upload original files from a folder.", upload)
    upload_parser.add_argument("dataset", help="Dataset name for the raw upload.")
    upload_parser.add_argument("folder", type=Path, help="Local folder of files to upload.")
    upload_parser.add_argument("--include-sensitive-files", action="store_true", help="Allow .git and local environment files.")

    pack_parser = add_command(commands, "pack", "Pack verified source files into LitData chunks.", pack)
    pack_parser.description += " Without a source flag, pack uses the dataset's completed raw upload."
    pack_parser.add_argument("dataset", help="Dataset name for the new packed version.")
    source = pack_parser.add_mutually_exclusive_group()
    source.add_argument("--folder", type=Path, help="Read a local folder directly.")
    source.add_argument("--from-prefix", help="Read objects under an existing B2 prefix.")
    pack_parser.add_argument("--chunk-size", type=_chunk_size, default="16MB", help="Target chunk size (default: 16MB).")
    pack_parser.add_argument("--workers", type=_workers, default=4, help="Each worker writes its own chunks (default: 4).")
    pack_parser.add_argument("--group-by", choices=["file", "stem", "folder"], default="file", help="Group input files by file, stem, or folder.")
    pack_parser.add_argument("--item-fn", metavar="FILE:FUNCTION", help="Run a trusted local Python item function.")
    pack_parser.add_argument("--include-sensitive-files", action="store_true", help="Allow .git and local environment files with --folder.")

    inspect_parser = add_command(commands, "inspect", "Read one packed item and optionally export its files.", inspect)
    inspect_parser.add_argument("dataset", help="Packed dataset name.")
    inspect_parser.add_argument("version", nargs="?", help="Packed version (default: newest ready version).")
    inspect_parser.add_argument("--index", type=int, default=0, help="Zero-based item index (default: 0).")
    inspect_parser.add_argument("--export-dir", type=Path, help="Write the item's byte fields to this local directory.")

    benchmark_parser = add_command(commands, "benchmark", "Compare verified cold packed and per-object reads.", benchmark_command)
    benchmark_parser.description += (
        " Benchmarking requires a raw source in B2. Either upload then pack, or use pack --from-prefix."
        " Versions packed with --folder are unsupported."
    )
    benchmark_parser.add_argument("dataset", help="Packed dataset name.")
    benchmark_parser.add_argument("version", nargs="?", help="Packed version (default: newest ready version).")
    for name, help_text in {
        "packed_workers": "Packed reader processes (0 reads in the main process).",
        "raw_workers": "Raw reader processes (0 reads in the main process).",
        "raw_threads": "Concurrent raw downloads per reader.",
        "repeats": "Reads per source, alternating which source goes first.",
        "cooldown": "Wait from 0 to 3600 seconds before the first read and after raw reads.",
    }.items():
        benchmark_parser.add_argument(
            "--" + name.replace("_", "-"), type=partial(_comparison_option, name), default=_DEFAULTS[name],
            help=f"{help_text} Default: %(default)s.",
        )
    benchmark_parser.add_argument("--report-dir", type=Path, default=Path("reports"), help="Local report directory (default: reports).")
    benchmark_parser.add_argument(
        "--cache-limit", type=_cache_size,
        help="Packed cache size, such as 512MB. Default: 512MB or three largest chunks per packed worker, whichever is larger.",
    )

    list_parser = add_command(commands, "list", "List ready and unfinished uploads, versions, and runs.", list_command)
    list_parser.add_argument("dataset", nargs="?", help="Limit the listing to one dataset.")

    delete_parser = add_command(commands, "delete", "Preview and permanently delete owned object versions.", delete)
    delete_parser.add_argument("dataset", help="Dataset whose owned objects can be removed.")
    target = delete_parser.add_mutually_exclusive_group()
    target.add_argument("--version", help="Limit deletion to one packed version.")
    target.add_argument("--run", help="Limit deletion to one run ID.")
    delete_parser.add_argument("--yes", action="store_true", help="Accept the deletion preview without prompting.")
    return parser


def main(argv: list[str] | None = None) -> int:
    reporter = Reporter()
    args = None

    def interrupt(signum, frame):
        raise KeyboardInterrupt(signum)

    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    if handlers[signal.SIGHUP] == signal.SIG_IGN:
        del handlers[signal.SIGHUP]
    try:
        for sig in handlers:
            signal.signal(sig, interrupt)
        args = build_parser().parse_args(argv)
        catalog = Catalog(B2Storage(load_config(args.prefix)))
        result = args.handler(args, catalog, reporter)
        reporter.finish()
        if result is None:
            return 1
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
        folder = getattr(args, "folder", None) or getattr(args, "export_dir", None) or getattr(args, "report_dir", None)
        if folder is not None and isinstance(error.filename, (str, Path)):
            path = Path(error.filename)
            if path.absolute().is_relative_to(folder.absolute()):
                reason = f"{str(path)!r} ({reason})"
        reporter.note(f"Error: {reason}")
        return 1
    except KeyboardInterrupt as error:
        reporter.note("Interrupted.")
        if error.args in ((signal.SIGTERM,), (signal.SIGHUP,)):
            return 128 + error.args[0]
        return 130
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    raise SystemExit(main())
