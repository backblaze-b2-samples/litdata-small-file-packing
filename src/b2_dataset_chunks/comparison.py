import math
import os
import re
import struct
from collections.abc import Callable
from contextlib import ExitStack, contextmanager, nullcontext, suppress
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from random import Random
from statistics import median
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter, sleep

from .catalog import INDEX, Catalog, Scope
from .integrity import group_checksum, read_manifest
from .raw_reader import RawReader, WorkerFailure
from .request_log import summarize_attempts
from .storage import (
    B2Config,
    B2Storage,
    InputError,
    StorageError,
    decode_json,
    encode_json,
    normalize_prefix,
    valid_key_path,
)

Progress = Callable[[str, int, int, int, int | None], None]
_DEFAULTS = {"packed_workers": 8, "raw_workers": 12, "raw_threads": 32, "repeats": 3, "cooldown": 65}
_BOUNDS = {"packed_workers": (0, 256), "raw_workers": (0, 256), "raw_threads": (1, 256), "repeats": (1, 100)}
_PART_BYTES = 8 * 1024 * 1024
_COOLDOWN_REASON = "B2 applies a request rate limit per account. A wait lets prior raw requests clear."
_PACKED_ESTIMATE = "One index GET, one HEAD per chunk, and one GET per 8 MiB part. Retries excluded."
_RAW_ESTIMATE = "One logical GET per raw object. Retries excluded."


def _validate_option(name: str, value):
    option = "--" + name.replace("_", "-")
    if name == "cooldown":
        if type(value) not in (int, float) or not 0 <= value <= 3600:
            raise InputError("Use a number from 0 to 3600 seconds for --cooldown.")
    else:
        minimum, maximum = _BOUNDS[name]
        if type(value) is not int or not minimum <= value <= maximum:
            raise InputError(f"Use an integer from {minimum} to {maximum} for {option}.")
    return value


def _validate_options(options: dict, batch_size: int | None = None) -> None:
    for name, value in options.items():
        _validate_option(name, value)
    if batch_size is not None and (type(batch_size) is not int or not 1 <= batch_size <= 65_536):
        raise InputError("Use a batch size from 1 to 65,536.")


def _parse_cache_limit(value: str | int) -> int:
    from .litdata_io import _size_in_bytes

    try:
        size = _size_in_bytes(value)
        if type(size) is int and size > 0:
            return size
    except (ValueError, OverflowError):
        pass
    raise InputError("Use a positive cache size in bytes or with a unit, such as 512MB.")


def _cache_limit(requested: int | None, workers: int, largest_chunk: int) -> int:
    minimum = max(1, workers) * 3 * largest_chunk
    if requested is not None and requested < minimum:
        raise InputError(f"The packed cache limit must be at least {minimum:,} bytes for this dataset and worker count.")
    limit = max(512_000_000, minimum) if requested is None else requested
    override = os.getenv("MAX_CACHE_SIZE", "").strip()
    if override:
        try:
            matches = _parse_cache_limit(override) == limit
        except InputError:
            matches = False
        if not matches:
            raise InputError("Unset MAX_CACHE_SIZE so LitData can use the comparison cache limit.")
    return limit


@dataclass
class _Sources:
    config: B2Config
    scope: Scope
    receipt: dict
    raw_prefix: str
    rows: list[dict]
    files: list[dict]


def _resolve_sources(catalog: Catalog, dataset: str, version: str | None) -> _Sources:
    scope, receipt = catalog.resolve_version_record(dataset, version)
    source = receipt.get("source") or {}
    if not isinstance(source, dict):
        raise StorageError("The version has an invalid raw source. Repack the dataset.")
    if source.get("kind") == "folder":
        raise InputError("This version was packed from a folder and has no raw objects in B2. Upload and pack to compare reads.")
    raw_prefix = source.get("prefix")
    if source.get("kind") not in {"raw", "prefix"} or not isinstance(raw_prefix, str):
        raise InputError("The version has no recorded B2 raw source. Repack from a B2 source.")
    raw_prefix = normalize_prefix(raw_prefix)
    rows = read_manifest(catalog.storage, scope.prefix, receipt)["items"]
    files = _inventory(rows, raw_prefix)
    if not files:
        raise StorageError("The packed manifest has no raw files. Repack from a nonempty source.")
    return _Sources(catalog.storage.config, scope, receipt, raw_prefix, rows, files)


def _inventory(rows: list[dict], prefix: str) -> list[dict]:
    inventory: dict[str, dict] = {}
    for position, entry in enumerate(rows):
        if (
            not isinstance(entry, dict) or type(entry.get("index")) is not int or entry["index"] != position
            or not isinstance(entry.get("files"), list) or not entry["files"]
        ):
            raise StorageError("The packed manifest has an invalid item position or inventory. Repack the dataset.")
        names = set()
        for file in entry["files"]:
            if (
                not isinstance(file, dict) or file.keys() != {"path", "size", "sha256"}
                or not isinstance(file["path"], str) or file["path"] in inventory
                or not valid_key_path(prefix + file["path"]) or not file["path"]
                or type(file["size"]) is not int or file["size"] < 0
                or not isinstance(file["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", file["sha256"])
            ):
                raise StorageError("The packed manifest has an invalid or repeated raw file. Repack the dataset.")
            name = file["path"].rsplit("/", 1)[-1]
            if name in names:
                raise StorageError("A manifest item has repeated file names. Repack the dataset.")
            names.add(name)
            inventory[file["path"]] = file
        if group_checksum(entry["files"]) != entry.get("checksum"):
            raise StorageError("A raw group in the packed manifest has an invalid checksum. Repack the dataset.")
    return list(inventory.values())


@dataclass
class _Collate:
    collate: Callable

    def __call__(self, items: list[tuple]):
        indices, samples = zip(*items, strict=True)
        for sample in samples:
            if isinstance(sample, WorkerFailure):
                return sample
        try:
            return indices, self.collate(list(samples))
        except Exception:
            return WorkerFailure("Batch collation failed. Check the collate function and try again.")


@dataclass
class _PackedCollate:
    batch: _Collate
    transform: Callable
    rows_file: Path
    prefix: str
    custom: bool
    rows: list[dict] | None = field(default=None, init=False)

    def __call__(self, items: list[dict]):
        if self.rows is None:
            self.rows = decode_json(self.rows_file.read_bytes())["items"]
        samples = []
        for item in items:
            index = item.get("index") if isinstance(item, dict) else None
            if type(index) is not int or not 0 <= index < len(self.rows):
                return WorkerFailure(f"Invalid packed item index under prefix {self.prefix!r}. Repack the dataset.")
            row = self.rows[index]
            if item.get("checksum") != row["checksum"] or (
                not self.custom and (item.get("path") != row["files"][0]["path"] or type(item.get("data")) is not bytes)
            ):
                return WorkerFailure(
                    f"Packed item {index:,} differs from the source manifest under prefix {self.prefix!r}. Repack the dataset."
                )
            if self.custom and item.get("packed_checksum") != row.get("packed_checksum"):
                return WorkerFailure(
                    f"Item {index:,} failed packed checksum verification under prefix {self.prefix!r}. Repack the dataset."
                )
            try:
                samples.append((index, self.transform(item)))
            except Exception:
                return WorkerFailure(
                    f"Packed sample conversion failed under prefix {self.prefix!r}. Check from_packed and try again."
                )
        return self.batch(samples)


class _CachePeak:
    def __init__(self, directory: Path):
        self.directory = directory
        self.peak = 0
        self.done = Event()
        self.thread = Thread(target=self._poll, daemon=True)

    def _sample(self) -> None:
        size = 0
        for directory, _, names in os.walk(self.directory):
            for name in names:
                try:
                    size += os.stat(os.path.join(directory, name)).st_size
                except FileNotFoundError:
                    continue
        self.peak = max(self.peak, size)

    def _poll(self) -> None:
        while not self.done.wait(0.05):
            self._sample()

    def finish(self) -> None:
        self.done.set()
        self.thread.join()
        self._sample()

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.done.set()
        self.thread.join()


def _keep_exit_visible(_worker: int) -> None:
    # On macOS, sharing tensors starts a helper process in each worker. If it inherits the pipe that signals
    # the worker's exit, PyTorch waits five seconds per worker after the read has finished.
    try:
        descriptors = [int(name) for name in os.listdir("/dev/fd")]
    except OSError:
        return
    for descriptor in descriptors:
        with suppress(OSError):
            os.set_inheritable(descriptor, False)


@contextmanager
def _loader(sources, source, work, rows_file, order, options, transform, collate, materialized, open_version, cache_limit):
    from litdata import StreamingDataLoader
    from torch.utils.data import DataLoader

    count = len(sources.rows)
    workers, batch_size = options[f"{source}_workers"], options[f"{source}_batch_size"]
    config = replace(sources.config, request_log=work / "requests.log")
    loader_options = {
        "batch_size": batch_size, "num_workers": workers, "drop_last": False,
        "multiprocessing_context": "spawn" if workers else None,
        "worker_init_fn": _keep_exit_visible if workers else None,
    }
    with ExitStack() as stack:
        if source == "packed":
            storage = B2Storage(config)
            if hasattr(storage.client, "close"):
                stack.callback(storage.client.close)
            reader = open_version(
                storage, sources.scope, sources.receipt, cache_dir=work / "cache",
                shuffle=options["shuffle"], seed=options["seed"], drop_last=False,
                _cache_budget=partial(_cache_limit, cache_limit, workers),
            )
            stack.callback(reader.reset)
            materialized["chunks"] = reader.packed_chunks
            materialized["bytes"] = reader.packed_index_bytes + sum(reader.packed_chunks.values())
            options["cache_limit_bytes"] = reader.max_cache_size
            reader.packed_chunks = {}
            packed_collate = _PackedCollate(
                _Collate(collate), transform, rows_file, sources.scope.prefix, sources.receipt.get("custom", False),
            )
            yield StreamingDataLoader(reader, collate_fn=packed_collate, **loader_options)
        else:
            dataset = stack.enter_context(
                RawReader(config, sources.raw_prefix, rows_file, count, options["raw_threads"], transform)
            )
            yield DataLoader(dataset, sampler=order, collate_fn=_Collate(collate), **loader_options)


def _loader_error(error: Exception, source: str, prefix: str | None) -> StorageError:
    if isinstance(error, StorageError):
        message = str(error).rstrip("\n")
        if not message.startswith(f"Caught {type(error).__name__} in DataLoader worker process "):
            return StorageError(message)
        # PyTorch reconstructs the same exception type from the formatted worker traceback.
        marker = f"{type(error).__module__}.{type(error).__qualname__}: "
        final_line = message.rsplit("\n", 1)[-1]
        if final_line.startswith(marker):
            return StorageError(final_line.removeprefix(marker))
    if source == "packed":
        if isinstance(error, FileNotFoundError):
            return StorageError(f"A packed chunk is missing under prefix {prefix!r}. Repack the dataset.")
        if isinstance(error, (ValueError, TypeError, KeyError, IndexError, EOFError, OverflowError, struct.error)):
            return StorageError(f"Could not decode a corrupt packed item under prefix {prefix!r}. Repack the dataset.")
        return StorageError(f"The packed reader stopped under prefix {prefix!r}. Check memory or lower the worker count.")
    return StorageError("The raw loader stopped. Check memory or lower the worker count.")


def _measure(
    open_loader, consume, source: str, item_sizes: list[int], report: Progress, *,
    prefix: str | None = None, cache_dir: Path | None = None,
) -> dict:
    count = len(item_sizes)
    total_bytes = sum(item_sizes)
    label = f"{source.title()} read"
    report(label, 0, count, 0, total_bytes)
    seen = set()
    processed_bytes = 0
    seconds_consume = 0.0
    started = perf_counter()
    monitor = _CachePeak(cache_dir) if cache_dir is not None else nullcontext()
    with monitor as peak, open_loader() as loader:
        opened = perf_counter()
        try:
            iterator = iter(loader)
        except Exception as error:
            raise _loader_error(error, source, prefix) from None
        seconds_wait = perf_counter() - opened
        completed = False
        try:
            while True:
                before = perf_counter()
                try:
                    result = next(iterator)
                except StopIteration:
                    break
                except Exception as error:
                    raise _loader_error(error, source, prefix) from None
                seconds_wait += perf_counter() - before
                if isinstance(result, WorkerFailure):
                    raise StorageError(result.message)
                indices, batch = result
                for index in indices:
                    if type(index) is not int or not 0 <= index < count or index in seen:
                        where = f" under prefix {prefix!r}" if prefix is not None else ""
                        raise StorageError(
                            f"The {source} read yielded an invalid or repeated item index{where}. Repack the dataset."
                        )
                    seen.add(index)
                    processed_bytes += item_sizes[index]
                before = perf_counter()
                consume(indices, batch)
                finished = perf_counter()
                seconds_consume += finished - before
                if peak is not None and len(seen) == count:
                    peak.finish()
                report(label, len(seen), count, processed_bytes, total_bytes)
            if len(seen) != count:
                raise StorageError(
                    f"The {source} read did not yield every item exactly once. Check the loader workers and verify the dataset."
                )
            completed = True
        finally:
            # Shut down explicitly even when an exception retains the iterator.
            try:
                shutdown = getattr(iterator, "_shutdown_workers", None)
                if shutdown is not None:
                    shutdown()
                close = getattr(iterator, "close", None)
                if close is not None:
                    close()
            except Exception:
                if completed:
                    raise
    return {
        "source": source, "seconds_total": finished - started, "seconds_open": opened - started,
        "seconds_wait": seconds_wait, "seconds_consume": seconds_consume, "items": count,
        "peak_cache_bytes": peak.peak if peak is not None else 0,
    }


def _request_counts(sources, source, log, materialized) -> dict:
    if source == "packed":
        chunks = materialized["chunks"]
        prefix = sources.scope.prefix
        expected = [("GET", prefix + INDEX)]
        expected.extend((method, prefix + name) for name in chunks for method in ("HEAD", "GET"))
        estimate = 1 + sum(1 + math.ceil(size / _PART_BYTES) for size in chunks.values())
        method = _PACKED_ESTIMATE
    else:
        expected = [("GET", sources.raw_prefix + file["path"]) for file in sources.files]
        estimate, method = len(expected), _RAW_ESTIMATE
    counts = summarize_attempts(log, expected, estimate, method)
    counts["extra_attempts"] = max(0, counts["count"] - estimate) if counts["label"] == "measured" else None
    return counts


def _summary(runs: list[dict]) -> dict:
    seconds = [run["seconds_total"] for run in runs]
    requests = [run["requests"] for run in runs]
    labels = {entry["label"] for entry in requests}
    measured = labels == {"measured"}
    return {
        "median_seconds": median(seconds), "range_seconds": [min(seconds), max(seconds)], "runs": runs,
        "requests": {
            "count": median(entry["count"] for entry in requests),
            "label": "measured" if measured else "estimated",
            "method": requests[0]["method"] if len(labels) == 1 else "Includes runs with estimated request counts.",
            "extra_attempts": median(entry["extra_attempts"] for entry in requests) if measured else None,
        },
    }


def _compare(
    sources: _Sources, *, batch_size: int | None, seed: int, shuffle: bool, from_packed, from_raw, collate,
    make_consumer, note, report, options: dict, cache_limit: int | None,
) -> dict:
    from .litdata_io import open_verified_version

    note = note or (lambda message: None)
    report = report or (lambda *args: None)
    sizes = [sum(file["size"] for file in row["files"]) for row in sources.rows]
    count = len(sizes)
    order = list(range(count)) if shuffle else range(count)
    if shuffle:
        Random(seed).shuffle(order)
    requested = {name: options[name] for name in ("raw_workers", "packed_workers")}
    options = options | {
        "seed": seed, "shuffle": shuffle, "cooldown_reason": _COOLDOWN_REASON,
        **{name: min(workers, count) for name, workers in requested.items()},
        "requested_workers": requested,
    }
    options["packed_batch_size"] = batch_size or min(16, max(1, count // max(1, options["packed_workers"])))
    target = math.ceil(6 * options["raw_threads"] * count / len(sources.files))
    options["raw_batch_size"] = batch_size or min(target, max(1, count // max(1, options["raw_workers"])))
    repeats, cooldown = options["repeats"], options["cooldown"]
    pairs = [("packed", "raw"), ("raw", "packed")]
    read_order = [source for repetition in range(repeats) for source in pairs[repetition % 2]]
    packed_bytes = sources.receipt.get("packed_bytes")
    chunks = sources.receipt.get("chunk_count")
    if any(type(total) is not int or total < 1 for total in (packed_bytes, chunks)):
        with TemporaryDirectory(prefix="b2-read-plan-") as scratch:
            reader = open_verified_version(B2Storage(sources.config), sources.scope, sources.receipt, cache_dir=scratch)
            packed_bytes = reader.packed_index_bytes + sum(reader.packed_chunks.values())
            chunks = len(reader.packed_chunks)
            del reader
    approx = 1 + chunks + max(chunks, math.ceil(packed_bytes / _PART_BYTES))
    read_noun = "read" if repeats == 1 else "reads"
    note(
        f"Planned {repeats:,} {read_noun} per source for {sources.scope.name}. "
        f"Packed total: {repeats * packed_bytes:,} bytes and about {repeats * approx:,} requests. "
        f"Raw total: {repeats * sum(sizes):,} bytes and {repeats * len(sources.files):,} GETs "
        f"under prefix {sources.raw_prefix!r}. Retries and setup requests are additional."
    )
    runs = {"packed": [], "raw": []}
    with TemporaryDirectory(prefix="b2-compare-") as scratch:
        root = Path(scratch)
        rows_file = root / "rows.json"
        rows_file.write_bytes(encode_json({"items": sources.rows}))
        for run_number, source in enumerate(read_order):
            wait = cooldown if run_number == 0 or read_order[run_number - 1] == "raw" else 0
            if wait:
                wait_noun = "second" if wait == 1 else "seconds"
                note(f"Waiting {wait:g} {wait_noun} before {source} read. {_COOLDOWN_REASON}")
                sleep(wait)
            consume = make_consumer(source)
            with TemporaryDirectory(prefix=f"{source}-", dir=root) as work:
                work = Path(work)
                materialized = {}
                transform = from_packed if source == "packed" else from_raw
                result = _measure(
                    partial(
                        _loader,
                        sources, source, work, rows_file, order, options, transform, collate, materialized,
                        open_verified_version, cache_limit,
                    ),
                    consume, source, sizes, report,
                    prefix=sources.scope.prefix if source == "packed" else sources.raw_prefix,
                    cache_dir=work / "cache" if source == "packed" else None,
                )
                del consume
                result["requests"] = _request_counts(sources, source, work / "requests.log", materialized)
                if source == "packed":
                    result.update(bytes=materialized["bytes"], chunks=len(materialized["chunks"]))
                else:
                    result.update(bytes=sum(sizes), objects=len(sources.files))
                result["cooldown_seconds"] = wait
                runs[source].append(result)
    return {
        "version": sources.scope.name, "packed_prefix": sources.scope.prefix, "raw_prefix": sources.raw_prefix,
        "region": sources.config.region, "configuration": options, "read_order": read_order,
        **{source: _summary(results) for source, results in runs.items()},
    }
