import errno
import hashlib
import logging
import re
import stat
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from shutil import rmtree
from tempfile import mkdtemp
from threading import get_ident
from urllib.parse import quote, unquote, urlsplit
from weakref import finalize

from boto3.exceptions import RetriesExceededError
from botocore.config import Config
from botocore.exceptions import ClientError, ConnectTimeoutError, ReadTimeoutError
from litdata import StreamingDataset

# Catch the pinned loader's wait exception before it exposes a cache path.
from litdata.exceptions import ChunkWaitTimeoutError

# Bind the local index and keep LitData's own chunk downloader and S3 transfers.
from litdata.streaming import downloader
from litdata.streaming.reader import PrepareChunksThread
from litdata.streaming.resolver import Dir

from .catalog import INDEX, Catalog, Scope
from .integrity import FIELD_SERIALIZERS, bind_manifest, item_layout
from .local_files import open_local_file
from .request_log import attach_request_log
from .storage import (
    USER_AGENT,
    B2Storage,
    InputError,
    StorageError,
    decode_json,
    retry_read,
    storage_operation,
)
from .storage_errors import TransientStorageError

MAX_INDEX_BYTES = 32 * 1024 * 1024
MAX_CHUNK_BYTES = 2**32 - 1
MAX_ITEMS = 2**32 - 1
STREAM_CONNECT_TIMEOUT = 5
STREAM_READ_TIMEOUT = 10
STREAM_TOTAL_ATTEMPTS = 4
_NULL_CONFIG = {
    "compression", "compression_level", "compression_batch_size",
    "ipc_compression", "chunk_size", "encryption",
}
_CONFIG_FIELDS = _NULL_CONFIG | {"chunk_bytes", "data_format", "data_spec", "item_loader", "types"}
_CHUNK_FIELDS = {"filename", "chunk_size", "chunk_bytes", "dim"}
_LEAF = {"type": None, "context": None, "children_spec": []}


class InvalidIndex(StorageError):
    """A missing, malformed, or unsupported LitData index."""


def _size_in_bytes(value: str | int) -> int:
    # The pinned library exposes the size parser through optimize(), without a public validator.
    from litdata.utilities.format import _convert_bytes_to_int

    if isinstance(value, str):
        return int(value) if value.isdecimal() else _convert_bytes_to_int(value)
    return value


def parse_chunk_size(value: str | int) -> int:
    try:
        size = _size_in_bytes(value)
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
        or any(serializer not in FIELD_SERIALIZERS.values() for serializer in types.values())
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


def wrap_item(item: dict) -> dict:
    from litdata import File, Text

    item_layout(item)
    wrappers = {bytes: lambda value: File(bytes=value), str: lambda value: Text(text=value)}
    return {name: wrappers[type(value)](value) if type(value) in wrappers else value for name, value in item.items()}


def local_items(directory: Path, index: dict):
    """Open the private, validated output and read every position in index order."""
    names = _flat_fields(index["config"])
    dataset = StreamingDataset(str(directory), cache_dir=str(directory), shuffle=False)
    for position in range(len(dataset)):
        item = dataset[position]
        if type(item) is not dict or list(item) != names or item_layout(item) != index["config"]["types"]:
            raise InvalidIndex(f"LitData item {position:,} does not match the verified field layout.")
        yield item

class _StreamConfig(Config):
    # Unpickling the config imports the downloader here in spawned workers.
    snapshot: Path
    prefix: str
    request_log: Path | None
    bucket: str
    quiet_prefetch_errors: bool = False
    max_pre_download: int | None = None


_report_prefetch_crash = PrepareChunksThread._report_crash
_cap_prefetch_for_cache_budget = PrepareChunksThread._cap_pre_download_for_cache_budget


def _reserve_demand_slots(thread: PrepareChunksThread) -> None:
    _cap_prefetch_for_cache_budget(thread)
    config = (thread._config._storage_options or {}).get("config")
    if not isinstance(config, _StreamConfig):
        return
    if config.max_pre_download is not None:
        # LitData raises small values for remote data, so many workers can request a whole dataset at once.
        thread._max_pre_download = min(thread._max_pre_download, max(2, config.max_pre_download))
    if thread._delete_chunks_when_processed:
        workers = max(1, thread._worker_env.world_size)
        # Leave a disk slot per worker for chunks needed by a waiting read.
        cap = max(2, thread._max_chunk_slots() // workers - 1)
        thread._max_pre_download = min(thread._max_pre_download, cap)


PrepareChunksThread._cap_pre_download_for_cache_budget = _reserve_demand_slots


def _report_stream_crash(thread: PrepareChunksThread, error: BaseException) -> None:
    config = (thread._config._storage_options or {}).get("config")
    if not isinstance(config, _StreamConfig) or not config.quiet_prefetch_errors:
        _report_prefetch_crash(thread, error)


# LitData already forwards prefetch errors to the reader. Its additional stderr traceback can expose local paths.
PrepareChunksThread._report_crash = _report_stream_crash


@contextmanager
def _ignore_small_cache_warning():
    # The warning assumes 64 MB chunks and advises a 25 GB cache, whatever the dataset size.
    logger = logging.getLogger("litdata.streaming.dataset")
    caller = get_ident()

    def keep(record):
        return record.thread != caller or not record.getMessage().startswith(
            "The provided `max_cache_size` is less than 25GB."
        )

    logger.addFilter(keep)
    try:
        yield
    finally:
        logger.removeFilter(keep)


class _StalledConnection(TransientStorageError):
    """The packed read could not advance within the connection timeout."""


def _stalled(prefix: str) -> _StalledConnection:
    return _StalledConnection(
        f"The packed read stalled under prefix {prefix!r}. Increase the cache limit or check your connection, then retry."
    )


def _check_snapshot(path: Path) -> None:
    try:
        if stat.S_ISREG(path.lstat().st_mode):
            return
    except FileNotFoundError:
        pass
    raise InvalidIndex("The verified LitData index snapshot is missing or has been replaced.")


def _decode_object_key(params: dict, **kwargs) -> None:
    # The pinned S3 downloader takes the key directly from the parsed URI path.
    if "Key" in params:
        params["Key"] = unquote(params["Key"])


class _B2Downloader(downloader.S3Downloader):
    @contextmanager
    def _chunk_request(self, remote: str):
        config = self._storage_options.get("config")
        if not isinstance(config, _StreamConfig):
            yield
            return
        key = unquote(urlsplit(remote).path.lstrip("/"))
        with storage_operation("read chunk", config.prefix, key=key):
            if config.request_log is not None:
                attach_request_log(self._client.client, config.request_log, config.bucket)
            if "%" in remote:
                self._client.client.meta.events.register(
                    "before-parameter-build.s3", _decode_object_key, unique_id="sample-uri-key",
                )
            try:
                yield
            except ClientError as error:
                if error.response.get("ResponseMetadata", {}).get("HTTPStatusCode") == 404:
                    raise StorageError(f"A packed chunk is missing under prefix {config.prefix!r}. Repack the dataset.") from None
                raise
            except (ConnectTimeoutError, ReadTimeoutError, RetriesExceededError):
                raise _stalled(config.prefix) from None

    def download_file(self, remote_filepath: str, local_filepath: str) -> None:
        config = self._storage_options.get("config")
        if isinstance(config, _StreamConfig) and remote_filepath.rsplit("/", 1)[-1] == INDEX:
            _check_snapshot(config.snapshot)
            if Path(local_filepath) != config.snapshot:
                raise InvalidIndex("LitData must use the verified index snapshot.")
            return

        def download() -> None:
            with self._chunk_request(remote_filepath):
                super(_B2Downloader, self).download_file(remote_filepath, local_filepath)

        retry_read(download)

    def download_bytes(self, remote_filepath: str, offset: int, length: int, local_chunkpath: str) -> bytes:
        def download() -> bytes:
            with self._chunk_request(remote_filepath):
                return super(_B2Downloader, self).download_bytes(remote_filepath, offset, length, local_chunkpath)

        return retry_read(download)


# The alternative transport does not carry botocore's custom user agent. Both settings are global:
# other LitData readers of s3:// in this process keep working, through boto3 and their own options.
downloader._OBSTORE_AVAILABLE = False
downloader.register_downloader("s3://", _B2Downloader, overwrite=True)


class VerifiedDataset(StreamingDataset):
    """A LitData reader whose cached index is bound to a verified snapshot."""

    def __init__(self, scope: Scope, receipt: dict, snapshot: Path, **options):
        self.packed_version = scope.name
        self.packed_prefix = scope.prefix
        self.packed_item_count = receipt["item_count"]
        self._receipt = receipt
        self._snapshot = snapshot
        super().__init__(**options)

    def get_len(self, num_workers: int, batch_size: int) -> int:
        _check_snapshot(self._snapshot)
        return super().get_len(num_workers, batch_size)

    def __getitem__(self, index):
        _check_snapshot(self._snapshot)
        try:
            return super().__getitem__(index)
        except ChunkWaitTimeoutError:
            raise _stalled(self.packed_prefix) from None
        except RuntimeError as error:
            # LitData re-raises download failures from its prefetch thread as RuntimeError.
            cause = error.__cause__
            if isinstance(cause, StorageError):
                raise cause from None
            while cause is not None:
                if isinstance(cause, OSError) and cause.errno == errno.ENOSPC:
                    raise StorageError(
                        "The disk is full while caching packed chunks. "
                        "Free up disk space or use a smaller cache limit if configurable."
                    ) from None
                cause = cause.__cause__
            raise


def open_verified_dataset(
    catalog: Catalog, dataset: str, version: str | None = None, **options,
) -> VerifiedDataset:
    locked = options.keys() & {"index_path", "input_dir", "storage_options", "session_options",
                               "item_loader", "serializers", "encryption", "window_direct_io", "_cache_budget"}
    if locked:
        raise InputError("Cannot override verified reader options: " + ", ".join(sorted(locked)))

    scope, receipt = catalog.resolve_version_record(dataset, version)
    return open_verified_version(catalog.storage, scope, receipt, **options)


def open_verified_version(
    storage: B2Storage, scope: Scope, receipt: dict, *, _cache_budget: Callable[[int], int] | None = None, **options,
) -> VerifiedDataset:
    prefix = scope.prefix
    count = receipt.get("item_count")
    if not _bounded_int(count, MAX_ITEMS):
        raise InvalidIndex(f"Invalid item count in the packed version record under prefix {prefix!r}.")
    with storage.open_read(prefix + INDEX, scope=prefix) as stream:
        if stream is None:
            raise InvalidIndex(f"Missing LitData index under prefix {prefix!r}.")
        body = stream.read(MAX_INDEX_BYTES + 1)
    if len(body) > MAX_INDEX_BYTES or hashlib.sha256(body).hexdigest() != receipt.get("index_sha256"):
        raise InvalidIndex(f"LitData index size or digest differs from the packed version under prefix {prefix!r}.")
    index = validate_index(body, items=count)
    if index["config"]["types"] != receipt.get("fields"):
        raise InvalidIndex(f"LitData index field layout differs from the packed version under prefix {prefix!r}.")

    chunks = {chunk["filename"]: chunk["chunk_bytes"] for chunk in index["chunks"]}
    if _cache_budget is not None:
        options["max_cache_size"] = _cache_budget(max(chunks.values()))
    parent = options.pop("cache_dir", None)
    if isinstance(parent, Dir):
        parent = parent.path
    if parent is not None:
        parent = Path(parent).resolve()
        parent.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix="b2-stream-", dir=parent))
    path = directory / INDEX
    b2 = storage.config
    try:
        path.write_bytes(body)
        path.chmod(0o400)
        transport = _StreamConfig(
            signature_version="s3v4",
            connect_timeout=STREAM_CONNECT_TIMEOUT, read_timeout=STREAM_READ_TIMEOUT,
            retries={"mode": "standard", "total_max_attempts": STREAM_TOTAL_ATTEMPTS},
            user_agent_extra=USER_AGENT,
        )
        transport.snapshot = path
        transport.prefix = prefix
        transport.request_log = b2.request_log
        transport.bucket = b2.bucket
        transport.quiet_prefetch_errors = _cache_budget is not None
        transport.max_pre_download = options.get("max_pre_download")
        with _ignore_small_cache_warning():
            reader = VerifiedDataset(
                scope, receipt, path,
                input_dir=Dir(path=str(directory), url=f"s3://{b2.bucket}/{quote(prefix.rstrip('/'), safe='/')}"),
                cache_dir=str(directory), index_path=str(path),
                storage_options={
                    "endpoint_url": b2.endpoint_url, "region_name": b2.region,
                    "aws_access_key_id": b2.key_id, "aws_secret_access_key": b2.application_key,
                    "config": transport,
                },
                **options,
            )
    except BaseException:
        rmtree(directory, ignore_errors=True)
        raise
    finalize(reader, rmtree, directory, ignore_errors=True)
    bind_manifest(reader, storage)
    reader.packed_chunks = chunks
    reader.packed_index_bytes = len(body)
    return reader


