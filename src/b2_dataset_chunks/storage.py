import json
import os
import re
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from random import uniform
from threading import Event
from time import monotonic, sleep
from typing import BinaryIO

import boto3
from boto3.s3.transfer import TransferConfig
from botocore.config import Config
from botocore.exceptions import ClientError
from dotenv import dotenv_values

from .request_log import attach_request_log
from .storage_errors import (
    DENIED_CODES,
    TEMPORARY_CODES,
    StorageError,
    TransientStorageError,
    access_denied,
    storage_operation,
)

USER_AGENT = "b2ai-litdata-small-file-packing"
UPLOAD_WORKERS = 32
_TRANSFER_ATTEMPTS = 9
# LitData also waits up to 120 seconds for a chunk by default.
READ_RETRY_SECONDS = 120
_REQUIRED = {
    "B2_APPLICATION_KEY_ID": "your_key_id",
    "B2_APPLICATION_KEY": "your_application_key",
    "B2_BUCKET_NAME": "your-bucket-name",
    "B2_REGION": "your-b2-region",
}
_MISSING = {"NoSuchKey", "NoSuchVersion", "NotFound", "404"}
_DELETE_ATTEMPTS = 4


class InputError(ValueError):
    """Invalid command input or configuration."""


class InvalidRecord(StorageError):
    """A stored JSON record is invalid."""


def key_problem(key: str) -> str | None:
    if re.search(r"[\x00-\x1f\x7f]", key):
        return "contains a control character"
    try:
        if len(key.encode("utf-8")) > 1024:
            return "exceeds 1,024 UTF-8 bytes including the prefix"
    except UnicodeError:
        return "is not valid UTF-8"
    if re.search(r"[\ufffe\uffff]", key):
        return "contains a character unsupported by S3 bulk deletion"
    return None


def valid_key_path(path: str) -> bool:
    return all(part not in {"", ".", ".."} for part in path.split("/")) and key_problem(path) is None


def normalize_prefix(value: str) -> str:
    if value != value.strip(" "):
        raise InputError("The B2 prefix cannot have leading or trailing spaces.")
    path = value.removesuffix("/")
    if problem := key_problem(path + "/"):
        raise InputError(f"The B2 prefix {problem}.")
    if not valid_key_path(path):
        raise InputError("Use a nonempty prefix without empty, '.' or '..' segments.")
    return path + "/"


@dataclass(frozen=True)
class B2Config:
    root: str
    key_id: str = field(repr=False)
    application_key: str = field(repr=False)
    bucket: str = field(repr=False)
    region: str
    public_url_base: str = field(default="", repr=False)
    request_log: Path | None = field(default=None, repr=False)
    max_pool_connections: int = UPLOAD_WORKERS

    @property
    def endpoint_url(self) -> str:
        return f"https://s3.{self.region}.backblazeb2.com"


def load_config(prefix: str | None = None) -> B2Config:
    local = {}
    if os.environ.get("PYTHON_DOTENV_DISABLED", "").lower() not in {"1", "true", "t", "yes", "y"}:
        try:
            local = dotenv_values(Path.cwd() / ".env", interpolate=False)
        except (OSError, UnicodeError):
            raise InputError("Could not read the local B2 configuration.") from None

    def value(name: str) -> str:
        return (os.environ.get(name, local.get(name)) or "").strip()

    root = prefix if prefix is not None else (os.environ.get("B2_SAMPLE_ROOT", local.get("B2_SAMPLE_ROOT")) or "")
    if prefix is None and (not root or root.removesuffix("/") == "your-sample-root"):
        raise InputError("Set B2_SAMPLE_ROOT or pass --prefix with a nonempty prefix.")
    root = normalize_prefix(root)
    missing = [name for name, placeholder in _REQUIRED.items() if value(name) in {"", placeholder}]
    if missing:
        raise InputError("Set B2 configuration variables: " + ", ".join(missing))
    region = value("B2_REGION")
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)+", region):
        raise InputError("Set a valid B2_REGION.")
    return B2Config(
        root, value("B2_APPLICATION_KEY_ID"), value("B2_APPLICATION_KEY"),
        value("B2_BUCKET_NAME"), region, value("B2_PUBLIC_URL_BASE"),
    )


def make_s3_client(config: B2Config):
    return boto3.client(
        "s3",
        endpoint_url=config.endpoint_url,
        region_name=config.region,
        aws_access_key_id=config.key_id,
        aws_secret_access_key=config.application_key,
        config=Config(
            connect_timeout=5,
            read_timeout=30,
            retries={"mode": "standard", "total_max_attempts": 8},
            max_pool_connections=config.max_pool_connections,
            signature_version="s3v4",
            user_agent_extra=USER_AGENT,
        ),
    )


def _unique_fields(fields: Iterable[tuple[str, object]]) -> dict:
    result = {}
    for key, value in fields:
        if key in result:
            raise ValueError("Duplicate field")
        result[key] = value
    return result


def decode_json(body: bytes | str):
    return json.loads(body, object_pairs_hook=_unique_fields)


def encode_json(data: dict, *, indent: int | None = None) -> bytes:
    return json.dumps(data, ensure_ascii=False, allow_nan=False, indent=indent).encode("utf-8")


def _retry_transient[R](operation: Callable[[], R], stopped: Event) -> R | None:
    """Repeat an operation after transient failures, or return None once stopped."""
    for attempt in range(_TRANSFER_ATTEMPTS):
        if stopped.is_set():
            return None
        try:
            return operation()
        except TransientStorageError:
            if attempt == _TRANSFER_ATTEMPTS - 1:
                raise
            delay = min(2 ** attempt, 60)
            if stopped.wait(uniform(0.75 * delay, delay)):
                return None


def retry_read[R](read: Callable[[], R]) -> R:
    """Repeat a read after transient failures until the retry window ends."""
    deadline = monotonic() + READ_RETRY_SECONDS
    while True:
        try:
            return read()
        except TransientStorageError:
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise
            sleep(min(1 + uniform(0, 0.5), remaining))
            if monotonic() >= deadline:
                raise


def transfer_many[T](
    entries: Iterable[T], transfer: Callable[[T], int], progress: Callable[[int, int], None],
) -> None:
    """Run a bounded window of transfers, retry transient failures, and report completed entries and bytes."""
    stopped = Event()

    def transfer_one(entry: T) -> int | None:
        try:
            return _retry_transient(partial(transfer, entry), stopped)
        except BaseException:
            stopped.set()
            raise

    remaining = iter(entries)
    pending = set()
    count = bytes_done = 0
    executor = ThreadPoolExecutor(max_workers=UPLOAD_WORKERS)
    try:
        while True:
            while len(pending) < UPLOAD_WORKERS and not stopped.is_set():
                entry = next(remaining, None)
                if entry is None:
                    break
                pending.add(executor.submit(transfer_one, entry))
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


@dataclass(frozen=True)
class ObjectVersion:
    key: str
    version_id: str
    size: int
    latest: bool = False
    delete_marker: bool = False

    @property
    def identity(self) -> tuple[str, str]:
        return self.key, self.version_id


class B2Storage:
    def __init__(self, config: B2Config):
        if config.root != normalize_prefix(config.root):
            raise InputError("Use a slash-terminated write root.")
        self.config = config
        with storage_operation("client setup", config.root):
            self.client = make_s3_client(config)
            if config.request_log is not None:
                attach_request_log(self.client, config.request_log, config.bucket)

    def require_write_key(self, key: str) -> None:
        if problem := key_problem(key):
            raise InputError(f"B2 object key {key!r} {problem}.")
        if not key.startswith(self.config.root) or not valid_key_path(key):
            raise InputError("Refusing a write or delete outside the valid root key space.")

    def put_json(self, key: str, data: dict, *, scope: str | None = None) -> None:
        self.put_bytes(key, encode_json(data), content_type="application/json", scope=scope)

    def put_bytes(
        self, key: str, data: bytes, *, content_type: str, scope: str | None = None,
    ) -> None:
        self.require_write_key(key)

        def write() -> None:
            with storage_operation("write", scope or key.rpartition("/")[0] + "/", key=key):
                self.client.put_object(Bucket=self.config.bucket, Key=key, Body=data, ContentType=content_type)

        _retry_transient(write, Event())

    def upload_file(
        self, key: str, file: BinaryIO, *, scope: str, sha256: str | None = None, single_put: bool = False,
    ) -> None:
        self.require_write_key(key)
        extra = {"Metadata": {"sha256": sha256}} if sha256 is not None else None
        with storage_operation("upload", scope, key=key):
            if single_put:
                self.client.put_object(Bucket=self.config.bucket, Key=key, Body=file, **(extra or {}))
                return
            self.client.upload_fileobj(
                file, self.config.bucket, key, ExtraArgs=extra,
                Config=TransferConfig(preferred_transfer_client="classic", use_threads=False),
            )

    def head(self, key: str, *, scope: str) -> dict | None:
        with storage_operation("read metadata", scope, key=key):
            try:
                return self.client.head_object(Bucket=self.config.bucket, Key=key)
            except ClientError as exc:
                if exc.response.get("Error", {}).get("Code") in _MISSING:
                    return None
                raise

    @contextmanager
    def open_read(
        self, key: str, *, scope: str, version_id: str | None = None, etag: str | None = None,
        expected_size: int | None = None,
    ) -> Iterator[BinaryIO | None]:
        with storage_operation("read", scope, key=key):
            arguments = {"VersionId": version_id} if version_id is not None else {}
            if etag is not None:
                arguments["IfMatch"] = etag
            try:
                response = self.client.get_object(Bucket=self.config.bucket, Key=key, **arguments)
            except ClientError as exc:
                code = exc.response.get("Error", {}).get("Code")
                if etag is not None and code in _MISSING | {"412", "PreconditionFailed"}:
                    raise StorageError(f"Source changed under prefix {scope!r}.") from None
                if code in _MISSING:
                    yield None
                    return
                raise
            with closing(response["Body"]) as body:
                if expected_size is not None and response.get("ContentLength") != expected_size:
                    raise StorageError(f"Object size differs from the recorded size under prefix {scope!r}.")
                yield body

    def read_bytes(self, key: str, *, scope: str, version_id: str | None = None) -> bytes | None:
        with self.open_read(key, scope=scope, version_id=version_id) as body:
            return None if body is None else body.read()

    def read_json(
        self, key: str, *, scope: str, version_id: str | None = None,
    ) -> dict | None:
        body = self.read_bytes(key, scope=scope, version_id=version_id)
        if body is None:
            return None
        try:
            record = decode_json(body)
        except (ValueError, RecursionError):
            raise InvalidRecord(f"Invalid JSON record under prefix {scope!r}.") from None
        if not isinstance(record, dict):
            raise InvalidRecord(f"Invalid JSON record under prefix {scope!r}.")
        return record

    def _pages(self, operation: str, prefix: str) -> Iterator[dict]:
        if not prefix.endswith("/") or not valid_key_path(prefix[:-1]):
            raise InputError("Use an explicit, slash-terminated read prefix.")
        with storage_operation("list", prefix):
            paginator = self.client.get_paginator(operation)
            yield from paginator.paginate(Bucket=self.config.bucket, Prefix=prefix)

    def list_objects(self, prefix: str) -> Iterator[dict]:
        for page in self._pages("list_objects_v2", prefix):
            yield from page.get("Contents", ())

    def list_versions(self, prefix: str) -> Iterator[ObjectVersion]:
        for page in self._pages("list_object_versions", prefix):
            for item in page.get("Versions", ()):
                yield ObjectVersion(item["Key"], item["VersionId"], item["Size"], item["IsLatest"])
            for item in page.get("DeleteMarkers", ()):
                yield ObjectVersion(item["Key"], item["VersionId"], 0, item["IsLatest"], True)

    def delete_versions(self, prefix: str, entries: Sequence[ObjectVersion]) -> None:
        pending = []
        for entry in entries:
            self.require_write_key(entry.key)
            if not prefix.endswith("/") or not entry.key.startswith(prefix) or not entry.version_id:
                raise InputError("Refusing a delete outside the requested prefix or without a version ID.")
            pending.append(entry)
        for attempt in range(_DELETE_ATTEMPTS):
            if not pending:
                return
            with storage_operation("delete", prefix):
                result = self.client.delete_objects(
                    Bucket=self.config.bucket,
                    Delete={
                        "Objects": [{"Key": entry.key, "VersionId": entry.version_id} for entry in pending],
                        "Quiet": False,
                    },
                )
            errors = result.get("Errors", ())
            codes = {error.get("Code") for error in errors}
            if codes & DENIED_CODES:
                raise access_denied(prefix)
            if codes - TEMPORARY_CODES or (errors and attempt == _DELETE_ATTEMPTS - 1):
                raise StorageError(f"Delete response reported errors under prefix {prefix!r} ({len(errors):,}).")
            confirmed = {
                (item.get("Key"), item.get("VersionId") or item.get("DeleteMarkerVersionId"))
                for item in result.get("Deleted", ())
            }
            failed = {(item.get("Key"), item.get("VersionId")) for item in errors}
            expected = {entry.identity for entry in pending}
            missing = len(expected - confirmed - failed)
            if missing:
                raise StorageError(f"Could not confirm deletion under prefix {prefix!r} ({missing:,} missing).")
            if failed - expected or failed & confirmed:
                raise StorageError(f"Delete response contained mismatched confirmations under prefix {prefix!r}.")
            pending = [entry for entry in pending if entry.identity in failed]
            if pending:
                sleep(2 ** attempt)
