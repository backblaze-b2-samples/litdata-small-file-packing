import json
import os
import re
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event
from time import sleep
from typing import BinaryIO

import boto3
from boto3.exceptions import S3UploadFailedError
from boto3.s3.transfer import TransferConfig
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from dotenv import dotenv_values

USER_AGENT = "b2ai-litdata-small-file-packing"
UPLOAD_WORKERS = 32
_REQUIRED = {
    "B2_APPLICATION_KEY_ID": "your_key_id",
    "B2_APPLICATION_KEY": "your_application_key",
    "B2_BUCKET_NAME": "your-bucket-name",
    "B2_REGION": "your-b2-region",
}
_DENIED = {"AccessDenied", "Forbidden", "403"}
_MISSING = {"NoSuchKey", "NoSuchVersion", "NotFound", "404"}
_RETRYABLE_DELETE_ERRORS = {"SlowDown", "ServiceUnavailable", "InternalError", "RequestTimeout"}
_DELETE_ATTEMPTS = 4


class InputError(ValueError):
    """Invalid command input or configuration."""


class StorageError(RuntimeError):
    """An operation failed with a message safe to show to the user."""


class InvalidRecord(StorageError):
    """A stored JSON record is invalid."""


def valid_key_path(path: str) -> bool:
    # DeleteObjects uses XML, where literal carriage returns are normalized.
    return all(part not in {"", ".", ".."} for part in path.split("/")) and re.fullmatch(
        r"[\x09\x0a\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]+", path
    ) is not None


def normalize_prefix(value: str) -> str:
    path = value.strip().removesuffix("/")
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

    root = prefix if prefix is not None else value("B2_SAMPLE_ROOT")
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
            max_pool_connections=UPLOAD_WORKERS,
            signature_version="s3v4",
            user_agent_extra=USER_AGENT,
        ),
    )


def _access_denied(prefix: str) -> StorageError:
    return StorageError(f"B2 access denied for prefix {prefix!r}. See docs/setup-b2.md#if-it-does-not-work.")


@contextmanager
def storage_operation(operation: str, prefix: str) -> Iterator[None]:
    try:
        yield
    except (ClientError, BotoCoreError, S3UploadFailedError) as exc:
        source = (exc.__cause__ or exc.__context__) if isinstance(exc, S3UploadFailedError) else exc
        denied = isinstance(source, ClientError) and (
            source.response.get("Error", {}).get("Code") in _DENIED
            or source.response.get("ResponseMetadata", {}).get("HTTPStatusCode") == 403
        )
    else:
        return

    failure = _access_denied(prefix) if denied else StorageError(
        f"B2 {operation} failed for prefix {prefix!r}."
    )
    try:
        raise failure from None
    finally:
        failure.__context__ = None


def _unique_fields(fields: Iterable[tuple[str, object]]) -> dict:
    result = {}
    for key, value in fields:
        if key in result:
            raise ValueError("Duplicate field")
        result[key] = value
    return result


def decode_json(body: bytes | str):
    return json.loads(body, object_pairs_hook=_unique_fields)


def encode_json(data: dict) -> bytes:
    return json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")


def transfer_many[T](
    entries: Iterable[T], transfer: Callable[[T], int], progress: Callable[[int, int], None],
) -> None:
    """Run a bounded window of transfers and report completed entries and bytes."""
    stopped = Event()

    def transfer_one(entry: T) -> int | None:
        if stopped.is_set():
            return None
        try:
            return transfer(entry)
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

    def require_write_key(self, key: str) -> None:
        if not key.startswith(self.config.root) or not valid_key_path(key):
            raise InputError("Refusing a write or delete outside the valid root key space.")

    def put_json(self, key: str, data: dict, *, scope: str | None = None) -> None:
        self.put_bytes(key, encode_json(data), content_type="application/json", scope=scope)

    def put_bytes(
        self, key: str, data: bytes, *, content_type: str, scope: str | None = None,
    ) -> None:
        self.require_write_key(key)
        with storage_operation("write", scope or key.rpartition("/")[0] + "/"):
            self.client.put_object(Bucket=self.config.bucket, Key=key, Body=data, ContentType=content_type)

    def upload_file(
        self, key: str, file: BinaryIO, *, scope: str, sha256: str | None = None,
    ) -> None:
        self.require_write_key(key)
        extra = {"Metadata": {"sha256": sha256}} if sha256 is not None else None
        with storage_operation("upload", scope):
            self.client.upload_fileobj(
                file, self.config.bucket, key, ExtraArgs=extra,
                Config=TransferConfig(preferred_transfer_client="classic", use_threads=False),
            )

    def head(self, key: str, *, scope: str) -> dict | None:
        with storage_operation("read metadata", scope):
            try:
                return self.client.head_object(Bucket=self.config.bucket, Key=key)
            except ClientError as exc:
                if exc.response.get("Error", {}).get("Code") in _MISSING:
                    return None
                raise

    @contextmanager
    def open_read(
        self, key: str, *, scope: str, version_id: str | None = None, etag: str | None = None,
    ) -> Iterator[BinaryIO | None]:
        with storage_operation("read", scope):
            arguments = {"VersionId": version_id} if version_id is not None else {}
            if etag is not None:
                arguments["IfMatch"] = etag
            try:
                response = self.client.get_object(Bucket=self.config.bucket, Key=key, **arguments)
            except ClientError as exc:
                code = exc.response.get("Error", {}).get("Code")
                if etag is not None and code in _MISSING | {"412", "PreconditionFailed"}:
                    raise StorageError(f"B2 source changed under prefix {scope!r}.") from None
                if code in _MISSING:
                    yield None
                    return
                raise
            with closing(response["Body"]) as body:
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
            if codes & _DENIED:
                raise _access_denied(prefix)
            if codes - _RETRYABLE_DELETE_ERRORS or (errors and attempt == _DELETE_ATTEMPTS - 1):
                raise StorageError(f"B2 reported {len(errors):,} delete errors under prefix {prefix!r}.")
            confirmed = {
                (item.get("Key"), item.get("VersionId") or item.get("DeleteMarkerVersionId"))
                for item in result.get("Deleted", ())
            }
            failed = {(item.get("Key"), item.get("VersionId")) for item in errors}
            expected = {entry.identity for entry in pending}
            missing = len(expected - confirmed - failed)
            if missing:
                raise StorageError(f"B2 omitted {missing:,} delete confirmations under prefix {prefix!r}.")
            if failed - expected or failed & confirmed:
                raise StorageError(f"B2 returned mismatched delete confirmations under prefix {prefix!r}.")
            pending = [entry for entry in pending if entry.identity in failed]
            if pending:
                sleep(2 ** attempt)
