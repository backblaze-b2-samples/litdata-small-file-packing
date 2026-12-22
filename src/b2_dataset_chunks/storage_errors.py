import socket
from collections.abc import Iterator
from contextlib import contextmanager

from boto3.exceptions import S3UploadFailedError
from botocore.exceptions import (
    BotoCoreError,
    ClientError,
    ConnectionClosedError,
    ConnectTimeoutError,
    EndpointConnectionError,
    ReadTimeoutError,
    ResponseStreamingError,
)
from urllib3.exceptions import NameResolutionError

DENIED_CODES = {"AccessDenied", "Forbidden", "403"}
TEMPORARY_CODES = {"SlowDown", "ServiceUnavailable", "InternalError", "RequestTimeout"}
_KNOWN_CODES = DENIED_CODES | TEMPORARY_CODES | {
    "InvalidAccessKeyId", "SignatureDoesNotMatch", "ExpiredToken", "NoSuchBucket",
    "NoSuchKey", "NoSuchVersion", "NotFound", "404", "429", "503", "InvalidRequest",
    "BadDigest", "PreconditionFailed", "412", "TooManyRequests", "Throttling", "InvalidArgument",
}


class StorageError(RuntimeError):
    """An operation failed with a message safe to show to the user."""


def access_denied(prefix: str, *, object_name: str = "", code: str | None = None) -> StorageError:
    cause = f" ({code})" if code in DENIED_CODES else ""
    return StorageError(
        f"B2 access denied{cause}{object_name} for prefix {prefix!r}. See docs/setup-b2.md#if-it-does-not-work."
    )


def _cause(error: BaseException) -> str:
    if isinstance(error, ClientError):
        code = error.response.get("Error", {}).get("Code")
        return code if code in _KNOWN_CODES else "request rejected"
    if isinstance(error, (ConnectTimeoutError, ReadTimeoutError)):
        return "timed out"
    if isinstance(error, (ConnectionClosedError, ResponseStreamingError)):
        return "connection closed"
    if isinstance(error, EndpointConnectionError):
        source = error.kwargs.get("error")
        if isinstance(source, (socket.gaierror, NameResolutionError)):
            return "name resolution failed"
        return "connection failed"
    return "request failed"


@contextmanager
def storage_operation(operation: str, prefix: str, *, key: str | None = None) -> Iterator[None]:
    try:
        yield
    except (ClientError, BotoCoreError, S3UploadFailedError) as exc:
        source = (exc.__cause__ or exc.__context__ or exc) if isinstance(exc, S3UploadFailedError) else exc
        where = f" for object {key.removeprefix(prefix)!r}" if key is not None else ""
        code = _cause(source)
        denied = isinstance(source, ClientError) and (
            code in DENIED_CODES
            or source.response.get("ResponseMetadata", {}).get("HTTPStatusCode") == 403
        )
        error = access_denied(prefix, object_name=where, code=code) if denied else StorageError(
            f"B2 {operation} failed{where} under prefix {prefix!r} ({code})."
        )
    else:
        return

    try:
        raise error from None
    finally:
        error.__context__ = None
