import socket
from collections.abc import Iterator
from contextlib import contextmanager

from boto3.exceptions import S3UploadFailedError
from botocore.exceptions import (
    BotoCoreError,
    ClientError,
    ConnectionClosedError,
    ConnectionError,
    ConnectTimeoutError,
    EndpointConnectionError,
    ReadTimeoutError,
    ResponseStreamingError,
)
from urllib3.exceptions import NameResolutionError

DENIED_CODES = {"AccessDenied", "Forbidden", "403"}
TEMPORARY_CODES = {"SlowDown", "ServiceUnavailable", "InternalError", "RequestTimeout"}
_THROTTLING_CODES = {
    "429", "BandwidthLimitExceeded", "LimitExceededException", "PriorRequestNotComplete",
    "ProvisionedThroughputExceededException", "RequestLimitExceeded", "RequestThrottled",
    "RequestThrottledException", "ThrottledException", "Throttling", "ThrottlingException",
    "TooManyRequests", "TooManyRequestsException",
}
_TRANSIENT_CODES = TEMPORARY_CODES | _THROTTLING_CODES
_KNOWN_CODES = DENIED_CODES | _TRANSIENT_CODES | {
    "InvalidAccessKeyId", "SignatureDoesNotMatch", "ExpiredToken", "NoSuchBucket",
    "NoSuchKey", "NoSuchVersion", "NotFound", "404", "503", "InvalidRequest",
    "BadDigest", "PreconditionFailed", "412", "InvalidArgument",
}


class StorageError(RuntimeError):
    """An operation failed with a message safe to show to the user."""


class TransientStorageError(StorageError):
    """A storage request may succeed if retried."""


def _parser_error(error: AttributeError) -> bool:
    trace = error.__traceback__
    while trace is not None:
        if trace.tb_frame.f_globals.get("__name__") == "botocore.parsers":
            return True
        trace = trace.tb_next
    return False


def _transient(error: BaseException) -> bool:
    if isinstance(error, ClientError):
        status = error.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        code = error.response.get("Error", {}).get("Code")
        if status is None and isinstance(code, str) and len(code) == 3 and code.isdecimal():
            status = int(code)
        return status == 429 or (type(status) is int and 500 <= status < 600) or (
            isinstance(code, str) and code in _TRANSIENT_CODES
        )
    return isinstance(error, (ConnectionError, ConnectionClosedError, ReadTimeoutError, ResponseStreamingError)) or (
        isinstance(error, AttributeError) and _parser_error(error)
    )


def access_denied(prefix: str, *, object_name: str = "", code: str | None = None) -> StorageError:
    cause = f" ({code})" if code in DENIED_CODES else ""
    return StorageError(
        f"B2 access denied{cause}{object_name} for prefix {prefix!r}. See docs/setup-b2.md#if-it-does-not-work."
    )


def _cause(error: BaseException) -> str:
    if isinstance(error, ClientError):
        code = error.response.get("Error", {}).get("Code")
        return code if isinstance(code, str) and code in _KNOWN_CODES else "request rejected"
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
    except (ClientError, BotoCoreError, S3UploadFailedError, AttributeError) as exc:
        if isinstance(exc, AttributeError) and not _parser_error(exc):
            raise
        source = (exc.__cause__ or exc.__context__ or exc) if isinstance(exc, S3UploadFailedError) else exc
        where = f" for object {key.removeprefix(prefix)!r}" if key is not None else ""
        code = _cause(source)
        denied = isinstance(source, ClientError) and (
            code in DENIED_CODES
            or source.response.get("ResponseMetadata", {}).get("HTTPStatusCode") == 403
        )
        error_type = TransientStorageError if _transient(source) else StorageError
        error = access_denied(prefix, object_name=where, code=code) if denied else error_type(
            f"Could not complete {operation}{where} under prefix {prefix!r} ({code})."
        )
    else:
        return

    try:
        raise error from None
    finally:
        error.__context__ = None
