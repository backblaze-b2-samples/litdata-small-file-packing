"""Convert SDK failures to application errors before they leave the repo layer."""

import logging
from collections.abc import Iterator
from contextlib import contextmanager

from boto3.exceptions import S3UploadFailedError
from botocore.exceptions import BotoCoreError, ClientError

from app.types.errors import StorageAccessDenied

logger = logging.getLogger(__name__)

THROTTLED_CODES = {"SlowDown", "ServiceUnavailable", "503", "TooManyRequests"}
_KNOWN_CODES = THROTTLED_CODES | {
    "AccessDenied", "403", "Forbidden", "404", "NoSuchKey", "NoSuchBucket",
    "ExpiredToken", "InternalError", "InvalidAccessKeyId", "SignatureDoesNotMatch",
}


@contextmanager
def storage_operation(operation: str, prefix: str) -> Iterator[None]:
    try:
        yield
    except (ClientError, BotoCoreError, S3UploadFailedError) as exc:
        # boto3's managed upload wraps a ClientError in S3UploadFailedError.
        source = exc.__context__ if isinstance(exc, S3UploadFailedError) else exc
        code = type(exc).__name__
        denied = False
        if isinstance(source, ClientError):
            provider_code = source.response.get("Error", {}).get("Code")
            head_forbidden = operation == "head_object" and (
                provider_code in ("403", "Forbidden")
                or source.response.get("ResponseMetadata", {}).get("HTTPStatusCode") == 403
            )
            denied = provider_code == "AccessDenied" or head_forbidden
            code = "403" if head_forbidden else "ClientError"
            if isinstance(provider_code, str) and provider_code in _KNOWN_CODES:
                code = provider_code
        logger.warning("B2 %s failed", operation, extra={"error_code": code, "prefix": prefix})

    else:
        return

    failure = (
        StorageAccessDenied(prefix) if denied
        else RuntimeError(f"B2 {operation} failed for prefix {prefix!r}")
    )
    try:
        raise failure from None
    finally:
        # A with statement exits while the SDK exception is active.
        failure.__context__ = None
