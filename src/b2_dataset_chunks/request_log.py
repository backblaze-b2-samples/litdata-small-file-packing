import hashlib
import os
from collections.abc import Iterable
from functools import partial
from pathlib import Path
from urllib.parse import unquote, urlsplit


def request_id(method: str, key: str) -> str:
    return method + " " + hashlib.sha256(key.encode("utf-8")).hexdigest()


def _record_attempt(*, request, log: Path, bucket: str, **kwargs) -> None:
    url = urlsplit(request.url)
    key = unquote(url.path).lstrip("/")
    if not (url.hostname or "").startswith(bucket.lower() + "."):
        key = key.removeprefix(bucket + "/")
    line = (request_id(request.method, key) + "\n").encode("ascii")
    descriptor = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(descriptor, line)
    finally:
        os.close(descriptor)


def attach_request_log(client, log: Path, bucket: str) -> None:
    events = getattr(getattr(client, "meta", None), "events", None)
    if events is not None:
        events.register_first(
            "before-send.s3", partial(_record_attempt, log=log, bucket=bucket), unique_id="b2-request-count",
        )


def summarize_attempts(
    log: Path, expected: Iterable[tuple[str, str]], estimate: int, estimate_method: str,
) -> dict:
    try:
        attempts = log.read_text(encoding="ascii").splitlines()
    except FileNotFoundError:
        attempts = []
    if attempts and {request_id(method, key) for method, key in expected}.issubset(attempts):
        return {
            "count": len(attempts), "label": "measured",
            "method": "Botocore before-send events for every HTTP attempt, including retries and HEADs.",
        }
    return {"count": estimate, "label": "estimated", "method": estimate_method}
