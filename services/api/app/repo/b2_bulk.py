"""Bulk and prefix-scoped object operations for the sample's own prefixes.

Everything goes through the kit's one UA-tagged client
(`repo/b2_client.py::get_s3_client`, `user_agent_extra=b2ai-litdata-small-file-packing`).
The per-object read comparison needs an exact request count, so `RequestCounter`
hooks botocore's `before-send` event and counts only requests issued by threads
that opted in. Other API traffic sharing the client is never counted.
"""

import json
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from itertools import batched

from botocore.exceptions import BotoCoreError, ClientError

from app.config import settings
from app.repo.b2_client import _fetch_all_objects, _scoped_prefix, get_s3_client
from app.repo.list_cache import invalidate as invalidate_listing
from app.repo.list_cache import snapshot as listing_snapshot

_active = threading.local()


@dataclass
class RequestCounter:
    """Counts HTTP requests sent by threads running inside `counting(counter)`."""

    requests: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self) -> None:
        with self._lock:
            self.requests += 1


def _on_before_send(**_kwargs) -> None:
    counter = getattr(_active, "counter", None)
    if counter is not None:
        counter.add()


_hook_lock = threading.Lock()
_hooked_clients: set[int] = set()


def _ensure_hook() -> None:
    client = get_s3_client()
    with _hook_lock:
        if id(client) not in _hooked_clients:
            client.meta.events.register("before-send.s3", _on_before_send)
            _hooked_clients.add(id(client))


def _counted(counter: RequestCounter | None, fn: Callable, *args):
    _active.counter = counter
    try:
        return fn(*args)
    finally:
        _active.counter = None


def put_bytes(key: str, body: bytes, content_type: str = "application/octet-stream") -> None:
    try:
        get_s3_client().put_object(
            Bucket=settings.b2_bucket_name, Key=key, Body=body, ContentType=content_type
        )
    except (ClientError, BotoCoreError) as e:
        raise RuntimeError(f"B2 put_object failed for '{key}': {e}") from e


def put_json(key: str, payload: dict | list) -> None:
    put_bytes(key, json.dumps(payload, indent=2, default=str).encode(), "application/json")


def put_file(key: str, path: str) -> None:
    try:
        get_s3_client().upload_file(path, settings.b2_bucket_name, key)
    except (ClientError, BotoCoreError) as e:
        raise RuntimeError(f"B2 upload failed for '{key}': {e}") from e


def get_bytes(key: str) -> bytes | None:
    """Object body, or None when the key does not exist."""
    try:
        resp = get_s3_client().get_object(Bucket=settings.b2_bucket_name, Key=key)
        return resp["Body"].read()
    except ClientError as e:
        if e.response.get("Error", {}).get("Code", "") in ("404", "NoSuchKey"):
            return None
        raise RuntimeError(f"B2 get_object failed for '{key}': {e}") from e
    except BotoCoreError as e:
        raise RuntimeError(f"B2 get_object failed for '{key}': {e}") from e


def get_json(key: str) -> dict | list | None:
    body = get_bytes(key)
    return None if body is None else json.loads(body)


def put_many(
    items: Iterable[tuple[str, bytes, str]],
    concurrency: int = 32,
    on_done: Callable[[int], None] | None = None,
) -> int:
    """Upload (key, body, content_type) triples concurrently. Returns the count.

    `on_done(n)` is called after each finished upload (n = files so far); callers throttle it.

    Consumes `items` in batches so a 50,000-item corpus never sits in memory at once.
    """
    done = 0
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for batch in batched(items, 512):
            # Count in completion order: one slow PUT must not hold back the count of finished ones.
            for future in as_completed([pool.submit(put_bytes, *t) for t in batch]):
                future.result()
                done += 1
                if on_done:
                    on_done(done)
    invalidate_listing()
    return done


def get_many(
    keys: list[str],
    concurrency: int = 32,
    counter: RequestCounter | None = None,
    on_done: Callable[[int], None] | None = None,
) -> list[bytes]:
    """Download keys concurrently, one GET each, in input order.

    With a `counter`, every HTTP request those GETs send (retries included) is
    counted exactly. `on_done(n)` is called as results arrive, n = bodies so far.
    """
    if counter is not None:
        _ensure_hook()

    def fetch(key: str) -> bytes:
        body = _counted(counter, get_bytes, key)
        if body is None:
            raise RuntimeError(f"B2 object missing: '{key}'")
        return body

    bodies: list[bytes] = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for body in pool.map(fetch, keys):
            bodies.append(body)
            if on_done is not None:
                on_done(len(bodies))
    return bodies


def list_prefix(prefix: str) -> list[dict]:
    """Every object under `prefix`, uncached (fresh after the sample's own writes)."""
    return _fetch_all_objects(prefix)


def stored_bytes(prefix: str) -> int | None:
    """Total size under `prefix`, from the shared listing cache without blocking.

    None while no scan of the listing root has finished yet (the startup
    warm-up or the refresh this call starts will fill it). After a mutation it
    reports the last completed scan until the refresh lands.
    """
    root = settings.allowed_key_prefix
    if not prefix.startswith(root):  # outside the cached listing root: scan it directly
        return sum(o["Size"] for o in _fetch_all_objects(prefix))
    listing = listing_snapshot(root, _fetch_all_objects)
    if listing is None:
        return None
    return sum(o["Size"] for o in listing if o["Key"].startswith(prefix))


def list_child_prefixes(prefix: str) -> list[str]:
    """Immediate 'folder' names under `prefix` (Delimiter='/')."""
    client = get_s3_client()
    names: list[str] = []
    kwargs: dict = {"Bucket": settings.b2_bucket_name, "Prefix": prefix, "Delimiter": "/"}
    try:
        while True:
            resp = client.list_objects_v2(**kwargs)
            names += [p["Prefix"][len(prefix) :].rstrip("/") for p in resp.get("CommonPrefixes", [])]
            if not resp.get("IsTruncated"):
                return names
            kwargs["ContinuationToken"] = resp["NextContinuationToken"]
    except (ClientError, BotoCoreError) as e:
        raise RuntimeError(f"B2 list failed for '{prefix}': {e}") from e


def list_folders(prefix: str) -> tuple[str, list[str]]:
    """Child folder prefixes one level under `prefix`, confined to ALLOWED_KEY_PREFIX.

    Returns (effective prefix, full child prefixes). A root or parent-of-root
    prefix is narrowed to the allowed prefix; one outside it lists nothing.
    """
    scoped = _scoped_prefix(prefix)
    if scoped is None:
        return prefix, []
    return scoped, [f"{scoped}{name}/" for name in list_child_prefixes(scoped)]


def list_page(prefix: str, cursor: str | None, limit: int) -> tuple[list[dict], str | None]:
    """One page of objects under `prefix`; the cursor is S3's continuation token."""
    kwargs: dict = {"Bucket": settings.b2_bucket_name, "Prefix": prefix, "MaxKeys": limit}
    if cursor:
        kwargs["ContinuationToken"] = cursor
    try:
        resp = get_s3_client().list_objects_v2(**kwargs)
    except (ClientError, BotoCoreError) as e:
        raise RuntimeError(f"B2 list failed for '{prefix}': {e}") from e
    nxt = resp.get("NextContinuationToken") if resp.get("IsTruncated") else None
    return resp.get("Contents", []), nxt


def delete_prefix(prefix: str) -> int:
    """Delete every object under `prefix` (1000 keys per request). Returns the count.

    Refuses an empty or root-level prefix: callers pass one dataset's or one
    run's own prefix, never a shared parent.
    """
    root = settings.sample_root
    if not prefix or not prefix.startswith(root) or prefix.rstrip("/") == root.rstrip("/"):
        raise ValueError(f"refusing to delete outside one entity prefix: {prefix!r}")
    keys = [obj["Key"] for obj in list_prefix(prefix)]
    client = get_s3_client()
    for start in range(0, len(keys), 1000):
        batch = [{"Key": k} for k in keys[start : start + 1000]]
        try:
            _with_backoff(
                lambda b=batch: client.delete_objects(
                    Bucket=settings.b2_bucket_name, Delete={"Objects": b, "Quiet": True}
                )
            )
        except (ClientError, BotoCoreError) as e:
            raise RuntimeError(f"B2 delete_objects failed under '{prefix}': {e}") from e
    invalidate_listing()
    return len(keys)


_THROTTLED = {"SlowDown", "ServiceUnavailable", "503", "TooManyRequests"}


def _with_backoff(call: Callable, attempts: int = 6, first_delay: float = 2.0):
    """Retry a call B2 answered with a throttling error (e.g. SlowDown after a bulk run).

    botocore's own retries (3 attempts) cover short blips; after tens of
    thousands of small-file requests a bulk delete can need longer pauses.
    """
    delay = first_delay
    for attempt in range(attempts):
        try:
            return call()
        except ClientError as e:
            code = e.response.get("Error", {}).get("Code", "")
            if code not in _THROTTLED or attempt == attempts - 1:
                raise
            time.sleep(delay)
            delay *= 2
    return None
