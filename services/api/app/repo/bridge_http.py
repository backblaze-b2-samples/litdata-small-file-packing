"""Shared HTTP limits and retry policy for BridgeData release sources."""

import asyncio
import random
import re
import threading
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

import httpx

USER_AGENT = "litdata-small-file-packing-sample/1.0"
CONCURRENCY = 4
MAX_ATTEMPTS = 8
_IN_FLIGHT = threading.BoundedSemaphore(CONCURRENCY)
_REQUEST_FAILED = "BridgeData request failed or timed out"


class BridgeDataError(RuntimeError):
    """A source failure that is safe to expose in a job status."""


@asynccontextmanager
async def _request_slot() -> AsyncIterator[None]:
    while not _IN_FLIGHT.acquire(blocking=False):
        await asyncio.sleep(0.01)
    try:
        yield
    finally:
        _IN_FLIGHT.release()


def _retry_delay(retry_after: str | None, attempt: int) -> float:
    seconds = (retry_after or "").strip()
    if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", seconds):
        return min(float(seconds), 120.0)
    return random.uniform(0, min(2 * 2**attempt, 60))


async def retry_request[T](
    request: Callable[[], Awaitable[tuple[T | None, str | None]]],
    remaining: Callable[[], float],
) -> T:
    try:
        async with asyncio.timeout(remaining()):
            for attempt in range(MAX_ATTEMPTS):
                if remaining() <= 0:
                    raise TimeoutError
                try:
                    result, retry_after = await request()
                except (httpx.TransportError, TimeoutError):
                    failure, retry_after = _REQUEST_FAILED, None
                else:
                    if result is not None:
                        return result
                    failure = "BridgeData is rate limiting requests; try again later"
                if attempt + 1 == MAX_ATTEMPTS:
                    raise BridgeDataError(failure) from None
                delay = _retry_delay(retry_after, attempt)
                if delay >= remaining():
                    raise TimeoutError
                await asyncio.sleep(delay)
    except TimeoutError:
        raise BridgeDataError(_REQUEST_FAILED) from None
    raise BridgeDataError(_REQUEST_FAILED)


async def read_archive[T](
    client: httpx.AsyncClient,
    url: str,
    consume: Callable[[httpx.Response], Awaitable[T]],
    *,
    attempt_seconds: float | None = None,
) -> tuple[T | None, str | None]:
    # Construct the request directly so archive cookies are never sent back.
    request = httpx.Request("GET", url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "identity"})
    async with asyncio.timeout(attempt_seconds), _request_slot():
        response = await client.send(request, stream=True)
        try:
            if response.status_code in (429, 503):
                return None, response.headers.get("retry-after")
            if response.status_code != 200:
                raise BridgeDataError("BridgeData request was refused")
            if response.headers.get("content-encoding", "identity").lower() != "identity":
                raise BridgeDataError("BridgeData returned an unexpected transfer encoding")
            return await consume(response), None
        finally:
            await response.aclose()
