import random
from types import SimpleNamespace

import httpx
import pytest

from tests.bridge_fixture import BASE_URL, EPISODE, OTHER_EPISODE, BridgeFixture, listing


def test_selection_orders_episodes_and_frames_and_ignores_non_child_links(tmp_path):
    from app.repo.bridgedata import BridgeDataSource
    from app.types.bridgedata import DEFAULT_SELECTION

    fixture = BridgeFixture(tmp_path / "digest", sizes=(12, 2))
    with BridgeDataSource(transport=fixture.transport, manifest_path=fixture.manifest_path) as source:
        selected = source.select()
        assert str(DEFAULT_SELECTION) == "datacol2_robot_desk/fold_cloth/25..30"
        assert [e.path for e in selected.episodes] == [EPISODE, OTHER_EPISODE]
        assert [f.step for f in selected.episodes[0].frames] == list(range(12))
        assert selected.frame_count == 14
        budget = source.select(selection=None, frame_budget=13)
        assert budget.frame_count == 12 and budget.next_episode_frames == 2
        assert budget.episodes == selected.episodes[:1]
        assert source.select(frame_budget=12).next_episode_frames == 0
        assert source.language(selected.episodes[0]) == "fold the cloth"
    assert all(r.headers["user-agent"] == "litdata-small-file-packing-sample/1.0" for r in fixture.requests)
    assert all(not {"authorization", "cookie"} & set(r.headers) for r in fixture.requests)


@pytest.mark.parametrize("case", ["redirect", "magic", "type", "large_frame", "large_index"])
def test_rejects_unsafe_responses(tmp_path, case):
    from app.repo import bridgedata

    fixture = BridgeFixture(tmp_path / "digest")
    target = next(iter(fixture.frames))

    def respond(request):
        path = str(request.url).removeprefix(BASE_URL)
        if case == "large_index" and path.endswith("fold_cloth/"):
            return httpx.Response(200, content=listing("25/") + b"x" * 4096, headers={"Content-Type": "text/html"})
        if path != target:
            return fixture.respond(request)
        if case == "redirect":
            return httpx.Response(302, headers={"Location": f"{BASE_URL}{target}?private"})
        return httpx.Response(
            200, headers={"Content-Type": "text/plain" if case == "type" else "image/jpeg"},
            content=(b"<html>private" if case == "magic" else fixture.frames[target]),
        )

    with bridgedata.BridgeDataSource(
        transport=httpx.MockTransport(respond), manifest_path=fixture.manifest_path,
        max_index_bytes=4096, max_frame_bytes=100 if case == "large_frame" else 1024,
    ) as source, pytest.raises(bridgedata.BridgeDataError, match=r"^BridgeData"):
        selected = source.select()
        source.download(selected.episodes[0].frames[0])


@pytest.fixture
def retry_source(tmp_path, monkeypatch):
    from app.repo import bridgedata
    from app.types.bridgedata import BridgeFrame

    fixture = BridgeFixture(tmp_path / "digest")
    frame = BridgeFrame(next(iter(fixture.frames)), 0)
    now = 0.0
    sleeps = []
    calls = []

    async def sleep(delay):
        nonlocal now
        sleeps.append(delay)
        now += delay

    monkeypatch.setattr(bridgedata.asyncio, "sleep", sleep)
    monkeypatch.setattr(bridgedata, "time", SimpleNamespace(monotonic=lambda: now))

    def make_source(responses, **options):
        steps = iter(responses)

        def respond(request):
            calls.append(request)
            step = next(steps)
            if isinstance(step, Exception):
                raise step
            if step == 200:
                return fixture.respond(request)
            status, headers = step
            return httpx.Response(status, headers=headers, content=b"private upstream text")

        return bridgedata.BridgeDataSource(
            transport=httpx.MockTransport(respond), manifest_path=fixture.manifest_path, **options,
        )

    return make_source, frame, fixture.frames[frame.path], sleeps, calls


def test_retry_after_seconds_are_honored_and_capped(retry_source):
    make_source, frame, jpeg, sleeps, calls = retry_source
    responses = [(429, {"Retry-After": "12"}), (503, {"Retry-After": "300"}), (429, {"Retry-After": "0"}), 200]
    with make_source(responses) as source:
        assert source.download(frame) == jpeg
    assert sleeps == [12, 120, 0]
    assert len(calls) == 4


@pytest.mark.parametrize("fraction", [0.1, 0.9])
def test_seven_throttled_responses_use_full_jitter_then_succeed(retry_source, monkeypatch, fraction):
    make_source, frame, jpeg, sleeps, calls = retry_source
    ranges = []

    def uniform(low, high):
        ranges.append((low, high))
        return low + (high - low) * fraction

    monkeypatch.setattr(random, "uniform", uniform)
    # Both missing and invalid Retry-After values use full jitter.
    responses = [(429, {}), (503, {"Retry-After": "invalid"})] * 3
    responses.extend([(429, {}), 200])
    with make_source(responses) as source:
        assert source.download(frame) == jpeg
    limits = [2, 4, 8, 16, 32, 60, 60]
    assert ranges == [(0, limit) for limit in limits]
    assert sleeps == pytest.approx([limit * fraction for limit in limits])
    assert len(calls) == 8


@pytest.mark.parametrize("status", [429, 503])
def test_eighth_throttled_response_fails_with_opaque_rate_limit_message(retry_source, status):
    from app.repo.bridgedata import BridgeDataError

    make_source, frame, _, sleeps, calls = retry_source
    with make_source([(status, {})] * 8) as source, pytest.raises(BridgeDataError) as error:
        source.download(frame)
    assert str(error.value) == "BridgeData is rate limiting requests; try again later"
    assert len(calls) == 8
    assert len(sleeps) == 7


def test_retry_deadline_stops_before_unusable_wait(retry_source):
    from app.repo.bridgedata import BridgeDataError

    make_source, frame, _, sleeps, calls = retry_source
    responses = [(429, {"Retry-After": "2"}), (503, {"Retry-After": "3"})] + [(429, {})] * 6
    with make_source(responses, total_seconds=4) as source, pytest.raises(BridgeDataError, match="timed out"):
        source.download(frame)
    assert sleeps == [2]
    assert len(calls) == 2


def test_transport_errors_share_the_attempt_budget(retry_source):
    from app.repo.bridgedata import BridgeDataError

    make_source, frame, _, sleeps, calls = retry_source
    responses = [(429, {"Retry-After": "0"}), httpx.ReadError("private transport text")] * 4
    with make_source(responses) as source, pytest.raises(BridgeDataError) as error:
        source.download(frame)
    assert str(error.value) == "BridgeData request failed or timed out"
    assert len(calls) == 8
    assert len(sleeps) == 7


def test_nonretryable_status_is_refused_without_waiting(retry_source):
    from app.repo.bridgedata import BridgeDataError

    make_source, frame, _, sleeps, calls = retry_source
    with make_source([(404, {"Retry-After": "8"})]) as source, pytest.raises(BridgeDataError) as error:
        source.download(frame)
    assert str(error.value) == "BridgeData request was refused"
    assert len(calls) == 1
    assert sleeps == []


def test_pinned_default_manifest_rejects_mismatched_and_missing_frames(tmp_path):
    from app.repo import bridgedata

    fixture = BridgeFixture(tmp_path / "digest")
    manifest = fixture.manifest_path.read_text()
    lines = manifest.splitlines(keepends=True)
    fixture.manifest_path.write_text("0" * 64 + lines[0][64:] + "".join(lines[2:]))
    with bridgedata.BridgeDataSource(transport=fixture.transport, manifest_path=fixture.manifest_path) as source:
        first, second, *_ = source.select().episodes[0].frames
        for frame in (first, second):
            with pytest.raises(bridgedata.BridgeDataError, match="SHA-256"):
                source.download(frame)


def test_expired_session_makes_no_upstream_request(tmp_path):
    from app.repo import bridgedata

    fixture = BridgeFixture(tmp_path / "digest")
    with bridgedata.BridgeDataSource(
        transport=fixture.transport, manifest_path=fixture.manifest_path, total_seconds=0,
    ) as source, pytest.raises(bridgedata.BridgeDataError, match="timed out"):
        source.select()
    assert fixture.requests == []


def test_unbudgeted_default_requires_every_pinned_frame_in_discovery(tmp_path):
    from app.repo import bridgedata

    fixture = BridgeFixture(tmp_path / "digest")
    fixture.pages[f"{EPISODE}/images0/"] = listing("im_0.jpg", "im_2.jpg")
    with bridgedata.BridgeDataSource(
        transport=fixture.transport, manifest_path=fixture.manifest_path,
    ) as source, pytest.raises(bridgedata.BridgeDataError, match="SHA-256"):
        source.select()


def test_download_batch_caps_parallel_http_requests(tmp_path):
    import asyncio
    from itertools import batched

    from app.repo import bridgedata

    fixture = BridgeFixture(tmp_path / "digest", sizes=(8, 2))
    active = highest = 0
    rendezvous = asyncio.Event()

    async def respond(request):
        nonlocal active, highest
        if str(request.url).endswith(".jpg"):
            active += 1
            highest = max(highest, active)
            if active >= 4:
                rendezvous.set()
            await asyncio.wait_for(rendezvous.wait(), 1)
            active -= 1
        return fixture.respond(request)

    with bridgedata.BridgeDataSource(
        transport=httpx.MockTransport(respond), manifest_path=fixture.manifest_path,
    ) as source:
        frames = source.select().episodes[0].frames
        with pytest.raises(ValueError, match="concurrency"):
            source.download_batch(frames)
        for batch in batched(frames, 4):
            assert source.download_batch(batch) == [fixture.frames[f.path] for f in batch]
    assert highest == 4
