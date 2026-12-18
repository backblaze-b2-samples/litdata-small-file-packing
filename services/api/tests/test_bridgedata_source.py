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


@pytest.mark.parametrize("statuses, success, delays", [([429, 503], True, [0.25, 0.5]), ([503] * 4, False, [0.25, 0.5, 1.0])])
def test_retry_policy(tmp_path, monkeypatch, statuses, success, delays):
    from app.repo import bridgedata

    fixture = BridgeFixture(tmp_path / "digest")
    path = next(iter(fixture.frames))
    fixture.statuses[path] = statuses.copy()
    sleeps = []
    async def sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr(bridgedata.asyncio, "sleep", sleep)
    with bridgedata.BridgeDataSource(transport=fixture.transport, manifest_path=fixture.manifest_path) as source:
        frame = source.select().episodes[0].frames[0]
        if success:
            assert source.download(frame) == fixture.frames[path]
        else:
            with pytest.raises(bridgedata.BridgeDataError, match=r"^BridgeData"):
                source.download(frame)
    assert sleeps == delays
    assert fixture.statuses[path] == []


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
