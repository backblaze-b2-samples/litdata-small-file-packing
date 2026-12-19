import builtins
import json

import httpx
import pytest

from app.repo import b2_client, bridgedata
from scripts import litpack
from tests.bridge_fixture import install_rlds_catalog, patch_placeholder, pinned_step_shard


@pytest.fixture
def example(monkeypatch, tmp_path):
    source = tmp_path / "fixture.tfrecord"
    pin = pinned_step_shard(source)
    cache = tmp_path / "cache"
    patch_placeholder(monkeypatch)
    monkeypatch.setattr(bridgedata, "load_shard_catalog", lambda: (pin,))

    def forbidden(*args, **kwargs):
        pytest.fail("Local example commands must not load environment files or initialize B2")

    monkeypatch.setattr(litpack, "load_dotenv", forbidden)
    monkeypatch.setattr(b2_client, "get_s3_client", forbidden)
    return source, pin, cache


@pytest.mark.parametrize("fault", [None, "size", "digest"])
def test_fetch_shard_verifies_before_publication(example, monkeypatch, capsys, fault):
    source, pin, cache = example
    destination = cache / f"{pin.sha256}.tfrecord"
    body = source.read_bytes()
    requests = []

    def respond(request):
        requests.append(request)
        assert request.method == "GET"
        assert str(request.url) == bridgedata.RLDS_BASE_URL + pin.name
        assert "range" not in request.headers
        assert not destination.exists()
        content = {"size": body[:-1], "digest": body[:-1] + bytes([body[-1] ^ 1])}.get(fault, body)
        return httpx.Response(200, content=content)

    download = bridgedata.download_shard
    monkeypatch.setattr(bridgedata, "download_shard", lambda shard: download(
        shard, cache_dir=cache, transport=httpx.MockTransport(respond),
    ))

    assert "fetch-shard" in litpack.build_parser().format_help(), "Missing fetch-shard command"
    assert litpack.main(["fetch-shard"]) == (1 if fault else 0)
    assert len(requests) == 1
    output = capsys.readouterr()
    if fault:
        assert not list(cache.iterdir())
        assert ("size" if fault == "size" else "SHA-256") in output.err
    else:
        assert output.out.strip() == str(destination)
        assert destination.read_bytes() == body


def test_inspect_shard_is_local_read_only(example, monkeypatch, capsys):
    source, pin, cache = example
    cache.mkdir()
    destination = cache / f"{pin.sha256}.tfrecord"
    body = source.read_bytes()
    destination.write_bytes(body)
    monkeypatch.setattr(bridgedata, "CACHE_DIR", cache)
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        fromlist = args[2] if len(args) > 2 else kwargs.get("fromlist")
        assert not name.startswith(("app.config", "app.repo.b2"))
        assert not (name == "app.repo" and any(item.startswith("b2") for item in fromlist or ()))
        return original_import(name, *args, **kwargs)

    def forbid_download(*args, **kwargs):
        pytest.fail("Local inspection must not invoke the downloader")

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    monkeypatch.setattr(bridgedata, "download_shard", forbid_download)

    assert "inspect-shard" in litpack.build_parser().format_help(), "Missing inspect-shard command"
    assert litpack.main(["inspect-shard", "--row", "1"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["episodes"] == 2
    assert report["steps"] == 4
    assert report["instructions"] == ["fold the cloth", "pick up the café cup"]
    assert report["camera_views"] == {"0": 4, "1": 2, "2": 2, "3": 1}
    assert report["placeholder_views_omitted"] == 7
    assert report["sample_step"]["state"] == pytest.approx([0.1, 1, 2, 3, 4, 5, 6])
    assert report["sample_step"]["action"] == [0, 1, 2, 3, 4, 5, 1]

    damaged = body[:-1] + bytes([body[-1] ^ 1])
    destination.write_bytes(damaged)
    assert litpack.main(["inspect-shard", str(destination)]) == 1
    assert "SHA-256" in capsys.readouterr().err
    assert destination.read_bytes() == damaged


def test_browser_fixture_serves_shards_through_downloader(monkeypatch, tmp_path):
    pins = install_rlds_catalog(monkeypatch, tmp_path, shard_count=1, serve_over_http=True)
    (pin,) = pins
    destination = tmp_path / f"{pin.sha256}.tfrecord"
    assert not destination.exists()
    assert bridgedata.download_shard(pin) == destination
    assert destination.stat().st_size == pin.size_bytes

    monkeypatch.setattr(bridgedata, "RLDS_BASE_URL", "https://unexpected.example/")
    with pytest.raises(AssertionError, match="Unexpected BridgeData fixture request"):
        bridgedata.download_shard(pin, force_fresh=True)
