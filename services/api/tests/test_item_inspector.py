"""BridgeData inspector on real LitData chunks."""

from base64 import b64decode
from hashlib import sha256
from io import BytesIO

import pytest
from PIL import Image

from app.service import explorer, streaming
from app.types.runs import DeviceInfo


async def test_item_route_rejects_out_of_range(packed_bridge, client):
    for bad in (len(packed_bridge.manifest), -1):
        response = await client.get(f"/datasets/{packed_bridge.dataset}/versions/1/items/{bad}")
        assert response.status_code == 400
        assert "position" in response.json()["detail"]


async def test_run_device_reports_pick_device(client, monkeypatch):
    import torch

    from app.service import model

    monkeypatch.setattr(model, "pick_device", lambda: torch.device("mps"))
    r = await client.get("/runs/device")
    assert r.status_code == 200, r.text
    assert DeviceInfo.model_validate(r.json()).device == "mps"


async def test_bridge_inspector_shows_frame_provenance_and_relative_uris(packed_bridge, client):
    fixture = packed_bridge
    response = await client.get(f"/datasets/{fixture.dataset}/versions/1/items/0")
    assert response.status_code == 200, response.text
    body = response.json()
    entry = fixture.manifest[-1]
    original = fixture.frames[entry["upstream_path"]]
    assert (body["position"], body["index"]) == (0, entry["index"])
    assert (body["episode"], body["step"], body["task"]) == (entry["episode"], entry["step"], entry["task"])
    assert body["sha256"] == body["manifest_sha256"] == sha256(original).hexdigest()
    assert body["checksum_ok"]
    assert body["source_url"] == "https://rail-berkeley.github.io/bridgedata/"
    assert body["license_url"] == "https://creativecommons.org/licenses/by/4.0/"
    assert body["raw_uri"] == "raw/" + entry["upstream_path"]
    assert body["packed_uri"] == "v1/" + body["chunk_filename"]
    assert "fixture-bucket" not in response.text and "private-run" not in response.text
    with Image.open(BytesIO(original)) as jpeg, Image.open(BytesIO(b64decode(body["frame_png_base64"]))) as png:
        assert png.format == "PNG"
        assert png.size == jpeg.size
        assert png.tobytes() == jpeg.convert("RGB").tobytes()


def test_bridge_preview_rejects_oversized_dimensions_before_decoding(packed_bridge, monkeypatch):
    item = dict(packed_bridge.manifest[0], image=next(iter(packed_bridge.frames.values())), checksum_ok=True)
    monkeypatch.setattr(streaming, "read_item", lambda *_: item)
    monkeypatch.setattr(Image.Image, "load", lambda *_: pytest.fail("oversized frame was decoded"))
    monkeypatch.setattr(streaming, "MAX_FRAME_DIMENSION", 1)
    with pytest.raises(RuntimeError, match="frame dimensions"):
        explorer.get_item(packed_bridge.dataset, 1, 0)
