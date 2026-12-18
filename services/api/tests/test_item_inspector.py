"""Item inspector on real LitData chunks: `explorer.get_item` and its route report both numbers.

The dataset is packed locally with its inputs in reverse order, so position p
deterministically holds item index ITEMS - 1 - p. That is the same position vs
index split `optimize`'s shared work queue produces on B2, made reproducible.
Only the B2 reads around LitData (dataset record, index.json, raw manifest)
are replaced with local equivalents; StreamingDataset itself reads real chunks.
"""

import functools
import json
from base64 import b64decode
from hashlib import sha256
from io import BytesIO

import pytest
from litdata import optimize
from PIL import Image

from app.service import explorer, packing, records, streaming
from app.service.sensors import generate_item
from app.types.runs import DeviceInfo

ITEMS = 24
DATASET = "inspect-fixture"


@pytest.fixture(scope="module")
def reversed_pack(tmp_path_factory):
    root = tmp_path_factory.mktemp("inspect")
    staging, out = root / "staging", root / "optimized"
    manifest = []
    for i in range(ITEMS):
        item = generate_item(5, i)
        keys = [f"raw/r01/s001/{i:07d}.{ext}" for ext in ("png", "npy", "json")]
        for key, body in zip(keys, item.files(), strict=True):
            (staging / key).parent.mkdir(parents=True, exist_ok=True)
            (staging / key).write_bytes(body)
        manifest.append({"index": i, "keys": keys, "label": item.label, "sha256": item.sha256})
    optimize(
        fn=functools.partial(packing.pack_item, source="local", staging_dir=str(staging)),
        inputs=list(reversed(manifest)), output_dir=str(out), chunk_bytes="64KB",
        num_workers=1, reorder_files=False, start_method="spawn", verbose=False,
    )
    return {"out": out, "root": root, "manifest": manifest}


@pytest.fixture
def local_inspector(reversed_pack, monkeypatch):
    out, root = reversed_pack["out"], reversed_pack["root"]
    chunks = tuple(
        (c["filename"], int(c["chunk_size"])) for c in json.loads((out / "index.json").read_text())["chunks"]
    )
    monkeypatch.setattr(
        streaming, "open_dataset",
        lambda dataset_id, version_no, cache_dir, **kw: streaming.SensorStreamingDataset(
            input_dir=str(out), cache_dir=str(root / "cache"), **kw
        ),
    )
    monkeypatch.setattr(explorer, "require_record", lambda _id: {"versions": [{"version": 1, "status": "succeeded"}]})
    monkeypatch.setattr(explorer, "_index_chunks", lambda _id, _v: chunks)
    monkeypatch.setattr(records, "read_manifest", lambda _id: reversed_pack["manifest"])
    streaming.forget_dataset(DATASET)
    yield chunks
    streaming.forget_dataset(DATASET)


def test_get_item_reports_position_and_stored_index(local_inspector, reversed_pack):
    by_index = {e["index"]: e for e in reversed_pack["manifest"]}
    first_chunk, first_count = local_inspector[0]
    for position in (0, 5, ITEMS - 1):
        view = explorer.get_item(DATASET, 1, position)
        assert view.position == position
        assert view.index == ITEMS - 1 - position
        assert view.index != view.position
        assert view.checksum_ok
        assert view.sha256 == view.manifest_sha256 == by_index[view.index]["sha256"]
    assert explorer.get_item(DATASET, 1, 0).chunk_filename == first_chunk
    assert first_count < ITEMS, "fixture should span more than one chunk"
    assert explorer.get_item(DATASET, 1, ITEMS - 1).chunk_filename == local_inspector[-1][0]


async def test_item_route_returns_both_numbers_and_rejects_out_of_range(local_inspector, client):
    r = await client.get(f"/datasets/{DATASET}/versions/1/items/3")
    assert r.status_code == 200, r.text
    body = r.json()
    assert (body["position"], body["index"]) == (3, ITEMS - 4)
    assert body["checksum_ok"] is True and body["sha256"] == body["manifest_sha256"]

    for bad in (ITEMS, ITEMS + 100, -1):
        r = await client.get(f"/datasets/{DATASET}/versions/1/items/{bad}")
        assert r.status_code == 400, (bad, r.text)
        assert "position" in r.json()["detail"]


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
    monkeypatch.setattr(explorer, "MAX_FRAME_DIMENSION", 1, raising=False)
    with pytest.raises(RuntimeError, match="preview dimensions"):
        explorer.get_item(packed_bridge.dataset, 1, 0)
