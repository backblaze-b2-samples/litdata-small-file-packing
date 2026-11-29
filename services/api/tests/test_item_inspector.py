"""Item inspector on real LitData chunks: `explorer.get_item` and its route report both numbers.

The dataset is packed locally with its inputs in reverse order, so position p
deterministically holds item index ITEMS - 1 - p. That is the same position vs
index split `optimize`'s shared work queue produces on B2, made reproducible.
Only the B2 reads around LitData (dataset record, index.json, raw manifest)
are replaced with local equivalents; StreamingDataset itself reads real chunks.
"""

import functools
import json

import pytest
from litdata import optimize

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
