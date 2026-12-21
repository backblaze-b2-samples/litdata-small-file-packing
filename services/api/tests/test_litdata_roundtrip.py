"""BridgeData roundtrips through real LitData chunks, including spawned loader workers."""

import json
import os

import pytest
from litdata import StreamingDataLoader

from app.service import streaming
from tests.litdata_worker_probe import TransportProbeDataset

ITEMS = 4


@pytest.fixture
def packed(packed_bridge, tmp_path):
    fixture = packed_bridge
    out = tmp_path / "optimized"
    out.mkdir()
    prefix = fixture.index_key.removesuffix("index.json")
    for obj in fixture.bucket.list_prefix(prefix):
        key = obj["Key"]
        (out / key.removeprefix(prefix)).write_bytes(fixture.bucket.objects[key])
    return {"out": out, "manifest": fixture.manifest, "root": tmp_path}


def _open(packed, name, **kw):
    return streaming.BridgeStreamingDataset(
        input_dir=str(packed["out"]), cache_dir=str(packed["root"] / name), **kw
    )


def test_bridge_pack_emits_allowed_index_and_streams_original_jpeg(packed_bridge, tmp_path):
    fixture = packed_bridge
    body = fixture.bucket.objects[fixture.index_key]
    path = tmp_path / "index.json"
    path.write_bytes(body)
    expected_formats = (
        ["bytes"] * 4 + ["int", "str", "int", "str", "int", "str"] + ["int"] * 3 + ["float"] * 14 + ["str"] * 2
    )
    assert json.loads(body)["config"]["data_format"] == expected_formats
    assert streaming.validate_index(path)["config"]["data_format"] == expected_formats

    ds = streaming.open_dataset(fixture.dataset, 1, tmp_path / "read", keep_snapshot=True)
    assert fixture.requests == [("GET", fixture.index_key)]
    fixture.bucket.put_json(fixture.index_key, {"config": {"data_format": ["pickle"]}})
    entry = fixture.manifest[-1]
    item = ds[0]
    assert item["image_0"] == fixture.bucket.objects[entry["cameras"][0]["key"]]
    assert item["index"] == entry["index"]
    assert item["sha256"] == entry["checksum"]
    assert fixture.requests.count(("GET", fixture.index_key)) == 1


def test_bridge_reader_cannot_replace_a_missing_validated_index(packed_bridge, tmp_path):
    fixture = packed_bridge
    ds = streaming.open_dataset(fixture.dataset, 1, tmp_path / "read", keep_snapshot=True)
    next((tmp_path / "read").rglob("index.json")).unlink()
    with pytest.raises(RuntimeError, match="validated LitData index"):
        ds[0]
    assert fixture.requests == [("GET", fixture.index_key)]


def test_random_access_returns_item_with_matching_checksum(packed):
    ds = _open(packed, "ra")
    assert len(ds) == ITEMS
    by_index = {e["index"]: e for e in packed["manifest"]}
    for i in (0, ITEMS // 2, ITEMS - 1):
        item = ds[i]
        assert item["checksum_ok"]
        assert item["sha256"] == by_index[item["index"]]["checksum"]
        assert bytes(item["image_0"][:2]) == b"\xff\xd8"
    # Positions and stored frame indices can differ.
    assert sorted(ds[i]["index"] for i in range(ITEMS)) == list(range(ITEMS))


@pytest.mark.parametrize("packed_bridge", ["workers"], indirect=True)
def test_two_worker_epoch_reads_every_item_exactly_once(packed):
    ds = _open(packed, "epoch", shuffle=True, digest_only=True)
    pairs = []
    for batch in streaming.make_loader(ds, batch_size=2, num_workers=2):
        pairs += list(zip(batch["index"].tolist(), batch["sha256"], batch["checksum_ok"].tolist(), strict=True))
    result = streaming.check_exactly_once(pairs, packed["manifest"])
    assert result.passed, result
    assert result.yielded == result.unique == ITEMS


@pytest.mark.parametrize("packed_bridge", ["workers"], indirect=True)
def test_obstore_is_off_inside_spawned_dataloader_workers(packed):
    """Each `StreamingDataLoader` worker (spawn context) reads with obstore off.

    A fresh spawn interpreter starts with obstore usable (see the control in
    test_litdata_storage); the worker turns it off only because unpickling the
    dataset imports the module that forces the boto3 transport."""
    ds = TransportProbeDataset(input_dir=str(packed["out"]), cache_dir=str(packed["root"] / "workers"), digest_only=True)
    loader = StreamingDataLoader(ds, batch_size=2, num_workers=2, multiprocessing_context="spawn")
    flags, pids = [], set()
    for batch in loader:
        flags += batch["obstore_usable"].tolist()
        pids |= set(batch["worker_pid"].tolist())
    assert len(flags) == ITEMS
    assert not any(flags)
    assert len(pids) == 2 and os.getpid() not in pids


def test_exactly_once_detects_duplicates_and_bad_checksums(packed):
    m = packed["manifest"]
    pairs = [(e["index"], e["checksum"], True) for e in m]
    assert not streaming.check_exactly_once([*pairs, pairs[0]], m).passed
    bad = [(pairs[0][0], "0" * 64, True), *pairs[1:]]
    assert streaming.check_exactly_once(bad, m).checksum_mismatches == 1


def test_rlds_step_roundtrip_preserves_float32_bits_and_canonical_json(staged_rlds, monkeypatch, tmp_path):
    from struct import pack

    from app.config import settings
    from app.repo import rlds
    from app.service import packing, records
    from tests.fake_b2 import FakeBucket, install_litdata_bucket

    monkeypatch.setattr(settings, "b2_bucket_name", "fixture-bucket")
    bucket = FakeBucket().install(monkeypatch)
    install_litdata_bucket(bucket, monkeypatch)
    fixture = staged_rlds
    entry = fixture.manifest[0]
    assert "checksum" in entry, "RLDS staging must record an aggregate step checksum"
    uploaded: list[tuple[int, int]] = []
    info = packing.optimize_version("rlds-sample", 1, fixture.manifest, staging=fixture.staging,
                                    chunk_bytes="4MB", num_workers=1, on_upload=lambda n, total: uploaded.append((n, total)))
    # Each chunk upload is reported, so the last stage of a pack visibly advances.
    assert uploaded == [(n, info["chunk_count"]) for n in range(1, info["chunk_count"] + 1)]
    index = bucket.get_json(records.index_key("rlds-sample", 1))
    formats = index["config"]["types"]
    assert set(formats.values()) == {"bytes", "int", "str", "float"}
    assert "step_json" not in formats
    dataset = streaming.open_dataset("rlds-sample", 1, tmp_path / "read")
    source_steps = [step for episode in rlds.iter_shard(fixture.path) for step in episode.steps]
    for position, (entry, source) in enumerate(zip(fixture.manifest, source_steps, strict=True)):
        item = dataset[position]
        assert pack("<7f", *item["state"]) == pack("<7f", *source.state)
        assert pack("<7f", *item["action"]) == pack("<7f", *source.action)
        assert item["step_json"] == (fixture.staging / entry["step_json"]["key"]).read_bytes()
        assert item["checksum_ok"] and item["sha256"] == entry["checksum"]
        images = {camera["slot"]: (fixture.staging / camera["key"]).read_bytes() for camera in entry["cameras"]}
        assert [item[f"image_{slot}"] for slot in range(4)] == [images.get(slot, b"") for slot in range(4)]
