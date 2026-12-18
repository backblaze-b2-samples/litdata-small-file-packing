"""Real LitData on a local directory: optimize -> random access -> 2-worker epoch -> training.

Same functions the B2 path runs (`pack_item`, `SensorStreamingDataset`,
`check_exactly_once`, `train`); only the storage location is local so the
suite stays hermetic. The B2 version of this flow is live_tests/test_litdata_b2.py.
"""

import functools
import json
import os

import pytest
import torch
from litdata import StreamingDataLoader, optimize

from app.service import packing, streaming, training
from app.service.model import load_checkpoint, parameter_count
from app.service.sensors import generate_item
from tests.litdata_worker_probe import TransportProbeDataset

ITEMS = 240


@pytest.fixture(scope="module")
def packed(tmp_path_factory):
    root = tmp_path_factory.mktemp("litdata")
    staging, out = root / "staging", root / "optimized"
    manifest = []
    for i in range(ITEMS):
        item = generate_item(3, i)
        keys = [f"raw/r01/s001/{i:07d}.{ext}" for ext in ("png", "npy", "json")]
        for key, body in zip(keys, item.files(), strict=True):
            (staging / key).parent.mkdir(parents=True, exist_ok=True)
            (staging / key).write_bytes(body)
        manifest.append({"index": i, "keys": keys, "label": item.label, "sha256": item.sha256})
    optimize(
        fn=functools.partial(packing.pack_item, source="local", staging_dir=str(staging)),
        inputs=manifest, output_dir=str(out), chunk_bytes="256KB",
        num_workers=2, reorder_files=False, start_method="spawn", verbose=False,
    )
    return {"out": out, "manifest": manifest, "root": root}


def _open(packed, name, **kw):
    return streaming.SensorStreamingDataset(
        input_dir=str(packed["out"]), cache_dir=str(packed["root"] / name), **kw
    )


def test_optimize_writes_chunks_and_index(packed):
    files = sorted(p.name for p in packed["out"].iterdir())
    assert "index.json" in files
    assert sum(f.startswith("chunk-") for f in files) >= 2


def test_bridge_pack_emits_allowed_index_and_streams_original_jpeg(packed_bridge, tmp_path):
    fixture = packed_bridge
    body = fixture.bucket.objects[fixture.index_key]
    path = tmp_path / "index.json"
    path.write_bytes(body)
    expected_formats = ["bytes", "int", "str", "str", "int", "str", "str", "int", "str"]
    assert json.loads(body)["config"]["data_format"] == expected_formats
    assert streaming.validate_index(path)["config"]["data_format"] == expected_formats

    ds = streaming.open_dataset(fixture.dataset, 1, tmp_path / "read", raw=True)
    assert fixture.requests == [("GET", fixture.index_key)]
    fixture.bucket.put_json(fixture.index_key, {"config": {"data_format": ["pickle"]}})
    entry = fixture.manifest[-1]
    item = ds[0]
    assert item["image"] == fixture.frames[entry["upstream_path"]]
    assert item["index"] == entry["index"]
    assert item["sha256"] == entry["sha256"]
    assert fixture.requests.count(("GET", fixture.index_key)) == 1


def test_bridge_reader_cannot_replace_a_missing_validated_index(packed_bridge, tmp_path):
    fixture = packed_bridge
    ds = streaming.open_dataset(fixture.dataset, 1, tmp_path / "read", raw=True)
    next((tmp_path / "read").rglob("index.json")).unlink()
    with pytest.raises(RuntimeError, match="validated LitData index"):
        ds[0]
    assert fixture.requests == [("GET", fixture.index_key)]


def test_random_access_returns_item_with_matching_checksum(packed):
    ds = _open(packed, "ra", raw=True)
    assert len(ds) == ITEMS
    by_index = {e["index"]: e for e in packed["manifest"]}
    for i in (0, 17, ITEMS - 1):
        item = ds[i]
        assert item["checksum_ok"]
        assert item["sha256"] == by_index[item["index"]]["sha256"]
        assert item["frame_png"].startswith(b"\x89PNG")
    # Positions are LitData's; each one holds exactly one generated item. With
    # optimize's shared work queue the two numberings need not match.
    assert sorted(ds[i]["index"] for i in range(ITEMS)) == list(range(ITEMS))


def test_two_worker_epoch_reads_every_item_exactly_once(packed):
    ds = _open(packed, "epoch", shuffle=True)
    pairs = []
    for batch in streaming.make_loader(ds, batch_size=32, num_workers=2):
        pairs += list(zip(batch["index"].tolist(), batch["sha256"], batch["checksum_ok"].tolist(), strict=True))
    result = streaming.check_exactly_once(pairs, packed["manifest"])
    assert result.passed, result
    assert result.yielded == result.unique == ITEMS


def test_obstore_is_off_inside_spawned_dataloader_workers(packed):
    """Each `StreamingDataLoader` worker (spawn context) reads with obstore off.

    A fresh spawn interpreter starts with obstore usable (see the control in
    test_litdata_storage); the worker turns it off only because unpickling the
    dataset imports the module that forces the boto3 transport."""
    ds = TransportProbeDataset(input_dir=str(packed["out"]), cache_dir=str(packed["root"] / "workers"))
    loader = StreamingDataLoader(ds, batch_size=40, num_workers=2, multiprocessing_context="spawn")
    flags, pids = [], set()
    for batch in loader:
        flags += batch["obstore_usable"].tolist()
        pids |= set(batch["worker_pid"].tolist())
    assert len(flags) == ITEMS
    assert not any(flags)
    assert len(pids) == 2 and os.getpid() not in pids


def test_exactly_once_detects_duplicates_and_bad_checksums(packed):
    m = packed["manifest"]
    pairs = [(e["index"], e["sha256"], True) for e in m]
    assert not streaming.check_exactly_once([*pairs, pairs[0]], m).passed
    bad = [(pairs[0][0], "0" * 64, True), *pairs[1:]]
    assert streaming.check_exactly_once(bad, m).checksum_mismatches == 1


def test_training_loss_decreases_and_checkpoint_loads(packed, tmp_path, monkeypatch):
    monkeypatch.setattr(streaming, "dataset_uri", lambda *_: str(packed["out"]))
    monkeypatch.setattr(streaming, "storage_options", lambda: {})
    monkeypatch.setattr(training, "pick_device", lambda: torch.device("cpu"))
    result = training.train(
        "local", 1, cache_dir=tmp_path / "cache", workdir=tmp_path / "work",
        manifest=packed["manifest"], batch_size=32, num_workers=0, max_steps=30,
    )
    losses = [v for _, v in result["losses"]]
    assert result["steps"] == 30 and result["device"] == "cpu"
    assert sum(losses[-8:]) / 8 < sum(losses[:8]) / 8
    model, config = load_checkpoint(str(result["checkpoint_path"]))
    assert config["steps"] == 30
    assert parameter_count(model) < 1_000_000
