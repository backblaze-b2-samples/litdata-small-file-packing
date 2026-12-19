import json
import os
import runpy
import signal
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from app.config import settings
from app.repo import b2_bulk, bridge_shards, bridgedata
from app.service import bridge_probe, jobs, model, packed_index, packing, records
from app.types.bridgedata import BRIDGE_ITEM_SCHEMA, BridgeShard
from scripts import litpack
from tests.bridge_fixture import patch_placeholder, pinned_step_shard
from tests.fake_b2 import FakeBucket, install_litdata_bucket

TIERS = (25_000, 50_000, 100_000, 200_000)
STAGES = ("download", "upload", "pack")
GPU_VERIFY = Path(__file__).resolve().parents[3] / "infra/gpu-vm/verify.py"


def catalog(*counts):
    return tuple(
        BridgeShard(f"bridge_dataset-train.tfrecord-{i:05d}-of-01024", 10 * count, f"{i:064x}", 2, count)
        for i, count in enumerate(counts)
    )


def probe_rates():
    return {
        "download": {"steps": 100, "bytes": 1000, "steps_per_s": 100, "bytes_per_s": 2000},
        "upload": {"steps": 100, "bytes": 400, "steps_per_s": 200, "bytes_per_s": 400},
        "pack": {"steps": 100, "bytes": 800, "steps_per_s": 200, "bytes_per_s": 1600},
    }


def project(pins, rates):
    assert hasattr(bridge_probe, "project_gpu_tiers"), "Missing whole-shard GPU tier projection"
    return bridge_probe.project_gpu_tiers(pins, rates)


def test_all_four_tiers_use_smallest_ordered_whole_shard_prefixes():
    pins = catalog(24_000, 2_000, 27_000, 48_000, 100_000, 2_000)
    receipts, selected = project(pins, probe_rates())
    assert [r["tier"] for r in receipts] == list(TIERS)
    assert selected == 100_000
    for receipt, stop, steps in zip(receipts, (2, 3, 4, 5), (26_000, 53_000, 101_000, 201_000), strict=True):
        assert receipt["available"]
        assert receipt["shards"] == [pin.name for pin in pins[:stop]]
        assert receipt["steps"] == steps and receipt["episodes"] == 2 * stop
        assert receipt["stage_bytes"] == {"download": 10 * steps, "upload": 4 * steps, "pack": 8 * steps}
        assert receipt["stage_seconds"] == {"download": steps / 100, "upload": steps / 100, "pack": steps / 200}
        assert receipt["total_seconds"] == steps / 40


def test_incomplete_catalog_marks_higher_tiers_unavailable():
    pins = catalog(24_000, 2_000)
    receipts, selected = project(pins, probe_rates())
    assert selected == 25_000
    assert [r["available"] for r in receipts] == [True, False, False, False]
    assert all(r["total_seconds"] is None for r in receipts[1:])
    assert project(pins[:1], probe_rates())[1] is None


@pytest.mark.parametrize(("total", "selected"), [(3600.0, 25_000), (3600.001, None)])
def test_preparation_budget_includes_exactly_3600_seconds(total, selected):
    rates = probe_rates()
    rates["download"]["steps_per_s"] = 25_000 / (total - 375)
    receipts, result = project(catalog(25_000), rates)
    assert receipts[0]["total_seconds"] == pytest.approx(total, abs=1e-9, rel=0)
    assert result == selected


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf"), None],
                         ids=["zero", "negative", "nan", "inf", "missing-key"])
@pytest.mark.parametrize("field", ["steps_per_s", "bytes_per_s"])
def test_stage_rates_must_be_present_finite_and_positive(field, value):
    rates = probe_rates()
    if value is None:
        del rates["upload"][field]
    else:
        rates["upload"][field] = value
    with pytest.raises(ValueError, match=rf"upload.*{field}"):
        project(catalog(25_000), rates)


def test_packed_index_accepts_whole_shard_overflow_at_top_tier(tmp_path):
    pins = catalog(*([2010] * 101))
    rates = probe_rates()
    for stage in rates.values():
        stage["steps_per_s"] *= 2
        stage["bytes_per_s"] *= 2
    receipts, selected = project(pins, rates)
    steps = receipts[-1]["steps"]
    assert selected == 200_000
    assert sum(pin.steps for pin in pins[:99]) < 200_000 < steps == 201_000
    writer = packing.BinaryWriter(cache_dir=str(tmp_path), chunk_bytes=packing.CHUNK_BYTES["64MB"])
    item = {
        field: {"bytes": b"", "int": 0, "str": "", "float": 0.0}[kind]
        for field, kind in BRIDGE_ITEM_SCHEMA.items()
    }
    for position in range(steps):
        writer.add_item(position, item)
    writer.done()
    path = next(tmp_path.glob("*.index.json"))
    assert sum(chunk["chunk_size"] for chunk in packed_index.validate_index(path)["chunks"]) == steps


def test_packed_index_rejects_total_above_catalog_step_limit(packed_bridge, tmp_path):
    assert hasattr(packed_index, "MAX_STEPS"), "Missing catalog-derived packed-index step limit"
    catalog_limit = 200_000 + max(pin.steps for pin in bridge_shards.load_shard_catalog())
    assert catalog_limit == packed_index.MAX_STEPS
    index = json.loads(packed_bridge.bucket.objects[packed_bridge.index_key])
    first = index["chunks"][0]
    index["chunks"] = [dict(first, filename="chunk-0-0.bin", chunk_size=packed_index.MAX_STEPS)]
    path = tmp_path / "overflow.json"
    path.write_text(json.dumps(index))
    packed_index.validate_index(path)
    index["chunks"].append(dict(first, filename="chunk-0-1.bin", chunk_size=1))
    path.write_text(json.dumps(index))
    with pytest.raises(packed_index.InvalidIndex):
        packed_index.validate_index(path)


@pytest.fixture
def gpu_shards(monkeypatch, tmp_path):
    scope = "litdata/litdata-small-file-packing/run-test/gpu/"
    monkeypatch.setenv("SAMPLE_ROOT_PREFIX", scope)
    monkeypatch.setenv("ALLOWED_KEY_PREFIX", scope)
    monkeypatch.setattr(settings, "sample_root_prefix", scope)
    monkeypatch.setattr(settings, "allowed_key_prefix", scope)
    monkeypatch.setattr(settings, "litdata_cache_dir", str(tmp_path / "cache"))
    monkeypatch.setattr(settings, "b2_bucket_name", "fixture-bucket")
    monkeypatch.setattr(jobs, "cache_root", lambda: tmp_path)
    patch_placeholder(monkeypatch)
    sources = [tmp_path / f"source-{i}.tfrecord" for i in range(3)]
    pins = tuple(pinned_step_shard(source, ordinal=i) for i, source in enumerate(sources))
    monkeypatch.setattr(bridgedata, "load_shard_catalog", lambda: pins)
    cache = tmp_path / "shards"
    cache.mkdir()
    cached = cache / f"{pins[0].sha256}.tfrecord"
    cached.write_bytes(sources[0].read_bytes())
    fetched = []

    def respond(request):
        name = request.url.path.rsplit("/", 1)[-1]
        fetched.append(name)
        return httpx.Response(200, content=sources[next(pin.ordinal for pin in pins if pin.name == name)].read_bytes())

    download = bridgedata.download_shard
    monkeypatch.setattr(bridgedata, "download_shard", lambda shard, **kw: download(
        shard, **kw, cache_dir=cache, transport=httpx.MockTransport(respond),
    ))
    bucket = FakeBucket().install(monkeypatch)
    install_litdata_bucket(bucket, monkeypatch)
    return pins, sources, cached, fetched


def test_gpu_probe_fetches_fresh_and_measures_whole_shard(gpu_shards, tmp_path):
    assert "gpu-probe" in litpack.build_parser().format_help(), "Missing GPU probe command"
    pins, sources, cached, fetched = gpu_shards
    pin = pins[0]
    path = tmp_path / "probe.json"
    assert litpack.main(["gpu-probe", "--report", str(path)]) == 0
    report = json.loads(path.read_text())
    assert fetched == [pin.name]
    assert cached.read_bytes() == sources[0].read_bytes()
    assert report["shards"] == [
        dict(name=pin.name, sha256=pin.sha256, bytes=pin.size_bytes, steps=pin.steps, episodes=pin.episodes, cache="fresh"),
    ]
    assert (report["steps"], report["episodes"]) == (pin.steps, pin.episodes)
    assert report["download"]["bytes"] == pin.size_bytes and report["download"]["objects"] == 1
    assert 0 < report["download"]["decode_seconds"] <= report["download"]["seconds"]
    assert report["download"]["decode_steps_per_s"] == pin.steps / report["download"]["decode_seconds"]
    assert report["upload"]["objects"] > pin.steps and report["pack"]["objects"] >= 2
    assert report["upload"]["bytes"] != report["pack"]["bytes"]
    for name in STAGES:
        stage = report[name]
        assert stage["steps"] == pin.steps
        for unit in ("bytes", "objects", "steps"):
            assert stage[f"{unit}_per_s"] == stage[unit] / stage["seconds"]
    assert [r["tier"] for r in report["tiers"]] == list(TIERS)
    assert report["selected_tier"] is None


def test_gpu_preparation_imports_every_step_of_the_selected_prefix(gpu_shards, monkeypatch, tmp_path):
    assert hasattr(bridge_probe, "run_gpu_probe"), "Missing whole-shard GPU preparation"
    monkeypatch.setattr(bridge_probe, "GPU_TIERS", (5, 10, 20, 40))
    pins, _, _, fetched = gpu_shards
    report = bridge_probe.run_gpu_probe(tmp_path / "prepared.json", tier=5)
    assert fetched == [pin.name for pin in pins[:2]]
    assert [shard["name"] for shard in report["shards"]] == fetched
    assert report["steps"] == report["packed_steps"] == 8
    assert report["episodes"] == 4
    assert all(report[stage]["steps"] == 8 for stage in STAGES)


def test_gpu_preparation_deadline_interrupts_in_flight_work():
    assert "gpu-prepare" in litpack.build_parser().format_help(), "Missing deadline-bound GPU preparation command"
    code = """
import time
from app.service import bridge_probe, gpu_preparation
from scripts import litpack
gpu_preparation.PREPARATION_SECONDS = 0.05
bridge_probe.run_gpu_probe = lambda *args, **kwargs: time.sleep(60)
raise SystemExit(litpack.main(["gpu-prepare", "--tier", "25000", "--report", "unused.json"]))
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=15, check=False)
    assert result.returncode == -signal.SIGALRM, result.stderr


def test_gpu_evidence_preserves_metrics_and_discards_unlisted_values():
    training_evidence = runpy.run_path(str(GPU_VERIFY))["training_evidence"]
    source = {
        "device": "cuda", "steps": 4, "training_epoch_seconds": 2, "items_per_second": 3,
        "gpu_utilization": 10, "loss_first": 3, "loss_last": 1, "task": "behavior_cloning",
        "selected_epoch": 1, "held_out_mse": 1, "baseline_mse": 2,
        "held_out_mse_by_dimension": [1] * 7, "baseline_mse_by_dimension": [2] * 7,
        "held_out_gripper_accuracy": 1, "baseline_gripper_accuracy": 0.5,
        "checkpoint_key": "private/checkpoint.pt", "checkpoint_verified": True,
        "extra": "ignored",
    }
    evidence = training_evidence(source)
    assert evidence["checkpoint_verified"] is True
    assert evidence["items_per_s"] == 3 and evidence["epoch_seconds"] == 2
    assert evidence["held_out_mse_by_dimension"] == [1] * 7
    assert "extra" not in evidence and "checkpoint_key" not in evidence


def test_gpu_checkpoint_is_verified_by_reloading_the_scoped_b2_object(monkeypatch, tmp_path):
    module = runpy.run_path(str(GPU_VERIFY))
    assert "verify_checkpoint" in module, "Missing stored checkpoint verification"
    verify_checkpoint = module["verify_checkpoint"]
    config = {"task": "behavior_cloning", "dataset_id": "dataset", "version": 1, "selected_epoch": 2, "steps": 5}
    run_id = "run-fixture"
    key = records.report_prefix(run_id) + "checkpoint.pt"
    source = tmp_path / "source.pt"
    model.save_checkpoint(model.BehaviorCloningNet(), str(source), config)

    def read(actual, *, max_bytes):
        assert actual == key
        assert max_bytes >= source.stat().st_size
        return source.read_bytes()

    monkeypatch.setattr(b2_bulk, "get_bytes", read)
    report = {**config, "run_id": run_id, "checkpoint_key": key}
    assert verify_checkpoint(report, tmp_path) is True
    with pytest.raises(ValueError, match="checkpoint"):
        verify_checkpoint(dict(report, selected_epoch=3), tmp_path)
    with pytest.raises(ValueError, match="checkpoint"):
        verify_checkpoint(dict(report, checkpoint_key="outside/checkpoint.pt"), tmp_path)


def test_api_cache_is_set_under_configured_root_before_torch_import(tmp_path):
    code = """
import os
import sys
from pathlib import Path
from main import app
assert app
assert "torch" not in sys.modules or "TORCHINDUCTOR_CACHE_DIR" in os.environ
assert os.environ.get("TORCHINDUCTOR_CACHE_DIR") == str(Path(sys.argv[1]) / "torchinductor")
"""
    env = dict(os.environ, LITDATA_CACHE_DIR=str(tmp_path))
    env.pop("TORCHINDUCTOR_CACHE_DIR", None)
    result = subprocess.run([sys.executable, "-c", code, str(tmp_path)], capture_output=True, text=True, env=env,
                            timeout=10, check=False)
    assert result.returncode == 0, result.stderr
