import json
from math import isfinite

import pytest

from app.config import settings
from app.repo import bridgedata
from app.service import jobs
from tests.bridge_fixture import patch_placeholder, pinned_step_shard
from tests.fake_b2 import FakeBucket, install_litdata_bucket


@pytest.mark.parametrize(("override", "concurrency"), [(None, 32), ("8", 8)], ids=["default", "override"])
def test_default_rlds_probe_reports_queued_create_inventory_and_parity(monkeypatch, tmp_path, override, concurrency):
    from scripts.litpack import main

    scope = "litdata/test/probe/"
    monkeypatch.setenv("SAMPLE_ROOT_PREFIX", scope)
    monkeypatch.setenv("ALLOWED_KEY_PREFIX", scope)
    monkeypatch.setenv("RLDS_PROBE_PHASE", "fixture-rlds")
    if override is None:
        monkeypatch.delenv("RLDS_UPLOAD_CONCURRENCY", raising=False)
    else:
        monkeypatch.setenv("RLDS_UPLOAD_CONCURRENCY", override)
    monkeypatch.setattr(settings, "sample_root_prefix", scope)
    monkeypatch.setattr(settings, "allowed_key_prefix", scope)
    monkeypatch.setattr(settings, "b2_bucket_name", "fixture-bucket")
    monkeypatch.setattr(settings, "litdata_cache_dir", str(tmp_path / "cache"))
    monkeypatch.setattr(jobs, "cache_root", lambda: tmp_path)
    patch_placeholder(monkeypatch)
    paths = [tmp_path / f"{i}.tfrecord" for i in range(3)]
    pins = tuple(pinned_step_shard(path, ordinal=i) for i, path in enumerate(paths))
    monkeypatch.setattr(bridgedata, "load_shard_catalog", lambda: pins)
    fetched = []
    report = tmp_path / "report.json"

    def download(pin, **kwargs):
        projection = json.loads(report.read_text())
        assert projection["projected_create_seconds"] > 0
        assert "actual_create_seconds" not in projection
        fetched.append((pin, kwargs.get("force_fresh")))
        return paths[pin.ordinal]

    monkeypatch.setattr(bridgedata, "download_shard", download)
    bucket = FakeBucket().install(monkeypatch)
    install_litdata_bucket(bucket, monkeypatch)
    rates = tmp_path / "rates.json"
    rates.write_text(json.dumps({"download_mb_per_s": 2, "upload_mb_per_s": 3,
                                "upload_objects_per_s": 4, "pack_mb_per_s": 5}))
    monkeypatch.setenv("RLDS_PROBE_RATES", str(rates))
    assert main(["bridge-probe", "--report", str(report)]) == 0
    result = json.loads(report.read_text())
    assert result.keys() == {
        "sha", "phase", "b2_prefix", "host", "date", "versions", "shards", "source_steps", "steps",
        "episodes", "json_objects", "jpeg_objects", "raw_objects", "placeholder_objects",
        "placeholders_omitted", "packed_steps", "checksums_match", "sampled_shards", "sampled_steps",
        "upload_concurrency", "download", "upload", "pack", "projected_create_seconds", "projection",
        "actual_create_seconds", "dataset_id",
    }
    assert set(result["host"]) == {"model", "os", "os_version", "machine"}
    assert set(result["versions"]) == {"litdata", "torch", "python"}
    assert result["phase"] == "fixture-rlds" and result["b2_prefix"] == scope
    assert fetched == [(pin, True) for pin in pins]
    assert result["shards"] == [
        dict(name=pin.name, bytes=pin.size_bytes, sha256=pin.sha256,
             episodes=pin.episodes, steps=pin.steps, cache="fresh")
        for pin in pins
    ]
    assert result["source_steps"] == result["steps"] == result["json_objects"] == result["packed_steps"] == 12
    assert result["episodes"] == 6
    assert result["jpeg_objects"] == 27 and result["raw_objects"] == 39
    assert result["placeholder_objects"] == 0 and result["placeholders_omitted"] == 21
    assert result["checksums_match"] and result["sampled_steps"] == 12 and result["sampled_shards"] == 3
    assert result["upload_concurrency"] == concurrency
    base = {"seconds", "bytes", "objects", "steps", "mb_per_s", "objects_per_s", "steps_per_s"}
    assert set(result["download"]) == base | {"decode_seconds", "decode_steps_per_s"}
    assert set(result["upload"]) == base
    assert set(result["pack"]) == base | {"chunk_bytes"}
    assert result["projection"]["inputs"]["estimated_raw_objects"] == 48
    assert result["projection"]["per_stage"]["upload"] == 12
    assert result["projection"]["per_stage"]["download"] == 3 / 4
    assert result["projection"]["per_stage"]["pack"] == 2 / 4
    assert result["projected_create_seconds"] == sum(result["projection"]["per_stage"].values())
    assert result["actual_create_seconds"] > 0
    assert result["download"]["decode_seconds"] <= result["download"]["seconds"]
    for stage in ("download", "upload", "pack"):
        assert all(isfinite(value) and value > 0 for value in result[stage].values())


def test_full_verification_batches_b2_reads_instead_of_round_trips_per_step(monkeypatch, tmp_path):
    """Checking every step must not cost serial B2 round trips per step.

    The live test verifies all 2,073 steps of a shard. Per-step raw GETs plus two
    ranged GETs per packed item took about 0.85 s per step against real B2, so
    verification alone outran the test budget after the import had finished.
    """
    from app.repo import b2_bulk
    from app.service import bridge_probe, datasets
    from app.types.datasets import DatasetCreate

    scope = "litdata/test/full-verify/"
    monkeypatch.setattr(settings, "sample_root_prefix", scope)
    monkeypatch.setattr(settings, "allowed_key_prefix", scope)
    monkeypatch.setattr(settings, "b2_bucket_name", "fixture-bucket")
    monkeypatch.setattr(settings, "litdata_cache_dir", str(tmp_path / "cache"))
    monkeypatch.setattr(jobs, "cache_root", lambda: tmp_path)
    patch_placeholder(monkeypatch)
    paths = [tmp_path / f"{i}.tfrecord" for i in range(3)]
    pins = tuple(pinned_step_shard(path, ordinal=i) for i, path in enumerate(paths))
    monkeypatch.setattr(bridgedata, "load_shard_catalog", lambda: pins)
    monkeypatch.setattr(bridgedata, "download_shard", lambda pin, **_: paths[pin.ordinal])
    bucket = FakeBucket().install(monkeypatch)
    requests = install_litdata_bucket(bucket, monkeypatch)
    _, future = datasets.queue_bridge_dataset(DatasetCreate(name="full-verify", source="bridgedata", shard_count=3))
    preparation = future.result()
    assert preparation is not None
    chunks = [key for key in bucket.objects if key.startswith(scope + "optimized/full-verify/v1/") and key.endswith(".bin")]
    assert chunks
    calls = []
    get_many = b2_bulk.get_many
    monkeypatch.setattr(b2_bulk, "get_many", lambda keys, **kw: calls.append(len(keys)) or get_many(keys, **kw))
    requests.clear()

    verified = bridge_probe.verify_dataset("full-verify", preparation, sample_size=None)

    assert verified["checksums_match"] and verified["sampled_steps"] == verified["steps"] == 12
    # All 39 raw objects in one concurrent pass, not one small pool per step.
    assert calls == [39]
    # Packed items come from whole-chunk downloads, never two ranged GETs per item.
    chunk_requests = [request for request in requests if request[1] in chunks]
    assert sorted(chunk_requests) == sorted([("HEAD", key) for key in chunks] + [("GET", key) for key in chunks])


def test_gpu_probe_runs_shared_cli_with_selected_step_tier(tmp_path):
    import runpy
    from pathlib import Path

    script = Path(__file__).resolve().parents[3] / "infra/gpu-vm/verify.py"
    probe = runpy.run_path(str(script))["probe"]

    calls = []

    def run(command, *args):
        *options, path = args
        calls.append((command, options))
        Path(path).write_text('{"steps": 2073}')

    probe.__globals__["run"] = run
    assert probe(tmp_path) == {"steps": 2073}
    assert probe(tmp_path, tier=25_000) == {"steps": 2073}
    assert calls == [("gpu-probe", ["--report"]), ("gpu-prepare", ["--tier", "25000", "--report"])]


def test_gpu_training_evidence_retains_held_out_comparisons():
    import runpy
    from pathlib import Path

    script = Path(__file__).resolve().parents[3] / "infra/gpu-vm/verify.py"
    training_evidence = runpy.run_path(str(script))["training_evidence"]
    report = {
        "device": "cuda", "checkpoint_verified": True, "steps": 5,
        "training_epoch_seconds": 1.0, "items_per_second": 12.0, "gpu_utilization": 75.0,
        "loss_first": 1.0, "loss_last": 0.25, "task": "behavior_cloning", "selected_epoch": 1,
        "held_out_mse": 0.025, "baseline_mse": 0.1,
        "held_out_mse_by_dimension": [0.025] * 7, "baseline_mse_by_dimension": [0.1] * 7,
        "held_out_gripper_accuracy": 0.9, "baseline_gripper_accuracy": 0.5,
    }
    evidence = training_evidence(report)
    assert evidence["held_out_mse"] == 0.025
    assert evidence["baseline_mse_by_dimension"] == [0.1] * 7
    assert evidence["held_out_gripper_accuracy"] == 0.9
    assert evidence["baseline_gripper_accuracy"] == 0.5
    assert evidence["selected_epoch"] == 1
