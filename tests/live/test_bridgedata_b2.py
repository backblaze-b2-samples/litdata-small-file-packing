"""Opt-in acceptance tests for the real BridgeData commands and packed reader."""

import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

pytestmark = [pytest.mark.live, pytest.mark.skipif(os.getenv("RUN_LIVE_B2_TESTS") != "1", reason="requires opt-in B2")]
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True, scope="module")
def isolate_b2():
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("PYTHON_DOTENV_DISABLED", "1")
        yield


@pytest.fixture(autouse=True)
def deny_external_network():
    # The explicit live opt-in supersedes the offline fixture for this module.
    pass


def _run(command, *arguments):
    outcome = subprocess.run(
        [*command, *map(str, arguments), "--json"], cwd=ROOT, capture_output=True, text=True, timeout=3600, check=False,
    )
    assert outcome.returncode == 0, outcome.stderr
    return json.loads(outcome.stdout)


def _command(*arguments):
    return _run([Path(sys.executable).with_name("b2-dataset-chunks")], *arguments)


def _digest(body):
    return sha256(body).hexdigest()


def _evidence(name, data):
    target = os.getenv("LIVE_EVIDENCE_DIR")
    if target:
        folder = Path(target)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"bridgedata-{name}.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


@pytest.fixture(scope="module")
def bridge():
    from examples.bridgedata.catalog import DEFAULT_SHARD_COUNT, load_shard_catalog

    prefix = os.environ["B2_SAMPLE_ROOT"]
    folder = Path(os.environ["BRIDGEDATA_STEPS_DIR"]).resolve()
    steps = sorted(folder.iterdir())
    pins = load_shard_catalog()[:DEFAULT_SHARD_COUNT]
    assert len(steps) == sum(shard.steps for shard in pins) and all(step.is_dir() for step in steps)
    name = f"bridge-live-{uuid4().hex}"
    run = SimpleNamespace(name=name, prefix=prefix, steps=steps, deleted=False)
    try:
        run.upload = _command("upload", name, folder, "--prefix", prefix)
        run.pack = _command("pack", name, "--group-by", "folder", "--item-fn",
                            "examples/bridgedata/item.py:build_item", "--prefix", prefix)
        _evidence("pack", {"upload": run.upload, "pack": run.pack})
        yield run
    finally:
        if not run.deleted:
            _command("delete", name, "--yes", "--prefix", prefix)


def test_bridgedata_upload_and_pack_by_folder(bridge):
    expected = sum(path.stat().st_size for folder in bridge.steps for path in folder.iterdir())
    assert bridge.pack["items"] == len(bridge.steps)
    assert bridge.pack["chunks"] > 1
    assert bridge.pack["raw_bytes"] == expected


def test_bridgedata_full_parity_with_two_loader_workers(bridge):
    import torch
    from litdata import StreamingDataLoader

    from b2_dataset_chunks import open_dataset
    from examples.bridgedata.item import CAMERA_FILES, build_item, reconstruct_step_json

    dataset = open_dataset(bridge.name, bridge.pack["version"], prefix=bridge.prefix, shuffle=False)
    loader = StreamingDataLoader(dataset, batch_size=4, num_workers=2, multiprocessing_context="spawn")
    observed = {}
    for batch in loader:
        for row, index in enumerate(batch["index"].tolist()):
            assert 0 <= index < len(bridge.steps) and index not in observed
            item = {key: values[row].item() if isinstance(values, torch.Tensor) else values[row]
                    for key, values in batch.items()}
            folder = bridge.steps[index]
            paths = sorted(folder.iterdir())
            expected = build_item(paths)
            assert expected == {key: item[key] for key in expected}
            assert reconstruct_step_json(item) == (folder / "step.json").read_bytes()
            files = []
            for path in paths:
                body = path.read_bytes()
                files.append({"path": f"{folder.name}/{path.name}", "size": len(body), "sha256": _digest(body)})
            checksum = _digest(json.dumps(files, sort_keys=True, separators=(",", ":")).encode())
            assert item["checksum"] == checksum and len(item["packed_checksum"]) == 64
            for slot, camera in enumerate(CAMERA_FILES):
                path = folder / camera
                assert item[f"image_{slot}"] == (path.read_bytes() if path.exists() else b"")
            observed[index] = {"index": index, "checksum": checksum, "packed_checksum": item["packed_checksum"],
                               "files": files}
    assert sorted(observed) == list(range(len(bridge.steps)))
    _evidence("parity", {"workers": 2, "items": [observed[i] for i in sorted(observed)]})


def test_bridgedata_inspect_exports_identical_camera_bytes(bridge, tmp_path):
    from examples.bridgedata.item import CAMERA_FILES

    index = next(i for i, folder in enumerate(bridge.steps) if (folder / CAMERA_FILES[0]).is_file())
    output = tmp_path / "export"
    result = _command("inspect", bridge.name, bridge.pack["version"], "--index", index,
                      "--export-dir", output, "--prefix", bridge.prefix)
    hashes = {}
    for slot, name in enumerate(CAMERA_FILES):
        raw = bridge.steps[index] / name
        packed = (output / f"image_{slot}").read_bytes()
        assert packed == (raw.read_bytes() if raw.exists() else b"")
        hashes[name] = _digest(packed)
    _evidence("exports", {"index": index, "exported": result["exported"], "sha256": hashes})


def test_bridgedata_benchmark_counts_measured_requests(bridge, tmp_path):
    result = _command("benchmark", bridge.name, bridge.pack["version"], "--workers", 2, "--report-dir", tmp_path,
                      "--prefix", bridge.prefix)
    _evidence("benchmark", result)
    for side in ("packed", "raw"):
        assert result[side]["requests"]["label"] == "measured"
        assert result[side]["requests"]["count"] > 0


def test_bridgedata_training_uses_instruction_and_reloads_checkpoint(bridge, tmp_path):
    from b2_dataset_chunks import read_run_file
    from examples.bridgedata.train import verify_checkpoint

    result = _run([sys.executable, "-m", "examples.bridgedata.train"], bridge.name, bridge.pack["version"],
                  "--max-steps", 3, "--device", "cpu", "--report-dir", tmp_path, "--prefix", bridge.prefix)
    assert result["checkpoint_verified"]
    local = json.loads((Path(result["report_dir"]) / "training.json").read_text())
    assert "instruction" in local["inputs"] and local["steps"] == 3
    receipt = json.loads(read_run_file(bridge.name, result["run"], prefix=bridge.prefix))
    assert "losses" not in receipt and "held_out_mse" not in receipt
    config = verify_checkpoint(receipt, prefix=bridge.prefix, directory=tmp_path)
    assert config["instruction_vocabulary"] and config["steps"] == 3
    _evidence("training", {"receipt": receipt, "checkpoint_verified": True, "inputs": local["inputs"],
                           "steps": config["steps"], "vocabulary_size": len(config["instruction_vocabulary"])})


def test_bridgedata_delete_leaves_no_object_versions(bridge):
    from b2_dataset_chunks.storage import B2Storage, load_config

    result = _command("delete", bridge.name, "--yes", "--prefix", bridge.prefix)
    assert result["count"] > 0 and not result["kept"]
    remaining = list(B2Storage(load_config(bridge.prefix)).list_versions(result["prefix"]))
    assert not remaining
    bridge.deleted = True
    _evidence("cleanup", {"deleted": result["count"], "prefix": result["prefix"], "remaining": len(remaining)})
