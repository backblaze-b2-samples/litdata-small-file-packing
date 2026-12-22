import json
import runpy
import signal
import sys
from pathlib import Path
from time import monotonic

import pytest

from .conftest import pinned_step_shard

VERIFY = Path(__file__).resolve().parents[2] / "infra/gpu-vm/verify.py"
PREFIX = "litdata/litdata-small-file-packing/run-test/gpu/"


def _pins(*counts):
    from examples.bridgedata.catalog import BridgeShard

    return tuple(BridgeShard(f"bridge_dataset-train.tfrecord-{i:05d}-of-01024", count * 10, f"{i:064x}", 2, count)
                 for i, count in enumerate(counts))


def _rates():
    return {
        "download": {"steps": 100, "bytes": 1000, "steps_per_s": 100, "bytes_per_s": 2000},
        "decode": {"steps": 100, "bytes": 1000, "steps_per_s": 200, "bytes_per_s": 4000},
        "upload": {"steps": 100, "bytes": 400, "steps_per_s": 200, "bytes_per_s": 400},
        "pack": {"steps": 100, "bytes": 800, "steps_per_s": 200, "bytes_per_s": 1600},
    }


def test_gpu_projection_uses_whole_shards_for_all_four_tiers():
    from examples.bridgedata.gpu_preparation import project_gpu_tiers

    receipts, selected = project_gpu_tiers(_pins(24_000, 2_000, 27_000, 48_000, 100_000, 2_000), _rates())
    assert selected == 100_000
    assert [r["tier"] for r in receipts] == [25_000, 50_000, 100_000, 200_000]
    assert [r["steps"] for r in receipts] == [26_000, 53_000, 101_000, 201_000]
    assert [len(r["shards"]) for r in receipts] == [2, 3, 4, 5]
    assert receipts[0]["stage_bytes"] == {"download": 260_000, "decode": 260_000, "upload": 104_000, "pack": 208_000}
    assert receipts[0]["stage_seconds"] == {"download": 260, "decode": 130, "upload": 260, "pack": 130}
    assert receipts[0]["total_seconds"] == 780


@pytest.mark.parametrize("budget,selected", [(3600, 25_000), (3600.001, None)])
def test_gpu_tier_budget_includes_decode_and_marks_unavailable_tiers(budget, selected):
    from examples.bridgedata.gpu_preparation import project_gpu_tiers

    rates = _rates()
    rates["download"]["steps_per_s"] = 25_000 / (budget - 500)
    receipts, result = project_gpu_tiers(_pins(25_000), rates)
    assert receipts[0]["total_seconds"] == pytest.approx(budget, abs=1e-9, rel=0)
    assert result == selected
    assert [r["available"] for r in receipts] == [True, False, False, False]
    assert all(r["total_seconds"] is None for r in receipts[1:])


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf"), None])
def test_gpu_projection_rejects_invalid_stage_rates(value):
    from examples.bridgedata.gpu_preparation import project_gpu_tiers

    rates = _rates()
    rates["upload"]["bytes_per_s"] = value
    with pytest.raises(ValueError, match=r"upload.*bytes_per_s"):
        project_gpu_tiers(_pins(25_000), rates)


def test_preparation_benchmarks_separate_phases_with_one_deadline(tmp_path, monkeypatch):
    from examples.bridgedata import bridge_probe

    calls = []
    report_path = tmp_path / "probe.json"

    def run(command, deadline=None):
        calls.append((command, deadline))
        if "examples.bridgedata.prepare" in command:
            folder = Path(command[command.index("--output-dir") + 1])
            folder.mkdir()
            for i in range(4):
                (folder / str(i)).mkdir()
                (folder / str(i) / "step.json").write_bytes(b"{}")
        if "upload" in command:
            return json.dumps({"count": 4, "bytes": 8})
        if "pack" in command:
            return json.dumps({"items": 4, "chunks": 1, "packed_bytes": 20, "version": "v1"})
        return ""

    monkeypatch.setattr(bridge_probe, "run_command", run)
    monkeypatch.setattr(bridge_probe.catalog, "load_shard_catalog", lambda: _pins(4, 5))
    result = bridge_probe.run_probe(report_path, prefix=PREFIX)
    assert [len({deadline for _, deadline in calls}), len(calls)] == [1, 4]
    assert calls[0][1] is not None
    assert "examples.bridgedata.fetch" in calls[0][0]
    assert "examples.bridgedata.prepare" in calls[1][0]
    for command, _ in calls[:2]:
        assert command[command.index("--shards") + 1] == "1"
    assert calls[0][0][-1] == calls[1][0][calls[1][0].index("--cache-dir") + 1]
    assert "--group-by" in calls[-1][0] and "--item-fn" in calls[-1][0]
    assert result["packed_steps"] == 4 and result["selected_tier"] is None
    assert [result[phase]["bytes"] for phase in ("download", "decode", "upload", "pack")] == [40, 40, 8, 20]
    assert result["host"]["os"] and result["host"]["model"]
    assert json.loads(report_path.read_text()) == result


def test_tier_preparation_requires_the_exact_gpu_root(monkeypatch, tmp_path):
    from examples.bridgedata import bridge_probe

    monkeypatch.setenv("B2_SAMPLE_ROOT", PREFIX)
    report = tmp_path / "probe.json"
    with pytest.raises(ValueError, match="exact GPU root"):
        bridge_probe.run_probe(report, prefix=PREFIX + "child/", tier=25_000)
    assert not report.exists()


def test_preparation_commands_use_only_process_configuration(monkeypatch):
    from examples.bridgedata.gpu_preparation import run_command

    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    command = [sys.executable, "-c", "import os, sys; sys.stdout.write(os.getenv('PYTHON_DOTENV_DISABLED', ''))"]
    assert run_command(command) == "1"


def test_preparation_deadline_terminates_cli_that_ignores_sigint_and_reaps_its_child(tmp_path, monkeypatch):
    import signal

    from examples.bridgedata import gpu_preparation
    from examples.bridgedata.gpu_preparation import PreparationTimeout, run_command

    stopped = tmp_path / "stopped"
    code = """
import signal
import subprocess
import sys
from pathlib import Path
signal.signal(signal.SIGINT, signal.SIG_IGN)
def terminate(*_):
    raise KeyboardInterrupt
signal.signal(signal.SIGTERM, terminate)
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(8)"], start_new_session=True,
                         stdout=subprocess.DEVNULL)
try:
    child.wait()
except KeyboardInterrupt:
    child.terminate()
    child.wait(timeout=3)
    Path(sys.argv[1]).write_text("child reaped")
"""
    signals = []
    killpg = gpu_preparation.os.killpg

    def record_signal(pid, signum):
        signals.append(signum)
        killpg(pid, signum)

    monkeypatch.setattr(gpu_preparation.os, "killpg", record_signal)
    with pytest.raises(PreparationTimeout, match="deadline"):
        run_command([sys.executable, "-c", code, str(stopped)], deadline=monotonic() + 1)
    assert signals[0] == signal.SIGTERM
    assert stopped.read_text() == "child reaped"


def test_verify_refuses_bad_gpu_root_before_any_command(monkeypatch, tmp_path):
    module = runpy.run_path(str(VERIFY))
    monkeypatch.setenv("B2_SAMPLE_ROOT", PREFIX + "child/")
    with pytest.raises(ValueError, match="B2_SAMPLE_ROOT"):
        module["verify"](tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(("utilization", "changed_files"), [
    (75.0, False), (None, False), (True, False), ("75", False),
    (-1, False), (101, False), (float("nan"), False), (75.0, True),
])
def test_gpu_training_requires_numeric_utilization_and_reloads_the_checkpoint(
    tmp_path, monkeypatch, cpu_training, utilization, changed_files,
):
    from hashlib import sha256

    from examples.bridgedata import model, train

    from .test_training import _checkpoint_config

    module = runpy.run_path(str(VERIFY))
    assert "run_gpu_training" in module, "Missing GPU training checkpoint reload"
    config = _checkpoint_config()
    path = tmp_path / "checkpoint.pt"
    model.save_checkpoint(model.BehaviorCloningNet(3), path, config)
    original = path.read_bytes()
    local = {
        "device": "cuda", "steps": config["steps"], "selected_epoch": config["selected_epoch"],
        "epoch_seconds": 2.0, "items_per_second": 3.0, "gpu_utilization": utilization, "held_out_mse": 0.5,
    }
    (tmp_path / "training.json").write_text(json.dumps(local))
    receipt = {
        "run": "training-fixture", "dataset": "demo", "version": "v1", "device": "cuda",
        "checkpoint": "checkpoint.pt", "checkpoint_sha256": sha256(original).hexdigest(),
        "parameters": {"seed": 7, "batch_size": 2},
        "files": {"checkpoint.pt": {"size": len(original), "sha256": sha256(original).hexdigest()}},
    }
    reads = []

    def read(dataset, run, name="run.json", *, prefix):
        assert (dataset, run, prefix) == ("demo", "training-fixture", PREFIX)
        reads.append(name)
        stored = dict(receipt, files={}) if changed_files else receipt
        return json.dumps(stored).encode() if name == "run.json" else original

    def run(command):
        assert "examples.bridgedata.train" in command and "cuda" in command
        assert command[command.index("--epochs") + 1] == "1"
        assert "--max-steps" not in command
        return json.dumps(dict(receipt, checkpoint_verified=True, report_dir=str(tmp_path)))

    monkeypatch.setitem(module["run_gpu_training"].__globals__, "run_command", run)
    monkeypatch.setitem(module["run_gpu_training"].__globals__, "read_run_file", read)
    monkeypatch.setattr(train, "read_run_file", read)
    if changed_files:
        with pytest.raises(ValueError, match="stored training receipt"):
            module["run_gpu_training"]("demo", "v1", PREFIX, tmp_path)
        assert reads == ["run.json"]
        return
    if utilization != 75.0:
        with pytest.raises(ValueError, match="GPU utilization"):
            module["run_gpu_training"]("demo", "v1", PREFIX, tmp_path)
        return
    evidence = module["run_gpu_training"]("demo", "v1", PREFIX, tmp_path)
    assert reads == ["run.json", "checkpoint.pt"] and evidence["checkpoint_verified"] is True
    assert evidence["checkpoint_sha256"] == receipt["checkpoint_sha256"]
    assert evidence["gpu_utilization"] == 75.0
    assert "held_out_mse" not in evidence


def test_fetched_shards_can_use_a_private_cache(archive, configure_catalog, placeholder, tmp_path):
    from examples.bridgedata import fetch, prepare

    placeholder()
    source = tmp_path / "fixture"
    pin = pinned_step_shard(source)
    default = configure_catalog([pin])
    private = tmp_path / "fresh"
    archive(b"HTTP/1.1 200 OK\r\n\r\n" + source.read_bytes())
    assert fetch.main(["--shards", "1", "--cache-dir", str(private)]) == 0
    output = tmp_path / "steps"
    assert prepare.main(["--shards", "1", "--cache-dir", str(private), "--output-dir", str(output)]) == 0
    assert len(list(output.iterdir())) == 4
    assert not list(default.iterdir())


@pytest.mark.parametrize("denied_signal", [signal.SIGTERM, signal.SIGKILL])
def test_gpu_cleanup_reaps_child_when_process_group_disappears(monkeypatch, denied_signal):
    from unittest.mock import Mock

    from examples.bridgedata import gpu_preparation

    child = Mock(pid=123)

    def killpg(group, signum):
        assert group == child.pid
        if signum == denied_signal:
            raise PermissionError("process group has exited")

    monkeypatch.setattr(gpu_preparation.os, "killpg", killpg)
    gpu_preparation._stop(child)
    child.wait.assert_called_once()
