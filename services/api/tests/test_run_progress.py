"""Live run progress: the run page polls `GET /runs/{id}`, so what a running
job writes to B2 (report.json, metrics.jsonl, status.json) is what it shows."""

import time

import pytest

from app.repo import b2_bulk
from app.service import benchmark, records, reports, runs, training
from app.types.runs import ExactlyOnce, ReadSide
from tests.fake_b2 import FakeBucket

RUN_ID = "run-20261129-000000-abcdef"


@pytest.fixture
def bucket(monkeypatch):
    fake = FakeBucket().install(monkeypatch)
    monkeypatch.setattr(records, "read_manifest", lambda _did: ({"index": 0, "keys": [], "label": 0, "sha256": ""},))
    monkeypatch.setattr(runs, "litdata_version", lambda: "0.2.test")
    with records._status_lock:
        records._live_status.clear()
    yield fake


def _report(kind: str, **config) -> dict:
    return {
        "run_id": RUN_ID, "dataset_id": "fleet", "version": 1, "kind": kind, "host": "test",
        "device": None, "created_at": "2026-11-29T00:00:00+00:00", "config": config,
        "item_count": 4, "chunk_count": 1,
    }


def _once() -> ExactlyOnce:
    return ExactlyOnce.model_validate(
        {"checked": False, "passed": False, "expected": 0, "yielded": 0, "unique": 0,
         "checksum_mismatches": 0, "note": "test"}
    )


def _training_metrics() -> dict:
    return {
        "task": "behavior_cloning", "inputs": ["image_0", "state"], "target": "action",
        "split_counts": {split: {"episodes": 1, "eligible_steps": 5} for split in ("fit", "validation", "held_out")},
        "selected_epoch": 1, "excluded_no_primary_view": 0,
        "held_out_mse": 0.125, "held_out_mse_by_dimension": [0.125] * 7,
        "baseline_mse": 0.5, "baseline_mse_by_dimension": [0.5] * 7,
        "held_out_gripper_accuracy": 0.8, "baseline_gripper_accuracy": 0.6,
        "train_loss_curve": [{"epoch": 1, "loss": 0.375}],
        "validation_loss_curve": [{"epoch": 1, "loss": 0.25}],
    }


def test_train_shows_versions_loss_and_stats_while_running(bucket, monkeypatch, tmp_path):
    seen: dict = {}

    def fake_train(*_a, on_step, **_k):
        seen["header"] = reports.to_report(reports.read_report(RUN_ID))
        losses = [(s, 1.0 / s) for s in range(1, 41)]
        on_step({"step": 40, "total": 200, "losses": losses, "items_per_second": 123.4, "device": "mps"})
        # The B2 writes run on a background thread; wait for them like the polling page would.
        deadline = time.monotonic() + 5
        while (reports.read_report(RUN_ID) or {}).get("steps") != 40 and time.monotonic() < deadline:
            time.sleep(0.01)
        seen["mid"] = reports.to_report(reports.read_report(RUN_ID))
        ckpt = tmp_path / "checkpoint.pt"
        ckpt.write_bytes(b"x")
        return {
            "device": "mps", "steps": 40, "items": 40, "seconds": 1.0, "items_per_second": 123.4,
            "epoch_seconds": None, "gpu_utilization": None, "losses": losses,
            "exactly_once": _once(), "checkpoint_path": ckpt, "dataset_len": 4,
            **_training_metrics(),
        }

    monkeypatch.setattr(training, "train", fake_train)
    monkeypatch.setattr(reports, "upload_checkpoint", lambda run_id, _p: f"reports/{run_id}/checkpoint.pt")
    runs.run_job(_report("train", batch_size=64, num_workers=0, max_steps=200, full_epoch=False))

    assert seen["header"].litdata_version == "0.2.test"
    assert seen["header"].torch_version
    mid = seen["mid"]
    assert mid.status.state == "running"
    assert mid.device == "mps"
    assert mid.steps == 40
    assert mid.items_per_second == 123.4
    assert [p.step for p in mid.loss][-1] == 40
    assert mid.loss_first == 1.0


def test_train_warm_up_advances_the_stage_and_shows_the_device(bucket, monkeypatch, tmp_path):
    """Before step 1 (torch import, StreamingDataset open, first batch) the stage
    line used to sit on "train on fleet v1" with Device N/A for 18-25 s."""
    seen: list[tuple[str, str | None]] = []

    def snapshot() -> None:
        report = reports.to_report(reports.read_report(RUN_ID))
        seen.append((report.status.step, report.device))

    def fake_train(*_a, on_step, on_stage, **_k):
        snapshot()  # "loading PyTorch", device not known yet
        on_stage("opening StreamingDataset on B2 (device mps)", "mps")
        snapshot()
        on_stage("first batch received, running the first steps", "mps")
        snapshot()
        raise RuntimeError("stop after warm-up")

    monkeypatch.setattr(training, "train", fake_train)
    with pytest.raises(RuntimeError):
        runs.run_job(_report("train", batch_size=64, num_workers=0, max_steps=200, full_epoch=False))

    assert seen == [
        ("train on fleet v1: loading PyTorch", None),
        ("train on fleet v1: opening StreamingDataset on B2 (device mps)", "mps"),
        ("train on fleet v1: first batch received, running the first steps", "mps"),
    ]


def test_benchmark_progress_moves_during_both_read_phases(bucket, monkeypatch):
    progress: list[float] = []
    real_set_status = records.set_status

    writes: list[str] = []
    real_put_json = b2_bulk.put_json

    def spy(prefix, state, step, value=0.0, message=None, **kw):
        if state == "running":
            progress.append(value)
        return real_set_status(prefix, state, step, value, message, **kw)

    def counting_put_json(key, payload):
        writes.append(key)
        return real_put_json(key, payload)

    monkeypatch.setattr(b2_bulk, "put_json", counting_put_json)

    monkeypatch.setattr(records, "set_status", spy)

    def fake_benchmark(*_a, on_progress, **_k):
        for i in range(1, 11):
            on_progress("packed", i / 10)
        for i in range(1, 11):
            on_progress("per_object", i / 10)
        side = ReadSide(method="packed", items=4, bytes=1, requests=1, request_count_method="t", seconds=1.0, items_per_second=4.0)
        return {"packed": side, "per_object": side.model_copy(update={"method": "per_object"}),
                "exactly_once": _once(), "chunk_files_fetched": 1, "dataset_len": 4}

    monkeypatch.setattr(benchmark, "run_benchmark", fake_benchmark)
    runs.run_job(_report("benchmark", batch_size=64, num_workers=0, per_object_concurrency=8, benchmark_items="all"))

    during = [p for p in progress if 0.2 < p < 1.0]
    assert len(during) >= 6, progress
    assert during == sorted(during)
    assert max(during) >= 0.9
    # Progress ticks happen inside the timed loops: they must not write to B2.
    assert writes.count(records.report_prefix(RUN_ID) + "status.json") <= 3


def test_run_benchmark_reports_each_phase(packed_bridge):
    calls: list[tuple[str, float]] = []
    benchmark.run_benchmark(
        packed_bridge.dataset, 1, packed_bridge.manifest,
        items=None, batch_size=2, num_workers=0, on_progress=lambda phase, f: calls.append((phase, f)),
    )
    assert ("packed", 1.0) in calls and ("packed", 2 / len(packed_bridge.manifest)) in calls
    raw_count = sum(1 + len(entry["cameras"]) for entry in packed_bridge.manifest)
    assert ("per_object", 1.0) in calls and ("per_object", 1 / raw_count) in calls
    assert calls.index(("per_object", 0.0)) == calls.index(("packed", 1.0)) + 1


def test_get_many_reports_each_finished_object(monkeypatch):
    monkeypatch.setattr(b2_bulk, "get_bytes", lambda key: key.encode())
    done: list[int] = []
    assert b2_bulk.get_many(["a", "b", "c"], concurrency=2, on_done=done.append) == [b"a", b"b", b"c"]
    assert done == [1, 2, 3]


def test_run_page_tiles_and_loss_match_the_status_line_while_b2_lags(bucket, monkeypatch, tmp_path):
    """The status line is in memory; the Steps tile and the loss chart must not
    trail it just because the background B2 write is slow or still pending."""
    seen: dict = {}
    monkeypatch.setattr(runs._LiveTrainWriter, "_write", staticmethod(lambda *_a: time.sleep(0.5)))

    def fake_train(*_a, on_step, **_k):
        losses: list[tuple[int, float]] = []
        for step in range(10, 160, 10):
            losses = [(s, 1.0 / s) for s in range(1, step + 1)]
            on_step({"step": step, "total": 1000, "losses": losses, "items_per_second": 50.0, "device": "mps"})
        seen["mid"] = runs.get_run(RUN_ID)
        ckpt = tmp_path / "checkpoint.pt"
        ckpt.write_bytes(b"x")
        return {
            "device": "mps", "steps": 150, "items": 150, "seconds": 1.0, "items_per_second": 50.0,
            "epoch_seconds": None, "gpu_utilization": None, "losses": losses,
            "exactly_once": _once(), "checkpoint_path": ckpt, "dataset_len": 4,
            **_training_metrics(),
        }

    monkeypatch.setattr(training, "train", fake_train)
    monkeypatch.setattr(reports, "upload_checkpoint", lambda run_id, _p: f"reports/{run_id}/checkpoint.pt")
    report = _report("train", batch_size=64, num_workers=0, max_steps=1000, full_epoch=False)
    reports.write_report(RUN_ID, report)
    runs.run_job(report)

    mid = seen["mid"]
    assert mid.status.step.startswith("step 150/1000")
    assert mid.steps == 150
    assert mid.loss[-1].step == 150
    # After the run, the page reads the final report and metrics from B2 again.
    done = runs.get_run(RUN_ID)
    assert done.status.state == "succeeded"
    assert done.loss[-1].step == 150


def test_a_slow_background_write_never_rewinds_the_live_status(bucket, monkeypatch):
    """The live writer persists an older snapshot after training moved on; that
    B2 write must not overwrite the newer in-memory status the page polls."""
    real_put_json = b2_bulk.put_json

    def slow_put_json(key, payload):
        time.sleep(0.2)
        return real_put_json(key, payload)

    monkeypatch.setattr(b2_bulk, "put_json", slow_put_json)
    prefix = records.report_prefix(RUN_ID)
    live = runs._LiveTrainWriter(_report("train"), prefix)
    for step in (10, 20):
        losses = [(s, 1.0 / s) for s in range(1, step + 1)]
        live({"step": step, "total": 50, "losses": losses, "items_per_second": 1.0, "device": "cpu"})
    live.close()
    assert records.get_status(prefix).step.startswith("step 20/50")


def test_succeeded_status_is_never_served_beside_the_live_report(bucket, monkeypatch, tmp_path):
    # Regression: the run page stops polling once the status says succeeded, so
    # the poll that first sees "succeeded" must already get the final report,
    # not the in-memory live snapshot (in-progress throughput, no epoch time).
    seen: dict = {}
    real_set_status = records.set_status

    def spy(prefix, state, *a, **k):
        real_set_status(prefix, state, *a, **k)
        if state == "succeeded":
            seen["at_success"] = reports.to_report(reports.read_report(RUN_ID))

    def fake_train(*_a, on_step, **_k):
        losses = [(s, 1.0 / s) for s in range(1, 41)]
        on_step({"step": 40, "total": 40, "losses": losses, "items_per_second": 172.0, "device": "cpu"})
        ckpt = tmp_path / "checkpoint.pt"
        ckpt.write_bytes(b"x")
        return {
            "device": "cpu", "steps": 40, "items": 40, "seconds": 1.0, "items_per_second": 151.0,
            "epoch_seconds": 14.5, "gpu_utilization": None, "losses": losses,
            "exactly_once": _once(), "checkpoint_path": ckpt, "dataset_len": 4,
            **_training_metrics(),
        }

    monkeypatch.setattr(records, "set_status", spy)
    monkeypatch.setattr(training, "train", fake_train)
    monkeypatch.setattr(reports, "upload_checkpoint", lambda run_id, _p: f"reports/{run_id}/checkpoint.pt")
    runs.run_job(_report("train", batch_size=64, num_workers=0, max_steps=40, full_epoch=True))

    final = seen["at_success"]
    assert final.task == "behavior_cloning"
    assert final.selected_epoch == 1
    assert final.held_out_mse == 0.125
    assert final.validation_loss_curve[0].loss == 0.25
    assert final.checkpoint_key == f"reports/{RUN_ID}/checkpoint.pt"
    assert final.items_per_second == 151.0
    assert final.training_epoch_seconds == 14.5
    assert final.exactly_once is not None


def test_train_wrap_up_after_the_last_step_advances_the_stage(bucket, monkeypatch, tmp_path):
    """Keep the loss curve visible during held-out evaluation and checkpoint upload."""
    seen: list[tuple[str, float]] = []
    prefix = records.report_prefix(RUN_ID)

    def snapshot() -> None:
        status = records.get_status(prefix)
        seen.append((status.step, status.progress))

    def fake_train(*_a, on_step, on_stage, **_k):
        losses = [(s, 1.0 / s) for s in range(1, 51)]
        on_step({"step": 50, "total": 50, "losses": losses, "items_per_second": 1.0, "device": "cpu"})
        on_stage("evaluating the selected checkpoint on held-out episodes", "cpu")
        assert reports.read_loss(RUN_ID)[-1].step == 50
        snapshot()
        ckpt = tmp_path / "checkpoint.pt"
        ckpt.write_bytes(b"x" * 2_000_000)
        return {
            "device": "cpu", "steps": 50, "items": 50, "seconds": 1.0, "items_per_second": 1.0,
            "epoch_seconds": None, "gpu_utilization": None, "losses": losses,
            "exactly_once": _once(), "checkpoint_path": ckpt, "dataset_len": 4,
            **_training_metrics(),
        }

    real_write_metrics, real_write_report = reports.write_metrics, reports.write_report

    def spy_metrics(*a):
        snapshot()
        return real_write_metrics(*a)

    def spy_upload(run_id, _p):
        snapshot()
        return f"reports/{run_id}/checkpoint.pt"

    def spy_report(run_id, data):
        if records.get_status(prefix).state == "running":
            snapshot()
        return real_write_report(run_id, data)

    monkeypatch.setattr(training, "train", fake_train)
    monkeypatch.setattr(reports, "write_metrics", spy_metrics)
    monkeypatch.setattr(reports, "upload_checkpoint", spy_upload)
    monkeypatch.setattr(reports, "write_report", spy_report)
    runs.run_job(_report("train", batch_size=64, num_workers=0, max_steps=50, full_epoch=False))

    steps = [s for s, _ in seen]
    wrap_up = steps[steps.index("train on fleet v1: evaluating the selected checkpoint on held-out episodes"):]
    assert wrap_up == [
        "train on fleet v1: evaluating the selected checkpoint on held-out episodes",
        "writing the loss metrics to B2",
        "uploading the checkpoint to B2 (2.0 MB)",
        "writing the run report to B2",
    ]
    # The bar never jumps back to the warm-up position once the steps filled it.
    progress = [p for s, p in seen if s in wrap_up]
    assert progress[0] >= 0.95 and progress == sorted(progress)


def test_benchmark_per_file_phase_shows_at_once_after_the_packed_epoch(bucket, monkeypatch):
    """The line held "cold packed epoch through LitData: 100%" ~15 s: worker
    shutdown, then the first ~6% of GETs were hidden by a 2-point throttle."""
    steps: list[str] = []
    real_set_status = records.set_status

    def spy(prefix, state, step, *a, **k):
        steps.append(step)
        return real_set_status(prefix, state, step, *a, **k)

    monkeypatch.setattr(records, "set_status", spy)
    tick = runs._bench_progress(records.report_prefix(RUN_ID))
    tick("packed", 0.5)
    tick("packed", 1.0)
    tick("per_object", 0.0)
    tick("per_object", 0.01)
    tick("per_object", 0.012)  # same whole percent: no new line
    assert steps == [
        "cold packed epoch through LitData: 50%",
        "cold packed epoch through LitData: 100%, stopping the DataLoader workers",
        "one GET per raw file: 0%",
        "one GET per raw file: 1%",
    ]


def test_train_bar_moves_through_the_fit_set_statistics_pass_and_epoch_one(bucket, monkeypatch, tmp_path):
    """The bar sat at 5% through the stream open, the statistics pass (a full ordered
    read of the packed steps) and epoch 1, then jumped to 80% at the first poll after it."""
    prefix = records.report_prefix(RUN_ID)
    progress: list[float] = []

    def fake_train(*_a, on_step, on_stage, **_k):
        on_stage("opening the ordered BridgeData stream", "mps")
        for n in (0, 320, 640, 960):
            on_stage(f"checking packed steps: {n} of 1,000 steps", "mps", n / 1000)
            progress.append(records.get_status(prefix).progress)
        on_stage("fitting epoch 1 on BridgeData steps", "mps")
        progress.append(records.get_status(prefix).progress)
        losses: list[tuple[int, float]] = []
        for step in (1, 2, 10, 20):
            losses = [(s, 1.0) for s in range(1, step + 1)]
            on_step({"step": step, "total": 200, "losses": losses, "items_per_second": 1.0, "device": "mps"})
            progress.append(records.get_status(prefix).progress)
        raise RuntimeError("stop after epoch 1 started")

    monkeypatch.setattr(training, "train", fake_train)
    with pytest.raises(RuntimeError):
        runs.run_job(_report("train", batch_size=64, num_workers=0, max_steps=200, full_epoch=False))

    statistics, steps = progress[:4], progress[5:]
    assert statistics == sorted(statistics) and statistics[0] == pytest.approx(0.05) and statistics[-1] > 0.2
    # Step 1 never moves the bar back below the statistics pass, and each step moves it on.
    assert progress == sorted(progress) and len(set(steps)) == len(steps)
