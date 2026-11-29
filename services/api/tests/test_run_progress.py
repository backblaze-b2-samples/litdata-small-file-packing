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


def test_run_benchmark_reports_each_phase(monkeypatch, tmp_path):
    calls: list[tuple[str, float]] = []
    manifest = [{"index": i, "keys": [f"k{i}a", f"k{i}b"], "sha256": ""} for i in range(4)]

    def fake_digest(*_a, on_items=None, **_k):
        for n in (2, 4):
            on_items(n)
        return {"pairs": [(i, "", True) for i in range(4)], "seconds": 1.0, "dataset_len": 4}

    def fake_get_many(keys, concurrency=32, counter=None, on_done=None):
        for n in range(1, len(keys) + 1):
            on_done(n)
        return [b"x"] * len(keys)

    monkeypatch.setattr(benchmark, "cache_dir_for", lambda *_a: tmp_path)
    monkeypatch.setattr(benchmark, "epoch_digest", fake_digest)
    monkeypatch.setattr(b2_bulk, "get_many", fake_get_many)
    benchmark.run_benchmark("fleet", 1, manifest, items=None, on_progress=lambda phase, f: calls.append((phase, f)))
    assert ("packed", 1.0) in calls and ("packed", 0.5) in calls
    assert ("per_object", 1.0) in calls and ("per_object", 0.125) in calls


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
        }

    monkeypatch.setattr(records, "set_status", spy)
    monkeypatch.setattr(training, "train", fake_train)
    monkeypatch.setattr(reports, "upload_checkpoint", lambda run_id, _p: f"reports/{run_id}/checkpoint.pt")
    runs.run_job(_report("train", batch_size=64, num_workers=0, max_steps=40, full_epoch=True))

    final = seen["at_success"]
    assert final.items_per_second == 151.0
    assert final.training_epoch_seconds == 14.5
    assert final.exactly_once is not None
