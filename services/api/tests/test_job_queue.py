"""The single job worker runs jobs one at a time, in order.

A queued job reports what it waits behind (queue position and the running
job), and a job switches to "running" the moment the worker picks it up, so the
UI never shows "waiting for the job worker" while the worker is busy on it.
"""

import threading
from pathlib import Path

import pytest

from app.repo import b2_bulk
from app.service import jobs, packing, records
from app.types.datasets import JobRef
from tests.fake_b2 import FakeBucket


@pytest.fixture
def bucket(monkeypatch):
    fake = FakeBucket().install(monkeypatch)
    with records._status_lock:
        records._live_status.clear()
    yield fake
    jobs.drain()


def _queue(prefix: str, ref: JobRef, fn, *args) -> None:
    records.set_status(prefix, "queued", "waiting for the job worker", 0.0)
    jobs.submit(fn, *args, prefix=prefix, ref=ref)


def test_queued_job_reports_position_and_the_running_job(bucket):
    release, started = threading.Event(), threading.Event()

    def blocker() -> None:
        started.set()
        release.wait(5)

    first = JobRef(kind="run", id="run-a", label="train run on fleet v1")
    _queue("p/a/", first, blocker)
    assert started.wait(5)
    _queue("p/b/", JobRef(kind="dataset", id="fleet", label="pack fleet v2"), lambda: None)
    _queue("p/c/", JobRef(kind="run", id="run-c", label="benchmark run on fleet v1"), lambda: None)

    b, c = records.get_status("p/b/"), records.get_status("p/c/")
    release.set()
    jobs.drain()

    assert (b.queue_position, b.waiting_behind) == (1, first)
    assert (c.queue_position, c.waiting_behind) == (2, first)
    assert records.get_status("p/c/").queue_position is None


def test_job_is_running_as_soon_as_the_worker_picks_it_up(bucket):
    seen: list[str] = []
    _queue("p/x/", JobRef(kind="run", id="x", label="x"), lambda: seen.append(records.get_status("p/x/").state))
    jobs.drain()
    assert seen == ["running"]


def test_new_version_marks_its_version_running_before_downloading(bucket, monkeypatch, tmp_path):
    manifest = ({"index": 0, "keys": ["litdata/raw/a.png"], "label": 0, "sha256": ""},)
    monkeypatch.setattr(records, "read_manifest", lambda _did: manifest)
    monkeypatch.setattr(jobs, "cache_root", lambda: tmp_path)
    states: list[str] = []
    monkeypatch.setattr(jobs, "_set_version", lambda _did, info: states.append(info["status"]))

    def fake_get_many(keys, concurrency=32, counter=None, on_done=None):
        states.append("download")
        return [b"x" for _ in keys]

    monkeypatch.setattr(b2_bulk, "get_many", fake_get_many)
    monkeypatch.setattr(jobs, "optimize_version", lambda *a, **k: {"version": 2, "chunk_count": 1, "status": "succeeded"})
    jobs.new_version_job("fleet", 2, "16MB", 1)
    assert states[:2] == ["running", "download"]


def test_optimize_progress_counts_items_packed_by_workers(tmp_path):
    progress = tmp_path / "progress"
    progress.mkdir()
    staging = tmp_path / "staging"
    (staging / "a").mkdir(parents=True)
    for ext in ("png", "npy", "json"):
        (staging / f"a/0.{ext}").write_bytes(b"{}")
    entry = {"index": 0, "keys": [f"a/0.{e}" for e in ("png", "npy", "json")], "label": 0, "sha256": ""}
    packing._packed_count = 0
    for _ in range(53):
        packing.pack_item(entry, "local", str(staging), progress_dir=str(progress))
    # Every packed item counts at once, so the last items never sit unreported.
    assert packing.items_packed(str(progress)) == 53
    assert packing.items_packed(str(Path(tmp_path / "missing"))) == 0


def test_pack_step_text_counts_items(bucket, monkeypatch, tmp_path):
    steps: list[str] = []
    real = records.set_status
    monkeypatch.setattr(records, "set_status", lambda p, s, step, *a, **k: (steps.append(step), real(p, s, step, *a, **k))[1])
    monkeypatch.setattr(jobs, "_set_version", lambda *_a: None)

    def fake_optimize(*_a, on_progress=None, **_k):
        on_progress(1000)
        return {"version": 1, "chunk_count": 2, "status": "succeeded"}

    monkeypatch.setattr(jobs, "optimize_version", fake_optimize)
    jobs._pack("fleet", 1, [{}] * 2000, "16MB", 1, source="local", staging=tmp_path)
    assert "packing v1 with LitData optimize: 1,000 of 2,000 items" in steps


def test_put_many_reports_each_uploaded_file(monkeypatch):
    monkeypatch.setattr(b2_bulk, "put_bytes", lambda *_a: None)
    monkeypatch.setattr(b2_bulk, "invalidate_listing", lambda: None)
    done: list[int] = []
    items = [(f"k{i}", b"x", "text/plain") for i in range(5)]
    assert b2_bulk.put_many(iter(items), concurrency=2, on_done=done.append) == 5
    assert done == [1, 2, 3, 4, 5]


def test_throttled_progress_updates_memory_every_call_and_b2_rarely(bucket, monkeypatch):
    writes: list[str] = []
    real = b2_bulk.put_json
    monkeypatch.setattr(b2_bulk, "put_json", lambda key, payload: (writes.append(key), real(key, payload))[1])
    status = jobs._Throttle("p/t/", "generating raw files")
    for i in range(1, 6):
        status(i / 10, f"generating raw files: {i} of 5 items")
    assert records.get_status("p/t/").step == "generating raw files: 5 of 5 items"
    assert len(writes) <= 1


def test_generation_reports_every_item(bucket, monkeypatch, tmp_path):
    steps: list[str] = []
    real = records.set_status
    monkeypatch.setattr(records, "set_status", lambda p, s, step, *a, **k: (steps.append(step), real(p, s, step, *a, **k))[1])
    monkeypatch.setattr(b2_bulk, "put_many", lambda items, concurrency=32, on_done=None: len(list(items)))
    record = {"dataset_id": "fleet", "item_count": 5, "robots": 1, "sessions_per_robot": 1, "seed": 7}
    jobs.generate_synthetic(record, tmp_path)
    assert "generating raw files: 1 of 5 items" in steps
    assert "generating raw files: 5 of 5 items" in steps


def test_pack_step_says_so_when_every_item_is_packed(bucket, monkeypatch, tmp_path):
    steps: list[str] = []
    real = records.set_status
    monkeypatch.setattr(records, "set_status", lambda p, s, step, *a, **k: (steps.append(step), real(p, s, step, *a, **k))[1])
    monkeypatch.setattr(jobs, "_set_version", lambda *_a: None)

    def fake_optimize(*_a, on_progress=None, **_k):
        on_progress(2000)
        return {"version": 1, "chunk_count": 2, "status": "succeeded"}

    monkeypatch.setattr(jobs, "optimize_version", fake_optimize)
    jobs._pack("fleet", 1, [{}] * 2000, "16MB", 1, source="local", staging=tmp_path)
    assert any(s.startswith("packing v1 with LitData optimize: all 2,000 items packed") for s in steps), steps


def test_put_many_counts_finished_uploads_even_while_an_earlier_one_is_slow(monkeypatch):
    others_counted = threading.Event()
    counted_in_time: list[bool] = []

    def put_bytes(key, *_a):
        if key == "k0":  # a slow upload must not hold back the count of the ones already done
            counted_in_time.append(others_counted.wait(2))

    monkeypatch.setattr(b2_bulk, "put_bytes", put_bytes)
    monkeypatch.setattr(b2_bulk, "invalidate_listing", lambda: None)

    def on_done(n: int) -> None:
        if n == 4:
            others_counted.set()

    b2_bulk.put_many(iter([(f"k{i}", b"x", "t") for i in range(5)]), concurrency=5, on_done=on_done)
    assert counted_in_time == [True]
