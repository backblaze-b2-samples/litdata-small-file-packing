"""The single job worker runs jobs one at a time, in order.

A queued job reports what it waits behind (queue position and the running
job), and a job switches to "running" the moment the worker picks it up, so the
UI never shows "waiting for the job worker" while the worker is busy on it.
"""

import threading

import pytest

from app.repo import b2_bulk
from app.service import jobs, records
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


def test_new_version_marks_its_version_running_before_downloading(bucket, monkeypatch, tmp_path, staged_rlds):
    manifest = staged_rlds.manifest
    monkeypatch.setattr(records, "read_manifest", lambda _did: manifest)
    monkeypatch.setattr(jobs, "cache_root", lambda: tmp_path)
    states: list[str] = []
    monkeypatch.setattr(jobs, "_set_version", lambda _did, info: states.append(info["status"]))

    def fake_get_many(keys, **kwargs):
        states.append("download")
        return [(staged_rlds.staging / key).read_bytes() for key in keys]

    monkeypatch.setattr(b2_bulk, "get_many", fake_get_many)
    monkeypatch.setattr(jobs, "optimize_version", lambda *a, **k: {"version": 2, "chunk_count": 1, "status": "succeeded"})
    jobs.new_version_job("rlds-sample", 2, "16MB", 1)
    assert states[:2] == ["running", "download"]


def test_pack_step_text_counts_items(bucket, monkeypatch, tmp_path):
    steps: list[str] = []
    real = records.set_status
    monkeypatch.setattr(records, "set_status", lambda p, s, step, *a, **k: (steps.append(step), real(p, s, step, *a, **k))[1])
    monkeypatch.setattr(jobs, "_set_version", lambda *_a: None)

    def fake_optimize(*_a, on_progress=None, **_k):
        on_progress(1000)
        return {"version": 1, "chunk_count": 2, "status": "succeeded"}

    monkeypatch.setattr(jobs, "optimize_version", fake_optimize)
    jobs.pack_version("fleet", 1, [{}] * 2000, "16MB", 1, staging=tmp_path)
    assert "packing v1 with LitData: 1,000 of 2,000 items" in steps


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


@pytest.mark.parametrize("source", ["synthetic", "b2"])
async def test_retired_creation_modes_never_enter_queue(client, bucket, monkeypatch, source):
    submitted = []
    monkeypatch.setattr(jobs, "submit", lambda *args, **kwargs: submitted.append(args))
    response = await client.post("/datasets", json={
        "name": "Legacy demo", "source": source, "raw_prefix": "litdata/raw/existing/",
    })
    assert response.status_code == 422
    assert not submitted and not bucket.objects


def test_pack_step_says_so_when_every_item_is_packed(bucket, monkeypatch, tmp_path):
    steps: list[str] = []
    real = records.set_status
    monkeypatch.setattr(records, "set_status", lambda p, s, step, *a, **k: (steps.append(step), real(p, s, step, *a, **k))[1])
    monkeypatch.setattr(jobs, "_set_version", lambda *_a: None)

    def fake_optimize(*_a, on_progress=None, on_upload=None, **_k):
        on_progress(2000)
        on_upload(1, 2)
        return {"version": 1, "chunk_count": 2, "status": "succeeded"}

    monkeypatch.setattr(jobs, "optimize_version", fake_optimize)
    jobs.pack_version("fleet", 1, [{}] * 2000, "16MB", 1, staging=tmp_path)
    assert any(s.startswith("packing v1 with LitData: all 2,000 items packed") for s in steps), steps
    # The chunks are uploaded after packing: the text counts them instead of claiming the last one.
    assert "packing v1 with LitData: uploading chunk 1 of 2 to B2" in steps
    assert not any("last chunk" in s for s in steps), steps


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


async def test_dataset_create_uses_default_raw_upload_concurrency(client, bucket, monkeypatch, tmp_path):
    from tests.bridge_fixture import install_rlds_catalog

    install_rlds_catalog(monkeypatch, tmp_path, shard_count=1)
    monkeypatch.setattr(jobs, "cache_root", lambda: tmp_path)
    monkeypatch.setenv("RLDS_UPLOAD_CONCURRENCY", "4")
    put_many = b2_bulk.put_many
    uploads = []

    def track_uploads(items, *, concurrency, on_done):
        uploads.append(concurrency)
        return put_many(items, concurrency=concurrency, on_done=on_done)

    monkeypatch.setattr(b2_bulk, "put_many", track_uploads)
    response = await client.post("/datasets", json={
        "name": "Concurrency fixture", "source": "bridgedata", "shard_count": 1,
    })
    assert response.status_code == 202
    jobs.drain()
    dataset = await client.get("/datasets/concurrency-fixture")
    assert dataset.json()["status"]["state"] == "succeeded"
    assert uploads == [32]


async def test_queued_bridge_import_reports_sanitized_access_denied(client, bucket, monkeypatch, tmp_path, caplog):
    from botocore.exceptions import ClientError

    from app.repo.b2_errors import storage_operation
    from tests.bridge_fixture import install_rlds_catalog

    pins = install_rlds_catalog(monkeypatch, tmp_path)
    monkeypatch.setattr(jobs, "cache_root", lambda: tmp_path)
    records.read_manifest.cache_clear()
    private = "bucket-private key-private endpoint-private request-private raw-provider-text"
    refused = []

    def put_bytes(key, body, content_type):
        if content_type == "image/jpeg":
            prefix = key.rsplit("/", 1)[0] + "/"
            refused.append(prefix)
            with storage_operation("put_object", prefix):
                raise ClientError({"Error": {"Code": "AccessDenied", "Message": private}}, "PutObject")
        bucket.put_bytes(key, body, content_type)

    monkeypatch.setattr(b2_bulk, "put_bytes", put_bytes)
    result = await client.post("/datasets", json={"name": "Denied Bridge", "source": "bridgedata"})
    assert result.status_code == 202
    jobs.drain()
    status = (await client.get("/datasets/denied-bridge")).json()["status"]
    assert status["state"] == "failed"
    assert status["error"]["prefix"] in refused
    assert status["error"]["prefix"].startswith("litdata/raw/bridgedata/denied-bridge/")
    assert status["error"]["selected_count"] == sum(pin.steps for pin in pins)
    assert "docs/setup-b2.md" in status["error"]["message"]
    assert all(part not in str(status) + caplog.text for part in private.split())


@pytest.mark.parametrize("root, allowed", [(None, None), ("scope/", "other/"), ("scope", "scope"), ("/", "/")])
def test_bridge_probe_refuses_unconfined_prefix_before_storage(bucket, monkeypatch, tmp_path, root, allowed):
    from scripts.litpack import main

    for name, value in (("SAMPLE_ROOT_PREFIX", root), ("ALLOWED_KEY_PREFIX", allowed)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    report = tmp_path / "report.json"
    assert main(["bridge-probe", "--shard-count", "1", "--report", str(report)]) == 1
    assert not bucket.objects and '"error"' in report.read_text()


@pytest.mark.parametrize("failure", ["access-denied", "partial-write"])
async def test_queued_rlds_upload_failure_leaves_no_ready_state(client, bucket, monkeypatch, tmp_path, caplog, failure):
    from botocore.exceptions import ClientError

    from app.repo import bridgedata
    from app.repo.b2_errors import storage_operation
    from app.service import datasets
    from app.types.datasets import DatasetCreate
    from tests.bridge_fixture import patch_placeholder, pinned_step_shard

    queue = getattr(datasets, "queue_rlds_dataset", None)
    assert callable(queue), "per-step RLDS staging is missing from the dataset queue"
    patch_placeholder(monkeypatch)
    path = tmp_path / "fixture.tfrecord"
    shard = pinned_step_shard(path)
    path.rename(tmp_path / f"{shard.sha256}.tfrecord")
    download_shard = bridgedata.download_shard
    monkeypatch.setattr(bridgedata, "load_shard_catalog", lambda: (shard,))
    monkeypatch.setattr(bridgedata, "download_shard", lambda pin, **kw: download_shard(pin, cache_dir=tmp_path, **kw))
    monkeypatch.setattr(jobs, "cache_root", lambda: tmp_path)
    dataset_id = "queued-rlds"
    raw_prefix = records.bridge_raw_prefix(dataset_id)
    refused = raw_prefix + "00007/00000/0000/"
    private = "private-provider-response"

    def put_bytes(key, body, content_type):
        if key == refused + "step.json":
            code = "AccessDenied" if failure == "access-denied" else "InternalError"
            with storage_operation("put_object", refused):
                raise ClientError({"Error": {"Code": code, "Message": private}}, "PutObject")
        bucket.put_bytes(key, body, content_type)

    monkeypatch.setattr(b2_bulk, "put_bytes", put_bytes)
    packed = []
    _, future = queue(DatasetCreate(name="Queued RLDS", source="bridgedata", shard_count=1), lambda *args: packed.append(args))
    future.result(timeout=5)
    response = await client.get(f"/datasets/{dataset_id}")
    assert response.status_code == 200
    dataset = response.json()
    status = dataset["status"]
    assert dataset["raw_prefix"] == raw_prefix and dataset["item_count"] == 0
    assert status["state"] == dataset["versions"][0]["status"] == "failed"
    if failure == "access-denied":
        assert status["error"]["prefix"] == refused
        assert status["error"]["selected_count"] == 4
        assert "docs/setup-b2.md" in status["error"]["message"]
    else:
        assert status["error"] is None
        assert "B2 put_object failed" in status["message"]
        assert any(key.startswith(raw_prefix) for key in bucket.objects)
    assert private not in str(status) + caplog.text
    assert not packed
    for key in (records.manifest_key(dataset_id), records.index_key(dataset_id, 1), records.version_key(dataset_id, 1)):
        assert key not in bucket.objects
    assert not any(p.is_file() for p in (tmp_path / "staging").rglob("*"))

    sibling = raw_prefix.rstrip("/") + "-sibling/keep"
    bucket.put_bytes(sibling, b"keep")
    assert (await client.delete(f"/datasets/{dataset_id}")).status_code == 200
    assert bucket.objects == {sibling: b"keep"}
