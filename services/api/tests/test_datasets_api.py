"""Dataset and run routes end to end through the service layer, with B2 faked in memory."""

import pytest

from app.service import jobs, records
from app.service.benchmark import packed_requests
from tests.fake_b2 import FakeBucket


@pytest.fixture
def bucket(monkeypatch):
    fake = FakeBucket().install(monkeypatch)
    monkeypatch.setattr(jobs, "submit", lambda *a, **k: None)
    records.read_manifest.cache_clear()
    with records._status_lock:
        records._live_status.clear()
    yield fake


def _create(client, **over):
    body = {"name": "Warehouse Fleet A", "item_count": 500, "robots": 2, "sessions_per_robot": 2, **over}
    return client.post("/datasets", json=body)


def _mark_ready(fake, did="warehouse-fleet-a"):
    def change(r):
        r["versions"][0].update(status="succeeded", chunk_count=2, item_count=4)
    records.update_dataset(did, change)
    records.set_status(records.dataset_prefix(did), "succeeded", "ready", 1.0)
    fake.put_json(records.index_key(did, 1), {"chunks": [{"filename": "chunk-0-0.bin", "chunk_size": 3}, {"filename": "chunk-1-0.bin", "chunk_size": 1}]})
    fake.put_bytes(records.index_key(did, 1).replace("index.json", "chunk-0-0.bin"), b"x" * 10)


async def test_create_list_get_patch(client, bucket):
    resp = await _create(client)
    assert resp.status_code == 202
    data = resp.json()
    assert data["dataset_id"] == "warehouse-fleet-a"
    assert data["status"]["state"] == "queued"
    assert data["raw_prefix"] == "litdata/raw/warehouse-fleet-a-r"
    assert data["versions"][0]["uri"].endswith("/litdata/optimized/warehouse-fleet-a/v1")

    listed = (await client.get("/datasets")).json()
    assert [d["dataset_id"] for d in listed["items"]] == ["warehouse-fleet-a"]

    patched = await client.patch("/datasets/warehouse-fleet-a", json={"description": "dock 3"})
    assert patched.status_code == 200 and patched.json()["description"] == "dock 3"
    assert (await client.get("/datasets/nope")).status_code == 404


async def test_duplicate_name_conflicts(client, bucket):
    await _create(client)
    assert (await _create(client)).status_code == 409


async def test_finite_fields_reject_free_values(client, bucket):
    assert (await _create(client, item_count=1234)).status_code == 422
    assert (await _create(client, chunk_bytes="1GB")).status_code == 422


async def test_b2_source_raw_prefix_must_sit_inside_raw_root(client, bucket):
    bad = await _create(client, source="b2", raw_prefix="other-app/raw/")
    assert bad.status_code == 400
    ok = await _create(client, name="adopted", source="b2", raw_prefix="litdata/raw/fleet-x-r01")
    assert ok.status_code == 202 and ok.json()["raw_prefix"] == "litdata/raw/fleet-x-r01/"


async def test_delete_is_prefix_scoped(client, bucket):
    await _create(client)
    _mark_ready(bucket)
    bucket.put_bytes("litdata/raw/warehouse-fleet-a-r01/s001/0000000.png", b"p")
    bucket.put_bytes("litdata/raw/warehouse-fleet-a-rover-r01/s001/0000000.png", b"keep")
    bucket.put_bytes("other-app/file.txt", b"keep")
    resp = await client.delete("/datasets/warehouse-fleet-a")
    assert resp.status_code == 200 and resp.json()["deleted_objects"] >= 3
    assert sorted(bucket.objects) == ["litdata/raw/warehouse-fleet-a-rover-r01/s001/0000000.png", "other-app/file.txt"]


async def test_delete_refused_while_job_runs(client, bucket):
    await _create(client)
    assert (await client.delete("/datasets/warehouse-fleet-a")).status_code == 409


async def test_chunk_explorer_ranges(client, bucket):
    await _create(client)
    _mark_ready(bucket)
    chunks = (await client.get("/datasets/warehouse-fleet-a/versions/1/chunks")).json()
    assert [(c["first_item"], c["last_item"]) for c in chunks["chunks"]] == [(0, 2), (3, 3)]
    assert chunks["chunks"][0]["size_bytes"] == 10


async def test_runs_need_a_ready_version_and_report_lifecycle(client, bucket):
    await _create(client)
    run = {"dataset_id": "warehouse-fleet-a", "version": 1, "kind": "train"}
    assert (await client.post("/runs", json=run)).status_code == 400
    _mark_ready(bucket)
    created = await client.post("/runs", json=run)
    assert created.status_code == 202
    run_id = created.json()["run_id"]
    report = (await client.get(f"/runs/{run_id}")).json()
    assert report["config"]["batch_size"] == 64 and report["loss"] == []
    assert (await client.get(f"/runs/{run_id}/checkpoint")).status_code == 404
    assert [r["run_id"] for r in (await client.get("/runs")).json()["items"]] == [run_id]
    assert (await client.delete(f"/runs/{run_id}")).status_code == 409


async def test_stats_totals(client, bucket):
    await _create(client)
    _mark_ready(bucket)
    stats = (await client.get("/datasets/stats")).json()
    assert stats["datasets"] == 1 and stats["items"] == 500 and stats["chunks"] == 2
    assert stats["bytes"] > 0


def test_packed_request_accounting(tmp_path):
    (tmp_path / "index.json").write_bytes(b"{}")
    (tmp_path / "chunk-0-0.bin").write_bytes(b"x" * 100)
    (tmp_path / "chunk-0-1.bin").write_bytes(b"x" * (9 * 1024 * 1024))
    (tmp_path / "chunk-0-1.bin.lock").write_bytes(b"")
    requests, nbytes, files = packed_requests(tmp_path)
    assert files == 2
    assert requests == 1 + 2 + 3  # index GET, small chunk, 9 MiB chunk split into two 8 MiB parts
    assert nbytes == 2 + 100 + 9 * 1024 * 1024


def test_bulk_delete_retries_throttling(monkeypatch):
    """B2 answers SlowDown after a large bulk run; the delete must back off and finish."""
    from botocore.exceptions import ClientError

    from app.repo import b2_bulk

    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise ClientError({"Error": {"Code": "SlowDown", "Message": "slow down"}}, "DeleteObjects")
        return "ok"

    monkeypatch.setattr(b2_bulk.time, "sleep", lambda _s: None)
    assert b2_bulk._with_backoff(flaky) == "ok" and calls["n"] == 3

    def denied():
        raise ClientError({"Error": {"Code": "AccessDenied", "Message": "no"}}, "DeleteObjects")

    with pytest.raises(ClientError):
        b2_bulk._with_backoff(denied)


async def test_failed_create_marks_v1_failed_too(client, bucket, monkeypatch):
    """A create job that fails before packing must not leave v1 'queued' forever."""
    await _create(client)
    record = records.read_dataset("warehouse-fleet-a")

    def boom(*_a, **_k):
        raise RuntimeError("generator crashed")

    monkeypatch.setattr(jobs, "generate_synthetic", boom)
    with pytest.raises(RuntimeError):
        jobs.create_dataset_job(record, "16MB", 1)
    data = (await client.get("/datasets/warehouse-fleet-a")).json()
    assert data["status"]["state"] == "failed"
    assert [(v["version"], v["status"]) for v in data["versions"]] == [(1, "failed")]


async def test_new_version_returns_202_before_its_b2_bookkeeping(client, bucket, monkeypatch):
    """The 'Pack version' dialog waited ~8 s on B2 writes made before the 202.
    The queued row is now written off the request path; a second click while
    queued still conflicts."""
    import threading
    import time

    from app.service import datasets

    await _create(client)
    _mark_ready(bucket)
    release = threading.Event()
    real_update = records.update_dataset

    def slow_update(*args):
        release.wait(5)
        return real_update(*args)

    monkeypatch.setattr(records, "update_dataset", slow_update)
    started = time.monotonic()
    resp = await client.post("/datasets/warehouse-fleet-a/versions", json={})
    assert resp.status_code == 202 and resp.json()["version"] == 2
    assert time.monotonic() - started < 2
    got = (await client.get("/datasets/warehouse-fleet-a")).json()
    assert got["status"]["state"] == "queued"
    assert (await client.post("/datasets/warehouse-fleet-a/versions", json={})).status_code == 409

    release.set()
    datasets._bookkeeping.submit(lambda: None).result(timeout=5)
    versions = records.read_dataset("warehouse-fleet-a")["versions"]
    assert [(v["version"], v["status"]) for v in versions] == [(1, "succeeded"), (2, "queued")]


async def test_manifest_write_after_the_upload_has_its_own_stage(client, bucket, monkeypatch):
    """After "uploading raw files to B2: 6,000 of 6,000 files" the job writes the
    manifest (one B2 PUT) before packing; the line sat unchanged ~17 s there."""
    await _create(client)
    record = records.read_dataset("warehouse-fleet-a")
    prefix = records.dataset_prefix("warehouse-fleet-a")
    seen: list[str] = []

    monkeypatch.setattr(jobs, "generate_synthetic", lambda *_a: [{"index": 0, "keys": [], "label": 0, "sha256": ""}])
    monkeypatch.setattr(records, "write_manifest", lambda *_a: seen.append(records.get_status(prefix).step))
    monkeypatch.setattr(jobs, "_pack", lambda *_a, **_k: None)
    jobs.create_dataset_job(record, "16MB", 1)
    assert seen == ["writing the item manifest to B2 (1 items)"]


@pytest.mark.parametrize("failure", [None, "download", "digest", "index"])
async def test_bridge_import_publishes_only_complete_versions(client, monkeypatch, tmp_path, failure):
    from hashlib import sha256

    from litdata import StreamingDataset

    from app.repo import b2_bulk
    from tests.bridge_fixture import BridgeFixture, jpeg

    fake = FakeBucket().install(monkeypatch)
    records.read_manifest.cache_clear()
    monkeypatch.setattr(jobs, "cache_root", lambda: tmp_path)
    bridge = BridgeFixture(tmp_path / "digests")
    first, second, *_ = bridge.frames
    bridge.install(monkeypatch)
    if failure == "download":
        bridge.statuses[second] = [404]
    if failure == "digest":
        bridge.frames[second] = jpeg(201)
    published_types = {}

    def put_bytes(key, body, content_type):
        if failure == "index" and key.endswith("/index.json"):
            raise RuntimeError("Index upload failed")
        fake.put_bytes(key, body, content_type)
        published_types[key] = content_type

    monkeypatch.setattr(b2_bulk, "put_bytes", put_bytes)
    response = await client.post("/datasets", json={"name": "Bridge sample", "source": "bridgedata"})
    assert response.status_code == 202
    jobs.drain()
    result = (await client.get("/datasets/bridge-sample")).json()
    if failure:
        assert result["status"]["state"] == result["versions"][0]["status"] == "failed"
        assert records.version_key("bridge-sample", 1) not in fake.objects
        assert "private upstream text" not in str(result)
        if failure == "index":
            assert result["status"]["message"] == "Index upload failed"
            assert records.manifest_key("bridge-sample") in fake.objects
            assert any(key.endswith(".bin") for key in fake.objects)
        else:
            assert records.manifest_key("bridge-sample") not in fake.objects
            assert not any(key.startswith(result["raw_prefix"]) for key in fake.objects)
        return

    assert result["status"]["state"] == result["versions"][0]["status"] == "succeeded"
    assert result["item_count"] == len(bridge.frames) == 5
    manifest = records.read_manifest("bridge-sample")
    first_entry = manifest[0]
    assert first_entry == {
        "index": 0, "upstream_path": first, "episode": first.split("/images0/")[0],
        "step": 0, "task": "fold the cloth", "raw_key": result["raw_prefix"] + first,
        "byte_size": len(bridge.frames[first]), "sha256": sha256(bridge.frames[first]).hexdigest(),
    }
    for entry in manifest:
        key = entry["raw_key"]
        assert published_types[key] == "image/jpeg"
        assert fake.objects[key] == bridge.frames[entry["upstream_path"]]
    index_key = records.index_key("bridge-sample", 1)
    index = fake.get_json(index_key)
    assert index["config"]["data_format"] == ["bytes", "int", "str", "str", "int", "str", "str", "int", "str"]
    local = tmp_path / "roundtrip"
    local.mkdir()
    for obj in fake.list_prefix(index_key.removesuffix("index.json")):
        filename = obj["Key"].rsplit("/", 1)[-1]
        (local / filename).write_bytes(fake.objects[obj["Key"]])
    packed = StreamingDataset(input_dir=str(local), shuffle=False)[0]
    assert packed == {"image": bridge.frames[first], **first_entry}

    fake.put_bytes(f"{result['raw_prefix'].rstrip('/')}-sibling/keep", b"keep")
    assert (await client.delete("/datasets/bridge-sample")).status_code == 200
    assert sorted(fake.objects) == [f"{result['raw_prefix'].rstrip('/')}-sibling/keep"]
