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
    body = {"name": "Warehouse Fleet A", "source": "bridgedata", **over}
    return client.post("/datasets", json=body)


def _mark_ready(fake, did="warehouse-fleet-a"):
    def change(r):
        r["item_count"] = 4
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
    assert data["raw_prefix"] == "litdata/raw/bridgedata/warehouse-fleet-a/"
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


@pytest.mark.parametrize("body", [
    {"source": "synthetic", "item_count": 500},
    {"source": "b2", "raw_prefix": "litdata/raw/existing/"},
])
async def test_retired_creation_modes_rejected(client, bucket, body):
    response = await client.post("/datasets", json={"name": "Legacy demo", **body})
    assert response.status_code == 422
    assert response.json()["detail"][0]["msg"] == "Input should be 'bridgedata'"
    assert not bucket.objects


async def test_dataset_create_requires_explicit_bridge_source(client, bucket):
    response = await client.post("/datasets", json={"name": "Legacy implicit source"})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "source"]
    assert response.json()["detail"][0]["msg"] == "Field required"
    assert not bucket.objects


@pytest.mark.parametrize("source", ["synthetic", "b2"])
async def test_old_records_allow_only_owned_deletion(client, bucket, source):
    did = "warehouse-fleet-a"
    record = {
        "dataset_id": did, "name": did, "description": "", "source": source,
        "raw_prefix": f"litdata/raw/{did}-r" if source == "synthetic" else "litdata/raw/existing/",
        "item_count": 2, "robots": 1, "sessions_per_robot": 1, "seed": 7, "labels": [],
        "created_at": records.now().isoformat(),
        "versions": [jobs.queued_version(did, 1, "16MB")],
    }
    records.write_dataset(record)
    _mark_ready(bucket)
    owned = f"litdata/raw/{did}-r01/owned.png"
    retained = [f"litdata/raw/{did}-r02/keep.png", "litdata/raw/existing/keep.png", "other-app/file.txt"]
    for key in (owned, *retained):
        bucket.put_bytes(key, b"fixture")
    path = f"/datasets/{did}"
    assert (await client.get(path)).status_code == 200
    for method, endpoint, body in [
        ("PATCH", path, {"description": "edit"}),
        ("POST", path + "/versions", {}),
        ("GET", path + "/versions/1/chunks", None),
        ("GET", path + "/raw", None),
        ("GET", path + "/versions/1/items/0", None),
        ("POST", "/runs", {"dataset_id": did, "version": 1}),
    ]:
        assert (await client.request(method, endpoint, json=body)).status_code == 409
    resp = await client.delete(path)
    assert resp.status_code == 200
    assert sorted(bucket.objects) == sorted(retained + ([owned] if source == "b2" else []))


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
    assert stats["datasets"] == 1 and stats["items"] == 4 and stats["chunks"] == 2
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


@pytest.mark.parametrize("failure", [None, "download", "digest", "index"])
async def test_bridge_import_publishes_only_complete_versions(client, monkeypatch, tmp_path, failure):
    from hashlib import sha256

    from litdata import StreamingDataset

    from app.repo import b2_bulk
    from tests.bridge_fixture import install_rlds_catalog

    fake = FakeBucket().install(monkeypatch)
    records.read_manifest.cache_clear()
    monkeypatch.setattr(jobs, "cache_root", lambda: tmp_path)
    pins = install_rlds_catalog(monkeypatch, tmp_path)
    cache_path = tmp_path / f"{pins[1].sha256}.tfrecord"
    if failure == "download":
        from app.repo import bridgedata

        fetch = bridgedata.download_shard

        def download(pin, **kwargs):
            if pin == pins[1]:
                raise bridgedata.BridgeDataError("BridgeData shard download failed")
            return fetch(pin, **kwargs)

        monkeypatch.setattr(bridgedata, "download_shard", download)
    if failure == "digest":
        from app.repo import bridgedata

        body = cache_path.read_bytes()
        cache_path.write_bytes(bytes([body[0] ^ 1]) + body[1:])
        fetch = bridgedata.download_shard
        monkeypatch.setattr(bridgedata, "download_shard", lambda pin, **_: fetch(pin, allow_download=False))
    published_types = {}
    manifest_stages = []
    write_manifest = records.write_manifest

    def observe_manifest(dataset_id, manifest):
        status = records.get_status(records.dataset_prefix(dataset_id))
        manifest_stages.append(status.step)
        write_manifest(dataset_id, manifest)

    monkeypatch.setattr(records, "write_manifest", observe_manifest)
    steps: list[str] = []
    set_status = records.set_status
    monkeypatch.setattr(
        records, "set_status", lambda p, s, step, *a, **k: (steps.append(step), set_status(p, s, step, *a, **k))[1],
    )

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
    assert result["item_count"] == sum(pin.steps for pin in pins) == 12
    assert manifest_stages == ["writing the step manifest to B2 (12 steps)"]
    manifest = records.read_manifest("bridge-sample")
    # The two long stages count real work instead of holding one fixed line.
    objects = sum(1 + len(entry["cameras"]) for entry in manifest)
    assert f"uploading BridgeData RLDS objects to B2: {objects:,} of {objects:,} objects" in steps
    chunks = result["versions"][0]["chunk_count"]
    assert f"packing v1 with LitData: uploading chunk {chunks:,} of {chunks:,} to B2" in steps
    assert not any("last chunk and index" in step for step in steps)
    assert [entry["shard"] for entry in manifest] == [pin.name for pin in pins for _ in range(pin.steps)]
    first = manifest[0]
    assert (first["index"], first["episode"], first["step"], first["record"]) == (0, f"{pins[0].name}#0", 0, 0)
    for entry in manifest:
        assert published_types[entry["step_json"]["key"]] == "application/json"
        for camera in entry["cameras"]:
            key = camera["key"]
            assert published_types[key] == "image/jpeg"
            assert sha256(fake.objects[key]).hexdigest() == camera["sha256"]
    index_key = records.index_key("bridge-sample", 1)
    index = fake.get_json(index_key)
    assert index["config"]["types"]["state_0"] == "float"
    local = tmp_path / "roundtrip"
    local.mkdir()
    for obj in fake.list_prefix(index_key.removesuffix("index.json")):
        filename = obj["Key"].rsplit("/", 1)[-1]
        (local / filename).write_bytes(fake.objects[obj["Key"]])
    packed = StreamingDataset(input_dir=str(local), shuffle=False)[0]
    assert packed["image_0"] == fake.objects[first["cameras"][0]["key"]]
    assert packed["episode"] == first["episode"] and packed["checksum"] == first["checksum"]

    fake.put_bytes(f"{result['raw_prefix'].rstrip('/')}-sibling/keep", b"keep")
    assert (await client.delete("/datasets/bridge-sample")).status_code == 200
    assert sorted(fake.objects) == [f"{result['raw_prefix'].rstrip('/')}-sibling/keep"]


@pytest.mark.parametrize("case", ["complete", "sibling-key", "bad-role", "changed-bytes", "short-upload"])
def test_rlds_stage_and_upload_objects(bucket, monkeypatch, tmp_path, case):
    from hashlib import sha256

    from app.repo import b2_bulk
    from app.service import bridge_import
    from tests.bridge_fixture import patch_placeholder, pinned_step_shard, rlds_jpeg

    upload = getattr(bridge_import, "upload_rlds_steps", None)
    assert callable(upload), "verified per-step RLDS upload is missing"
    patch_placeholder(monkeypatch)
    path = tmp_path / "fixture.tfrecord"
    shard = pinned_step_shard(path)
    dataset_id = "test-rlds"
    raw_prefix = records.bridge_raw_prefix(dataset_id)
    staging = tmp_path / "staging"
    manifest = bridge_import.stage_rlds_steps(((shard, path),), dataset_id, staging, lambda _: None)
    seen_types = {}

    def capture(key, body, content_type):
        bucket.put_bytes(key, body, content_type)
        seen_types[key] = content_type

    monkeypatch.setattr(b2_bulk, "put_bytes", capture)
    match = "invalid object key"
    if case == "sibling-key":
        manifest[-1]["step_json"]["key"] = raw_prefix.rstrip("/") + "-sibling/step.json"
    elif case == "bad-role":
        manifest[-1]["cameras"][0]["key"] = manifest[-1]["step_json"]["key"]
    elif case == "changed-bytes":
        staged_json = staging / manifest[-1]["step_json"]["key"]
        body = staged_json.read_bytes()
        staged_json.write_bytes(b"[" + body[1:])
        match = "SHA-256"
    elif case == "short-upload":
        def short_upload(items, **_):
            bucket.put_bytes(*next(iter(items)))
            return 1

        monkeypatch.setattr(b2_bulk, "put_many", short_upload)
        match = "incomplete"

    if case != "complete":
        with pytest.raises((ValueError, RuntimeError), match=match):
            upload(manifest, dataset_id, staging, lambda *_: None)
        assert len(bucket.objects) == (1 if case == "short-upload" else 0)
        assert records.manifest_key(dataset_id) not in bucket.objects
        return

    progress = []
    result = upload(manifest, dataset_id, staging, lambda n, _total: progress.append(n))
    expected_types = {}
    expected_cameras = [(16, 128), (64, 96), (16, 96, 128, 224), (64,)]
    for entry, values in zip(manifest, expected_cameras, strict=True):
        meta = entry["step_json"]
        expected_types[meta["key"]] = "application/json"
        assert bucket.objects[meta["key"]] == (staging / meta["key"]).read_bytes()
        for camera, value in zip(entry["cameras"], values, strict=True):
            expected_types[camera["key"]] = "image/jpeg"
            assert bucket.objects[camera["key"]] == rlds_jpeg(value)
        for obj in [meta, *entry["cameras"]]:
            body = bucket.objects[obj["key"]]
            assert (len(body), sha256(body).hexdigest()) == (obj["size"], obj["sha256"])
    assert seen_types == expected_types
    assert set(bucket.objects) == set(expected_types)
    assert result.objects == len(progress) == len(expected_types) == 13
    assert result.bytes == sum(map(len, bucket.objects.values()))
    records.write_manifest(dataset_id, manifest)
    assert records.read_manifest(dataset_id) == tuple(manifest)


@pytest.mark.parametrize("count,status", [(1, 202), (0, 422), (4, 400)])
async def test_dataset_create_accepts_leading_catalog_shard_count(client, bucket, count, status):
    response = await _create(client, shard_count=count)
    assert response.status_code == status, response.text


async def test_legacy_loose_jpeg_manifest_rejected_but_dataset_deletable(client, bucket):
    await _create(client)
    _mark_ready(bucket)
    records.write_manifest("warehouse-fleet-a", [{"index": 0, "raw_key": "old.jpg", "upstream_path": "old.jpg"}])
    response = await client.post("/datasets/warehouse-fleet-a/versions", json={})
    assert response.status_code == 409, response.text
    assert "loose-JPEG" in response.json()["detail"]
    assert (await client.delete("/datasets/warehouse-fleet-a")).status_code == 200
