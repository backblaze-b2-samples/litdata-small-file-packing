"""BridgeData repacking stages verified raw JPEGs before writing new chunks."""

import pytest

from app.repo import b2_bulk
from app.service import jobs, records
from tests.fake_b2 import FakeBucket


def _objects(manifest):
    return [obj for entry in manifest for obj in [entry["step_json"], *entry["cameras"]]]


@pytest.fixture
def bucket(monkeypatch, tmp_path, staged_rlds):
    fake = FakeBucket().install(monkeypatch)
    for obj in _objects(staged_rlds.manifest):
        fake.put_bytes(obj["key"], (staged_rlds.staging / obj["key"]).read_bytes())
    monkeypatch.setattr(records, "read_manifest", lambda _did: tuple(staged_rlds.manifest))
    monkeypatch.setattr(jobs, "cache_root", lambda: tmp_path)
    monkeypatch.setattr(jobs, "_set_version", lambda *_a: None)
    with records._status_lock:
        records._live_status.clear()
    return fake


def test_new_version_packs_from_locally_staged_raw_files(bucket, monkeypatch, staged_rlds):
    concurrency: list[int] = []

    def fake_get_many(keys, concurrency=32, counter=None, on_done=None, _seen=concurrency):
        _seen.append(concurrency)
        return [bucket.get_bytes(k) for k in keys]

    monkeypatch.setattr(b2_bulk, "get_many", fake_get_many)
    seen: dict = {}

    def fake_optimize(did, version_no, manifest, *, staging, chunk_bytes, num_workers, on_progress=None, on_upload=None):
        seen.update(staging=staging, workers=num_workers)
        seen["bytes"] = {o["key"]: (staging / o["key"]).read_bytes() for o in _objects(manifest)}
        return {"version": version_no, "chunk_count": 1, "status": "succeeded"}

    monkeypatch.setattr(jobs, "optimize_version", fake_optimize)
    jobs.new_version_job("rlds-sample", 2, "16MB", 1)

    assert seen["workers"] == 1
    assert seen["bytes"] == {o["key"]: bucket.objects[o["key"]] for o in _objects(staged_rlds.manifest)}
    assert concurrency and min(concurrency) >= 16
    assert records.get_status(records.dataset_prefix("rlds-sample")).state == "succeeded"
    # Staging is temporary: nothing is left behind after the pack.
    assert not seen["staging"].exists()


def test_staging_reports_progress_as_files_arrive(bucket, monkeypatch, tmp_path, staged_rlds):
    def fake_get_many(keys, concurrency=32, counter=None, on_done=None):
        bodies = []
        for k in keys:
            bodies.append(bucket.get_bytes(k))
            if on_done:
                on_done(len(bodies))
        return bodies

    monkeypatch.setattr(b2_bulk, "get_many", fake_get_many)
    fractions: list[float] = []
    jobs.stage_raw_files(staged_rlds.manifest, tmp_path / "stage", fractions.append,
                         raw_prefix=records.bridge_raw_prefix("rlds-sample"))
    # Progress advances for each raw object in the batch.
    assert len(fractions) == len(_objects(staged_rlds.manifest))
    assert fractions == sorted(fractions) and fractions[-1] == 1.0


def test_bridge_pack_refuses_modified_staged_jpeg(staged_rlds):
    from app.service.packing import pack_item
    from tests.bridge_fixture import rlds_jpeg

    entry = staged_rlds.manifest[0]
    staged = staged_rlds.staging / entry["cameras"][0]["key"]
    assert pack_item(entry, staged_rlds.staging)["image_0"] == staged.read_bytes()
    staged.write_bytes(rlds_jpeg(20))
    with pytest.raises(ValueError, match="SHA-256"):
        pack_item(entry, staged_rlds.staging)


def test_bridge_repack_checks_digest_and_preserves_ready_version(monkeypatch, tmp_path):
    from app.service import datasets
    from app.types.datasets import DatasetCreate, VersionCreate
    from tests.bridge_fixture import install_rlds_catalog, rlds_jpeg

    fake = FakeBucket().install(monkeypatch)
    records.read_manifest.cache_clear()
    monkeypatch.setattr(jobs, "cache_root", lambda: tmp_path)
    install_rlds_catalog(monkeypatch, tmp_path)
    datasets.create_dataset(DatasetCreate(name="Bridge repack", source="bridgedata"))
    jobs.drain()
    manifest = records.read_manifest("bridge-repack")
    key = manifest[0]["cameras"][0]["key"]

    def repack():
        datasets.create_version("bridge-repack", VersionCreate())
        jobs.drain()
        datasets._bookkeeping.submit(lambda: None).result()
        return datasets.get_dataset("bridge-repack")

    assert [v.status for v in repack().versions] == ["succeeded", "succeeded"]
    fake.put_bytes(key, rlds_jpeg(202), "image/jpeg")
    result = repack()
    assert [v.status for v in result.versions] == ["succeeded", "succeeded", "failed"]
    assert "SHA-256" in result.status.message
    assert fake.get_bytes(records.index_key("bridge-repack", 3)) is None


@pytest.mark.parametrize("damage", ["step_json", "camera", "checksum"])
def test_repack_refuses_damaged_rlds_step_before_packing(staged_rlds, monkeypatch, tmp_path, damage):
    fixture = staged_rlds
    fake = FakeBucket().install(monkeypatch)
    requested = []
    for entry in fixture.manifest:
        for obj in [entry["step_json"], *entry["cameras"]]:
            fake.put_bytes(obj["key"], (fixture.staging / obj["key"]).read_bytes())
    entry = fixture.manifest[-1]
    if damage == "checksum":
        entry["checksum"] = "0" * 64
    else:
        obj = entry["step_json"] if damage == "step_json" else entry["cameras"][0]
        body = fake.objects[obj["key"]]
        fake.put_bytes(obj["key"], bytes([body[0] ^ 1]) + body[1:])

    def get_many(keys, **kwargs):
        requested.extend(keys)
        return [fake.objects[key] for key in keys]

    monkeypatch.setattr(b2_bulk, "get_many", get_many)
    expected = "aggregate checksum" if damage == "checksum" else "SHA-256"
    with pytest.raises(ValueError, match=expected):
        jobs.stage_raw_files(fixture.manifest, tmp_path / "restage", lambda _: None,
                             raw_prefix=records.bridge_raw_prefix("rlds-sample"))
    assert sorted(requested) == sorted(fake.objects)
