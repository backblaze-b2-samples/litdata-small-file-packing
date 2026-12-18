"""Re-packing a version stages the raw files locally with concurrent GETs first.

Packing straight from B2 made each LitData worker fetch one item's three files
per call, serially: with 1 optimize worker, 2,000 items took about 19 minutes
against about 10 seconds for v1 (packed from the local staging the generator
wrote). Staging first makes a re-pack comparable to v1.
"""

from pathlib import Path

import pytest

from app.repo import b2_bulk
from app.service import jobs, records
from tests.fake_b2 import FakeBucket

MANIFEST = [
    {"index": i, "keys": [f"litdata/raw/fleet-r01/s001/{i:07d}.{e}" for e in ("png", "npy", "json")], "label": 0, "sha256": ""}
    for i in range(5)
]


@pytest.fixture
def bucket(monkeypatch, tmp_path):
    fake = FakeBucket().install(monkeypatch)
    for entry in MANIFEST:
        for key in entry["keys"]:
            fake.put_bytes(key, key.encode())
    monkeypatch.setattr(records, "read_manifest", lambda _did: tuple(MANIFEST))
    monkeypatch.setattr(jobs, "cache_root", lambda: tmp_path)
    monkeypatch.setattr(jobs, "_set_version", lambda *_a: None)
    with records._status_lock:
        records._live_status.clear()
    yield fake


def test_new_version_packs_from_locally_staged_raw_files(bucket, monkeypatch):
    concurrency: list[int] = []

    def fake_get_many(keys, concurrency=32, counter=None, on_done=None, _seen=concurrency):
        _seen.append(concurrency)
        return [bucket.get_bytes(k) for k in keys]

    monkeypatch.setattr(b2_bulk, "get_many", fake_get_many)
    seen: dict = {}

    def fake_optimize(did, version_no, manifest, *, source, staging_dir, chunk_bytes, num_workers, on_progress=None):
        seen.update(source=source, staging_dir=staging_dir, workers=num_workers)
        seen["bytes"] = {k: (Path(staging_dir) / k).read_bytes() for e in manifest for k in e["keys"]}
        return {"version": version_no, "chunk_count": 1, "status": "succeeded"}

    monkeypatch.setattr(jobs, "optimize_version", fake_optimize)
    jobs.new_version_job("fleet", 2, "16MB", 1)

    assert seen["source"] == "local"
    assert seen["workers"] == 1
    assert seen["bytes"] == {k: k.encode() for e in MANIFEST for k in e["keys"]}
    assert concurrency and min(concurrency) >= 16
    assert records.get_status(records.dataset_prefix("fleet")).state == "succeeded"
    # Staging is temporary: nothing is left behind after the pack.
    assert not Path(seen["staging_dir"]).exists()


def test_staging_reports_progress_as_files_arrive(bucket, monkeypatch, tmp_path):
    def fake_get_many(keys, concurrency=32, counter=None, on_done=None):
        bodies = []
        for k in keys:
            bodies.append(bucket.get_bytes(k))
            if on_done:
                on_done(len(bodies))
        return bodies

    monkeypatch.setattr(b2_bulk, "get_many", fake_get_many)
    fractions: list[float] = []
    jobs.stage_raw_files(MANIFEST, tmp_path / "stage", fractions.append)
    # 5 items, 15 files, one batch: progress moves with each file, not once per batch.
    assert len(fractions) >= 15
    assert fractions == sorted(fractions) and fractions[-1] == 1.0


def test_bridge_pack_refuses_modified_staged_jpeg(tmp_path):
    from hashlib import sha256

    from app.service.packing import pack_item
    from tests.bridge_fixture import EPISODE, jpeg

    relative = f"{EPISODE}/images0/im_0.jpg"
    key = "litdata/raw/bridgedata/bridge-sample/" + relative
    original = jpeg(10)
    entry = {
        "index": 0, "upstream_path": relative, "episode": EPISODE, "step": 0,
        "task": "fold the cloth", "raw_key": key, "byte_size": len(original),
        "sha256": sha256(original).hexdigest(),
    }
    staged = tmp_path / key
    staged.parent.mkdir(parents=True)
    staged.write_bytes(original)
    assert pack_item(entry, "local", str(tmp_path))["image"] == original
    staged.write_bytes(jpeg(20))
    with pytest.raises(ValueError, match="SHA-256"):
        pack_item(entry, "local", str(tmp_path))


def test_bridge_repack_checks_digest_and_preserves_ready_version(monkeypatch, tmp_path):
    from app.service import datasets
    from app.types.datasets import DatasetCreate, VersionCreate
    from tests.bridge_fixture import BridgeFixture, jpeg

    fake = FakeBucket().install(monkeypatch)
    records.read_manifest.cache_clear()
    monkeypatch.setattr(jobs, "cache_root", lambda: tmp_path)
    bridge = BridgeFixture(tmp_path / "digests")
    bridge.install(monkeypatch)
    datasets.create_dataset(DatasetCreate(name="Bridge repack", source="bridgedata"))
    jobs.drain()
    manifest = records.read_manifest("bridge-repack")
    key = manifest[0]["raw_key"]

    def repack():
        datasets.create_version("bridge-repack", VersionCreate())
        jobs.drain()
        datasets._bookkeeping.submit(lambda: None).result()
        return datasets.get_dataset("bridge-repack")

    assert [v.status for v in repack().versions] == ["succeeded", "succeeded"]
    fake.put_bytes(key, jpeg(202), "image/jpeg")
    result = repack()
    assert [v.status for v in result.versions] == ["succeeded", "succeeded", "failed"]
    assert "SHA-256" in result.status.message
    assert fake.get_bytes(records.index_key("bridge-repack", 3)) is None
