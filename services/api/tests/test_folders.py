"""`GET /folders`: the File Browser walks the bucket one folder level at a time.

The file list shows the newest objects under a prefix; with tens of thousands
of objects an older dataset's raw files never made that cut. Folder listing
(S3 `Delimiter="/"`) reaches any prefix, still confined to ALLOWED_KEY_PREFIX.
"""

import pytest

from app.config import settings
from tests.fake_b2 import FakeBucket


@pytest.fixture
def bucket(monkeypatch):
    fake = FakeBucket().install(monkeypatch)
    for key in (
        "litdata/raw/fleet-r01/s001/0000001.png",
        "litdata/raw/fleet-r02/s001/0000002.png",
        "litdata/optimized/fleet/dataset.json",
        "other/secret.txt",
    ):
        fake.put_bytes(key, b"x")
    return fake


async def test_lists_child_folders_of_a_prefix(client, bucket, monkeypatch):
    monkeypatch.setattr(settings, "allowed_key_prefix", "")
    resp = await client.get("/folders", params={"prefix": "litdata/raw/"})
    assert resp.status_code == 200
    assert resp.json() == {"prefix": "litdata/raw/", "folders": ["litdata/raw/fleet-r01/", "litdata/raw/fleet-r02/"]}


async def test_root_is_narrowed_to_the_allowed_prefix(client, bucket, monkeypatch):
    monkeypatch.setattr(settings, "allowed_key_prefix", "litdata/")
    resp = await client.get("/folders", params={"prefix": ""})
    assert resp.json() == {"prefix": "litdata/", "folders": ["litdata/optimized/", "litdata/raw/"]}


async def test_prefix_outside_the_allowed_prefix_lists_nothing(client, bucket, monkeypatch):
    monkeypatch.setattr(settings, "allowed_key_prefix", "litdata/")
    resp = await client.get("/folders", params={"prefix": "other/"})
    assert resp.status_code == 200
    assert resp.json()["folders"] == []


async def test_traversal_prefix_is_rejected(client, bucket, monkeypatch):
    monkeypatch.setattr(settings, "allowed_key_prefix", "litdata/")
    resp = await client.get("/folders", params={"prefix": "litdata/../other/"})
    assert resp.status_code == 400
