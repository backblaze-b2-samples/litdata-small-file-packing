"""Tests for the optional allowed_key_prefix confinement (off by default)."""

from datetime import UTC, datetime

import pytest

from app.config import settings
from app.service import files as files_service
from app.types import FileMetadata


def _fake_metadata(key: str) -> FileMetadata:
    return FileMetadata(
        key=key,
        filename=key.rsplit("/", 1)[-1],
        folder="uploads/",
        size_bytes=1,
        size_human="1 B",
        content_type="text/plain",
        uploaded_at=datetime.now(UTC),
        url=None,
    )


@pytest.mark.asyncio
async def test_key_outside_allowed_prefix_rejected(client, monkeypatch):
    monkeypatch.setattr(settings, "allowed_key_prefix", "uploads/")
    monkeypatch.setattr(files_service, "get_file_metadata", _fake_metadata)

    resp = await client.get(
        "/files-by-key/metadata", params={"key": "other/secret.txt"}
    )
    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_key_inside_allowed_prefix_allowed(client, monkeypatch):
    monkeypatch.setattr(settings, "allowed_key_prefix", "uploads/")
    monkeypatch.setattr(files_service, "get_file_metadata", _fake_metadata)

    resp = await client.get(
        "/files-by-key/metadata", params={"key": "uploads/a.txt"}
    )
    assert resp.status_code == 200
    assert resp.json()["key"] == "uploads/a.txt"


@pytest.mark.asyncio
async def test_arbitrary_key_allowed_by_default(client, monkeypatch):
    # Default (empty prefix) preserves the by-key routes' arbitrary-key support.
    monkeypatch.setattr(settings, "allowed_key_prefix", "")
    monkeypatch.setattr(files_service, "get_file_metadata", _fake_metadata)

    resp = await client.get(
        "/files-by-key/metadata", params={"key": "tenant-a/reports/q1.txt"}
    )
    assert resp.status_code == 200


def test_listing_narrowed_to_allowed_prefix(monkeypatch):
    # A B2 key restricted to a prefix cannot list the bucket root, so the
    # explorer's root listing must ask B2 for the allowed prefix instead.
    from app.repo import b2_client

    seen: list[str] = []

    def fake_fetch(prefix: str) -> list[dict]:
        seen.append(prefix)
        return [
            {"Key": "litdata/raw/a.bin", "Size": 1, "LastModified": datetime.now(UTC)}
        ]

    monkeypatch.setattr(settings, "allowed_key_prefix", "litdata/")
    monkeypatch.setattr(b2_client, "_fetch_all_objects", fake_fetch)

    assert [f.key for f in b2_client.list_files("")] == ["litdata/raw/a.bin"]
    assert b2_client.list_files("litdata/raw/")[0].key == "litdata/raw/a.bin"
    assert b2_client.list_files("other/") == []
    assert seen == ["litdata/", "litdata/raw/"]


def test_listing_unchanged_without_allowed_prefix(monkeypatch):
    from app.repo import b2_client

    seen: list[str] = []
    monkeypatch.setattr(settings, "allowed_key_prefix", "")
    monkeypatch.setattr(
        b2_client, "_fetch_all_objects", lambda p: seen.append(p) or []
    )
    b2_client.list_files("")
    b2_client.list_files("other/")
    assert seen == ["", "other/"]


def test_allowed_prefix_normalized_to_trailing_slash():
    from app.config.settings import Settings

    assert Settings(allowed_key_prefix="litdata").allowed_key_prefix == "litdata/"
    assert Settings(allowed_key_prefix="/litdata/").allowed_key_prefix == "litdata/"
    assert Settings(allowed_key_prefix="").allowed_key_prefix == ""


def test_stats_and_prewarm_use_allowed_prefix(monkeypatch):
    from app.repo import b2_client

    seen: list[str] = []

    def fake_fetch(prefix: str) -> list[dict]:
        seen.append(prefix)
        return []

    monkeypatch.setattr(settings, "allowed_key_prefix", "litdata/")
    monkeypatch.setattr(b2_client, "_fetch_all_objects", fake_fetch)
    b2_client.get_upload_stats()
    b2_client.list_files("")  # served from the cache populated just above
    assert seen == ["litdata/"]
