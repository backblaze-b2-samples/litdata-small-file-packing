"""Opt-in integrity check against the official archive and a scoped B2 bucket."""

import os
from hashlib import sha256
from itertools import batched
from uuid import uuid4

import pytest

from app.config import settings
from app.repo import b2_bulk, bridgedata
from app.service import datasets, records
from app.service.bridge_import import BridgeImport
from app.types.datasets import DatasetCreate

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.environ.get("RUN_LIVE_B2_TESTS") != "1", reason="requires explicit live B2 opt-in"),
]


def test_bridge_import_preserves_upstream_jpeg_bytes():
    root, allowed = settings.sample_root, settings.allowed_key_prefix
    assert root and allowed and root.startswith(allowed), "Configure a scoped B2 prefix for the live test"
    name = f"live-bridge-{uuid4().hex}"
    try:
        _, future = datasets.queue_bridge_dataset(
            DatasetCreate(name=name, source="bridgedata"), BridgeImport(frame_budget=100),
        )
        result = future.result()
        final = datasets.get_dataset(name)
        assert final.versions[0].status == "succeeded", final.status.message
        assert result is not None and 0 < result.inventory.frame_count <= 100
        manifest = records.read_manifest(name)
        frames = [frame for episode in result.inventory.episodes for frame in episode.frames]
        assert len(manifest) == len(frames)
        with bridgedata.BridgeDataSource() as source:
            for batch in batched(zip(manifest, frames, strict=True), bridgedata.CONCURRENCY):
                entries, selected = zip(*batch, strict=True)
                for entry, frame, upstream in zip(entries, selected, source.download_batch(selected), strict=True):
                    assert entry["upstream_path"] == frame.path
                    assert entry["raw_key"] == records.bridge_raw_prefix(name) + frame.path
                    raw = b2_bulk.get_bytes(entry["raw_key"])
                    assert raw == upstream
                    assert entry["sha256"] == sha256(upstream).hexdigest()
    finally:
        b2_bulk.delete_prefix(records.bridge_raw_prefix(name))
        b2_bulk.delete_prefix(records.dataset_prefix(name))
        records.forget_status(records.dataset_prefix(name))
        records.read_manifest.cache_clear()
