"""Opt-in integrity checks against the official RLDS release and a scoped B2 bucket."""

import os
from contextlib import suppress
from pathlib import Path
from uuid import uuid4

import pytest

from app.config import settings
from app.repo import b2_bulk
from app.service import bridge_probe, datasets, records
from app.types.bridgedata import DEFAULT_SHARD_COUNT
from app.types.datasets import DatasetCreate

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.environ.get("RUN_LIVE_B2_TESTS") != "1", reason="requires explicit live B2 opt-in"),
]


def _cleanup(dataset_id: str) -> None:
    try:
        b2_bulk.delete_prefix(records.bridge_raw_prefix(dataset_id))
    finally:
        try:
            b2_bulk.delete_prefix(records.dataset_prefix(dataset_id))
        finally:
            records.forget_status(records.dataset_prefix(dataset_id))
            records.read_manifest.cache_clear()


def test_bridge_import_preserves_upstream_jpeg_bytes():
    root, allowed = settings.sample_root, settings.allowed_key_prefix
    assert root and allowed.endswith("/") and root.startswith(allowed), "Configure a scoped B2 prefix for the live test"
    name = f"live-rlds-{uuid4().hex}"
    try:
        _, future = datasets.queue_bridge_dataset(DatasetCreate(name=name, source="bridgedata", shard_count=1))
        result = future.result()
        final = datasets.get_dataset(name)
        assert final.status.state == final.versions[0].status == "succeeded", final.status.message
        assert result is not None and len(result.shards) == 1
        verified = bridge_probe.verify_dataset(name, result, sample_size=None)
        assert verified["checksums_match"]
        assert verified["sampled_steps"] == verified["steps"] == result.shards[0][0].steps
    finally:
        _cleanup(name)


@pytest.mark.skipif(not os.environ.get("RLDS_PROBE_REPORT"), reason="requires an RLDS_PROBE_REPORT path")
def test_default_rlds_probe():
    name = f"live-rlds-probe-{uuid4().hex}"
    scoped = False
    try:
        with suppress(ValueError):
            bridge_probe.require_probe_scope()
            scoped = True
        report = bridge_probe.run_probe(Path(os.environ["RLDS_PROBE_REPORT"]), name=name)
        assert report["sampled_shards"] == DEFAULT_SHARD_COUNT
        assert report["sampled_steps"] >= 8 * DEFAULT_SHARD_COUNT
        assert report["checksums_match"]
    finally:
        # The scope check can fail before queue submission. Only clean up in the validated scope.
        if scoped:
            _cleanup(name)
