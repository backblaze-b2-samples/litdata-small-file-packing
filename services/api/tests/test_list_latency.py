"""Index pages read one record and one status.json per dataset or run.

Against a bucket with history (14 datasets, 25 runs) the status reads ran one
after another, about 0.3 s each, so /datasets and /runs took 6 s or more. They
must overlap like the record reads do.
"""

import threading
import time

import pytest

from app.service import datasets, records, reports, runs
from tests.fake_b2 import FakeBucket


class _Peak:
    def __init__(self):
        self.now = self.peak = 0
        self.lock = threading.Lock()

    def slow(self, fn):
        def wrapped(*a, **k):
            with self.lock:
                self.now += 1
                self.peak = max(self.peak, self.now)
            time.sleep(0.05)
            try:
                return fn(*a, **k)
            finally:
                with self.lock:
                    self.now -= 1
        return wrapped


@pytest.fixture
def bucket(monkeypatch):
    fake = FakeBucket().install(monkeypatch)
    with records._status_lock:
        records._live_status.clear()
    yield fake


def test_dataset_list_reads_statuses_concurrently(bucket, monkeypatch):
    for i in range(8):
        did = f"fleet-{i}"
        records.write_dataset({"dataset_id": did, "name": did, "description": "", "source": "synthetic",
                               "raw_prefix": records.synthetic_raw_prefix(did), "item_count": 1, "robots": 1,
                               "sessions_per_robot": 1, "seed": 7, "labels": [], "created_at": "2026-11-29T00:00:00+00:00",
                               "versions": []})
        bucket.put_json(records.dataset_prefix(did) + "status.json", {"state": "succeeded", "step": "ready", "progress": 1.0, "updated_at": "2026-11-29T00:00:00+00:00"})
    peak = _Peak()
    monkeypatch.setattr(records, "get_status", peak.slow(records.get_status))
    page = datasets.list_datasets()
    assert len(page.items) == 8
    assert peak.peak > 1


def test_run_list_reads_statuses_concurrently(bucket, monkeypatch):
    for i in range(8):
        run_id = f"run-20261129-00000{i}-abcdef"
        reports.write_report(run_id, {"run_id": run_id, "dataset_id": "fleet", "version": 1, "kind": "train",
                                      "host": "t", "created_at": "2026-11-29T00:00:00+00:00", "config": {}})
    peak = _Peak()
    monkeypatch.setattr(records, "get_status", peak.slow(records.get_status))
    found = runs.list_runs()
    assert len(found.items) == 8
    assert peak.peak > 1
    assert len(runs.list_runs("other").items) == 0
