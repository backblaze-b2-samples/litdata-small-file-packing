"""Live end-to-end LitData flow against a real B2 bucket (opt-in, CPU).

    RUN_LIVE_B2_TESTS=1 pnpm test:live:b2            # 10,000 items = 30,000 small files
    RUN_LIVE_B2_TESTS=1 LIVE_ITEMS=2000 pnpm test:live:b2

Generates and uploads raw files, packs them with LitData `optimize` into
`<root>optimized/live-<run>/v1`, then checks counts against index.json, random
access on 20 indices, one full 2-worker epoch (exactly once, every checksum),
a short CPU training run, the report schema, a 2,000-item read comparison and
the User-Agent on real requests. It deletes only its own dataset and run
prefixes, and writes the numbers to `.local/live-evidence.json`.
"""

import json
import os
import random
import time
from pathlib import Path

import pytest
import torch

ITEMS = int(os.environ.get("LIVE_ITEMS", "10000"))
UA = "b2ai-litdata-small-file-packing"
EVIDENCE = Path(__file__).resolve().parents[3] / ".local" / "live-evidence.json"


def _window_mean(values: list[float], n: int = 10) -> tuple[float, float]:
    return sum(values[:n]) / n, sum(values[-n:]) / n


def _user_agent(request) -> str:
    value = request.headers.get("User-Agent", b"")
    return value.decode() if isinstance(value, bytes) else str(value)


@pytest.mark.live
def test_litdata_end_to_end_on_b2(monkeypatch):
    if os.environ.get("RUN_LIVE_B2_TESTS") != "1":
        pytest.skip("set RUN_LIVE_B2_TESTS=1 to allow real B2 requests")

    from litdata.streaming.client import S3Client

    from app.repo import b2_bulk, litdata_storage
    from app.repo.b2_client import get_s3_client
    from app.service import datasets, explorer, jobs, records, runs, streaming, training
    from app.types.datasets import DatasetCreate
    from app.types.runs import RunCreate, RunReport

    monkeypatch.setattr(training, "pick_device", lambda: torch.device("cpu"))
    name = f"live-{time.strftime('%Y%m%d-%H%M%S')}"
    evidence: dict = {"dataset": name, "items": ITEMS, "litdata": litdata_storage.litdata_version()}
    started = time.perf_counter()
    try:
        # 1. generate + upload + optimize, through the same service path as the UI
        created = datasets.create_dataset(
            DatasetCreate(name=name, item_count=ITEMS, chunk_bytes="16MB", optimize_workers=2)
        )
        jobs.drain()
        ds = datasets.get_dataset(created.dataset_id)
        assert ds.status.state == "succeeded", ds.status.message
        v1 = ds.versions[0]
        evidence["create_seconds"] = round(time.perf_counter() - started, 1)
        evidence["optimize_seconds"] = v1.optimize_seconds

        # 2. counts against index.json
        index = b2_bulk.get_json(records.index_key(name, 1))
        assert sum(c["chunk_size"] for c in index["chunks"]) == ITEMS == v1.item_count
        assert len(index["chunks"]) == v1.chunk_count
        evidence.update(chunks=v1.chunk_count, packed_bytes=v1.bytes)

        # 3. random access, capturing the User-Agent on LitData's own boto3 client
        agents: list[str] = []
        original = S3Client._create_client

        def capture(self):
            original(self)
            self._client.meta.events.register(
                "before-send.s3", lambda request, **_: agents.append(_user_agent(request))
            )

        monkeypatch.setattr(S3Client, "_create_client", capture)
        streaming.forget_dataset(name)
        indices = random.Random(7).sample(range(ITEMS), 20)
        views = [explorer.get_item(name, 1, i) for i in indices]
        monkeypatch.setattr(S3Client, "_create_client", original)
        assert all(v.checksum_ok for v in views)
        assert agents and all(UA in a for a in agents), agents[:3]
        evidence["random_access_checked"] = len(views)
        evidence["litdata_requests_with_ua"] = len(agents)

        # 4. one full epoch, 2 DataLoader workers: every item once, every sha256 matches
        cache = streaming.cache_dir_for("live", name, 1)
        streaming.clear_cache(cache)
        digest = streaming.epoch_digest(name, 1, cache, batch_size=128, num_workers=2)
        once = streaming.check_exactly_once(digest["pairs"], records.read_manifest(name))
        assert once.passed, once
        evidence["epoch"] = {"seconds": round(digest["seconds"], 2), **once.model_dump()}

        # 5-6. short CPU training run and its report in B2
        train = runs.create_run(
            RunCreate(dataset_id=name, version=1, kind="train", max_steps=200, num_workers=2)
        )
        jobs.drain()
        report = RunReport.model_validate(runs.get_run(train.run_id).model_dump())
        assert report.status.state == "succeeded", report.status.message
        first, last = _window_mean([p.loss for p in report.loss])
        assert last < first
        keys = {o["Key"].rsplit("/", 1)[1] for o in b2_bulk.list_prefix(records.report_prefix(train.run_id))}
        assert {"checkpoint.pt", "metrics.jsonl", "report.json", "status.json"} <= keys
        evidence["train"] = {
            "device": report.device, "steps": report.steps,
            "items_per_second": report.items_per_second,
            "loss_first10": round(first, 4), "loss_last10": round(last, 4),
        }

        # 7. read comparison on 2,000 items
        bench = runs.create_run(
            RunCreate(dataset_id=name, version=1, kind="benchmark", benchmark_items="2000", num_workers=2)
        )
        jobs.drain()
        b = runs.get_run(bench.run_id)
        assert b.status.state == "succeeded", b.status.message
        assert b.packed and b.per_object and b.packed.items == b.per_object.items == 2000
        assert b.per_object.requests >= 3 * 2000 and b.packed.requests > 0
        evidence["benchmark"] = {"packed": b.packed.model_dump(), "per_object": b.per_object.model_dump()}

        # 8. the sample's own client carries the token too
        own: list[str] = []
        client = get_s3_client()

        def handler(request, **_):
            own.append(_user_agent(request))

        client.meta.events.register("before-send.s3", handler)
        b2_bulk.get_bytes(records.dataset_key(name))
        client.meta.events.unregister("before-send.s3", handler)
        assert own and UA in own[0]
    finally:
        evidence["total_seconds"] = round(time.perf_counter() - started, 1)
        try:
            evidence["deleted_objects"] = datasets.delete_dataset(name).deleted_objects
        except Exception as e:  # recorded, not swallowed silently; prefixes stay scoped
            evidence["cleanup_error"] = str(e)
        EVIDENCE.parent.mkdir(parents=True, exist_ok=True)
        EVIDENCE.write_text(json.dumps(evidence, indent=2, default=str))
