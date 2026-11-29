"""Live end-to-end LitData flow against a real B2 bucket (opt-in, CPU).

    RUN_LIVE_B2_TESTS=1 pnpm test:live:b2            # 10,000 items = 30,000 small files
    RUN_LIVE_B2_TESTS=1 LIVE_ITEMS=2000 pnpm test:live:b2

Generates and uploads raw files, packs them with LitData `optimize` into
`<root>optimized/live-<run>/v1`, then checks counts against index.json, random
access on 20 indices, one full 2-worker epoch (exactly once, every checksum),
a short CPU training run, the report schema, a 2,000-item read comparison and
the User-Agent on real requests, including the chunk uploads that `optimize`
sends from its spawned uploader process. It deletes only its own dataset and
run prefixes, and writes the numbers to `.local/live-evidence.json`.

`test_optimize_uploads_carry_user_agent` is the short check of the upload path
alone (200 items, one worker, a throwaway `ua-probe/` prefix it deletes); it
writes one entry per upload mode to `.local/live-evidence-ua-upload.json`.
"""

import functools
import json
import os
import random
import time
from pathlib import Path

import pytest
import torch
from ua_probe import PROBE_ENV, probe_options, read_log

ITEMS = int(os.environ.get("LIVE_ITEMS", "10000"))
UA = "b2ai-litdata-small-file-packing"
EVIDENCE = Path(__file__).resolve().parents[3] / ".local" / "live-evidence.json"
UA_EVIDENCE = EVIDENCE.with_name("live-evidence-ua-upload.json")


def _window_mean(values: list[float], n: int = 10) -> tuple[float, float]:
    return sum(values[:n]) / n, sum(values[-n:]) / n


def _assert_uploads_carry_ua(log: list[dict], prefix: str, expected_files: set[str]) -> list[dict]:
    """Every chunk and index.json upload under `prefix` went through boto3 with the UA.

    An upload sent by obstore never reaches botocore, so its file would be
    missing from the log and the `expected_files` check fails."""
    uploads = [r for r in log if r["method"] in ("PUT", "POST") and f"/{prefix}" in r["url"]]
    assert uploads, "no boto3 upload recorded: optimize uploaded through another transport"
    assert all(UA in r["user_agent"] for r in uploads), uploads[:3]
    assert all(r["boto3_transport_forced"] for r in log)
    assert expected_files <= {r["url"].rsplit("/", 1)[1] for r in uploads}
    return uploads


def _user_agent(request) -> str:
    value = request.headers.get("User-Agent", b"")
    return value.decode() if isinstance(value, bytes) else str(value)


def _require_live() -> None:
    if os.environ.get("RUN_LIVE_B2_TESTS") != "1":
        pytest.skip("set RUN_LIVE_B2_TESTS=1 to allow real B2 requests")


@pytest.mark.live
@pytest.mark.parametrize("keep_data_ordered", [False, True], ids=["node-io-threads", "spawned-uploader"])
def test_optimize_uploads_carry_user_agent(monkeypatch, tmp_path, keep_data_ordered):
    """200 items through LitData `optimize` (1 worker, spawn) into a throwaway prefix.

    LitData 0.2.76 uploads chunks from I/O threads in the calling process by
    default (`keep_data_ordered=False`, what this sample uses), and from a
    separate spawned `_upload_fn` process when `keep_data_ordered=True`. That
    child imports nothing from `app` on its own; the case proves the obstore
    switch reaches it through the pickled `storage_options`."""
    _require_live()
    from litdata import optimize

    from app.config import settings
    from app.repo import b2_bulk, litdata_storage
    from app.service import packing

    log_path = tmp_path / "requests.jsonl"
    monkeypatch.setenv(PROBE_ENV, str(log_path))
    staging = tmp_path / "staging"
    staging.mkdir()
    manifest = []
    for i in range(200):
        keys = [f"item-{i:04d}.{ext}" for ext in ("png", "npy", "json")]
        for key in keys:
            (staging / key).write_bytes(os.urandom(2048))
        manifest.append({"index": i, "keys": keys, "label": i % 4})
    prefix = litdata_storage.key_prefix("ua-probe", time.strftime("%Y%m%d-%H%M%S"))
    try:
        optimize(
            fn=functools.partial(packing.pack_item, source="local", staging_dir=str(staging)),
            inputs=manifest,
            output_dir=f"s3://{settings.b2_bucket_name}/{prefix.rstrip('/')}",
            chunk_bytes="256KB",
            num_workers=1,
            storage_options=probe_options(litdata_storage.storage_options()),
            reorder_files=False,
            keep_data_ordered=keep_data_ordered,
            start_method="spawn",
            verbose=False,
        )
        index = b2_bulk.get_json(prefix + "index.json")
        assert sum(c["chunk_size"] for c in index["chunks"]) == 200
        chunks = {c["filename"] for c in index["chunks"]}
        uploads = _assert_uploads_carry_ua(read_log(str(log_path)), prefix, chunks | {"index.json"})
        chunk_pids = {r["pid"] for r in uploads if r["url"].endswith(".bin")}
        if keep_data_ordered:
            assert os.getpid() not in chunk_pids
        summary = {
            "keep_data_ordered": keep_data_ordered,
            "items": 200, "chunks": len(chunks), "upload_requests": len(uploads),
            "upload_requests_with_user_agent": sum(UA in r["user_agent"] for r in uploads),
            "chunk_upload_pids": sorted(chunk_pids),
            "uploader_pids": sorted({r["pid"] for r in uploads}), "test_pid": os.getpid(),
            "sample_user_agent": uploads[0]["user_agent"],
            "litdata": litdata_storage.litdata_version(),
            "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        print(json.dumps(summary, indent=2))  # noqa: T201
        saved = json.loads(UA_EVIDENCE.read_text()) if UA_EVIDENCE.exists() else {}
        saved["spawned-uploader" if keep_data_ordered else "node-io-threads"] = summary
        UA_EVIDENCE.parent.mkdir(parents=True, exist_ok=True)
        UA_EVIDENCE.write_text(json.dumps(saved, indent=2) + "\n")
    finally:
        b2_bulk.delete_prefix(prefix)


@pytest.mark.live
def test_litdata_end_to_end_on_b2(monkeypatch, tmp_path):
    _require_live()

    from litdata.streaming.client import S3Client

    from app.repo import b2_bulk, litdata_storage
    from app.repo.b2_client import get_s3_client
    from app.service import datasets, explorer, jobs, packing, records, runs, streaming, training
    from app.types.datasets import DatasetCreate
    from app.types.runs import RunCreate, RunReport

    monkeypatch.setattr(training, "pick_device", lambda: torch.device("cpu"))
    log_path = tmp_path / "requests.jsonl"
    monkeypatch.setenv(PROBE_ENV, str(log_path))
    monkeypatch.setattr(packing, "storage_options", lambda: probe_options(litdata_storage.storage_options()))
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
        monkeypatch.delenv(PROBE_ENV)
        uploads = _assert_uploads_carry_ua(
            read_log(str(log_path)), litdata_storage.version_prefix(name, 1),
            {c["filename"] for c in index["chunks"]} | {"index.json"},
        )
        evidence["optimize_upload_requests_with_ua"] = len(uploads)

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
