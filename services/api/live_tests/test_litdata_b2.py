"""Opt-in LitData transport coverage for real B2 chunk uploads in both upload modes."""

import json
import os
import time
from pathlib import Path

import pytest
from ua_probe import PROBE_ENV, probe_options, read_log

UA = "b2ai-litdata-small-file-packing"
UA_EVIDENCE = Path(__file__).resolve().parents[3] / ".local" / "live-evidence-ua-upload.json"


def _identity(item):
    return item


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


def _require_live() -> None:
    if os.environ.get("RUN_LIVE_B2_TESTS") != "1":
        pytest.skip("set RUN_LIVE_B2_TESTS=1 to allow real B2 requests")


@pytest.mark.live
@pytest.mark.parametrize("keep_data_ordered", [False, True], ids=["node-io-threads", "spawned-uploader"])
def test_optimize_uploads_carry_user_agent(monkeypatch, tmp_path, keep_data_ordered):
    """200 items through LitData `optimize` (1 worker, spawn) into a throwaway prefix.

    LitData 0.2.76 uploads chunks from I/O threads in the calling process by
    default (`keep_data_ordered=False`), and from a
    separate spawned `_upload_fn` process when `keep_data_ordered=True`. That
    child imports nothing from `app` on its own; the case proves the obstore
    switch reaches it through the pickled `storage_options`."""
    _require_live()
    from litdata import optimize

    from app.config import settings
    from app.repo import b2_bulk, litdata_storage

    log_path = tmp_path / "requests.jsonl"
    monkeypatch.setenv(PROBE_ENV, str(log_path))
    items = [{"index": i, "payload": bytes(2048)} for i in range(200)]
    prefix = litdata_storage.key_prefix("ua-probe", time.strftime("%Y%m%d-%H%M%S"))
    try:
        optimize(
            fn=_identity,
            inputs=items,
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
