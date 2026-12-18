"""Tests for error handling across the API."""

import io

import pytest
from botocore.exceptions import ClientError

from app.repo import b2_bulk, b2_client
from app.service import files as files_service
from app.service import jobs, records
from main import JSONFormatter
from tests.fake_b2 import FakeBucket

_BUCKET = "private-test-bucket"
_KEY_ID = "private-test-key-id"
_HOST = "private-test-endpoint.invalid"
_REQUEST_ID = "private-test-request-id"
_PROVIDER_MESSAGE = f"Provider diagnostics for {_BUCKET}, {_KEY_ID}, {_HOST}, {_REQUEST_ID}"


def _storage_failure(code, operation):
    return ClientError(
        {
            "Error": {"Code": code, "Message": _PROVIDER_MESSAGE},
            "ResponseMetadata": {
                "HTTPStatusCode": 503 if code == "SlowDown" else 403,
                "RequestId": _REQUEST_ID,
                "HTTPHeaders": {"host": _HOST, "x-test-key-id": _KEY_ID, "x-test-bucket": _BUCKET},
            },
        },
        operation,
    )


def _assert_sanitized(output, caplog, code, prefix):
    logs = "\n".join(JSONFormatter().format(record) for record in caplog.records)
    for private_value in (_BUCKET, _KEY_ID, _HOST, _REQUEST_ID, _PROVIDER_MESSAGE):
        assert private_value not in output
        assert private_value not in caplog.text
        assert private_value not in logs
    assert f'"error_code": "{code}"' in logs
    assert f'"prefix": "{prefix}"' in logs


def _assert_access_denied(detail, prefix, selected_count):
    assert detail["code"] == "storage_access_denied"
    assert detail["prefix"] == prefix
    assert detail["selected_count"] == selected_count
    assert prefix in detail["message"]
    assert "docs/setup-b2.md" in detail["message"]


@pytest.mark.parametrize(
    ("provider_code", "status"), [("AccessDenied", 403), ("SlowDown", 502)], ids=["denied", "throttled"]
)
async def test_access_denied_from_create_dataset(client, monkeypatch, caplog, provider_code, status):
    put_bytes, put_json = b2_bulk.put_bytes, b2_bulk.put_json
    bucket = FakeBucket().install(monkeypatch)
    monkeypatch.setattr(b2_bulk, "put_bytes", put_bytes)
    monkeypatch.setattr(b2_bulk, "put_json", put_json)

    class DeniedWrite:
        def put_object(self, *, Key, **kwargs):
            assert Key == "litdata/optimized/access-test/dataset.json"
            raise _storage_failure(provider_code, "PutObject")

    monkeypatch.setattr(b2_bulk, "get_s3_client", DeniedWrite)
    response = await client.post("/datasets", json={"name": "Access Test", "source": "bridgedata"})

    assert response.status_code == status
    prefix = "litdata/optimized/access-test/"
    if status == 403:
        _assert_access_denied(response.json()["detail"], prefix, 0)
    assert not bucket.objects
    _assert_sanitized(response.text, caplog, provider_code, prefix)


async def test_access_denied_during_queued_dataset_import(client, monkeypatch, caplog, tmp_path):
    from tests.bridge_fixture import BridgeFixture

    bridge = BridgeFixture(tmp_path / "checksums")
    bridge.install(monkeypatch)
    put_bytes = b2_bulk.put_bytes
    bucket = FakeBucket().install(monkeypatch)
    monkeypatch.setattr(jobs, "cache_root", lambda: tmp_path)
    monkeypatch.setattr(b2_bulk, "put_bytes", put_bytes)
    refused_prefix = records.bridge_raw_prefix("queued-access-test")

    class DeniedUpload:
        def put_object(self, *, Key, Body, ContentType, **kwargs):
            if Key.startswith(refused_prefix) and "/traj2/" in Key:
                raise _storage_failure("AccessDenied", "PutObject")
            bucket.put_bytes(Key, Body, ContentType)

    monkeypatch.setattr(b2_bulk, "get_s3_client", DeniedUpload)
    response = await client.post("/datasets", json={"name": "Queued Access Test", "source": "bridgedata"})
    assert response.status_code == 202
    jobs.drain()

    records.forget_status(records.dataset_prefix("queued-access-test"))
    response = await client.get("/datasets/queued-access-test")
    assert response.status_code == 200
    dataset = response.json()
    status = dataset["status"]
    assert status["state"] == "failed"
    assert dataset["versions"][0]["status"] == "failed"
    assert records.manifest_key("queued-access-test") not in bucket.objects
    path = next(iter(bridge.frames)).rsplit("/", 1)[0] + "/"
    prefix = refused_prefix + path
    _assert_access_denied(status.get("error") or {}, prefix, len(bridge.frames))
    assert status["message"] == status["error"]["message"]
    _assert_sanitized(response.text, caplog, "AccessDenied", prefix)


@pytest.mark.parametrize("code", ["403", "Forbidden"])
def test_access_denied_on_head_is_sanitized(monkeypatch, caplog, code):
    class DeniedHead:
        def head_object(self, **kwargs):
            raise _storage_failure(code, "HeadObject")

    monkeypatch.setattr(b2_client, "get_s3_client", DeniedHead)
    with pytest.raises(RuntimeError, match="B2 access denied") as caught:
        b2_client.get_file_metadata("litdata/raw/source/frame.png")

    assert caught.value.prefix == "litdata/raw/source/"
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None
    _assert_sanitized(str(caught.value), caplog, code, caught.value.prefix)


async def test_access_denied_writing_queued_job_start_status(client, monkeypatch, caplog, tmp_path):
    from tests.bridge_fixture import BridgeFixture

    bridge = BridgeFixture(tmp_path / "checksums")
    bridge.install(monkeypatch)
    put_bytes, put_json = b2_bulk.put_bytes, b2_bulk.put_json
    bucket = FakeBucket().install(monkeypatch)
    monkeypatch.setattr(b2_bulk, "put_bytes", put_bytes)
    monkeypatch.setattr(b2_bulk, "put_json", put_json)
    prefix = "litdata/optimized/start-access-test/"

    class DeniedStatusWrite:
        def put_object(self, *, Key, Body, ContentType, **kwargs):
            if Key == prefix + "status.json" and b'"step": "starting"' in Body:
                raise _storage_failure("AccessDenied", "PutObject")
            bucket.put_bytes(Key, Body, ContentType)

    monkeypatch.setattr(b2_bulk, "get_s3_client", DeniedStatusWrite)
    response = await client.post("/datasets", json={"name": "Start Access Test", "source": "bridgedata"})
    assert response.status_code == 202
    jobs.drain()

    records.forget_status(prefix)
    response = await client.get("/datasets/start-access-test")
    assert response.status_code == 200
    dataset = response.json()
    status = dataset["status"]
    assert status["state"] == "failed"
    assert dataset["versions"][0]["status"] == "failed"
    _assert_access_denied(status["error"], prefix, len(bridge.frames))
    _assert_sanitized(response.text, caplog, "AccessDenied", prefix)


@pytest.mark.parametrize(
    ("kind", "dataset_items", "selected_count"), [("train", 500, 500), ("benchmark", 2000, 500)]
)
async def test_access_denied_reading_queued_run_manifest(
    client, monkeypatch, caplog, kind, dataset_items, selected_count,
):
    get_bytes = b2_bulk.get_bytes
    bucket = FakeBucket().install(monkeypatch)
    monkeypatch.setattr(b2_bulk, "get_bytes", get_bytes)
    dataset_id = "run-access-test"
    prefix = records.dataset_prefix(dataset_id)
    bucket.put_json(records.dataset_key(dataset_id), {
        "source": "bridgedata",
        "versions": [{"version": 1, "status": "succeeded", "item_count": dataset_items, "chunk_count": 2}],
    })

    class DeniedManifestRead:
        def get_object(self, *, Key, **kwargs):
            if Key == records.manifest_key(dataset_id):
                raise _storage_failure("AccessDenied", "GetObject")
            if Key in bucket.objects:
                return {"Body": io.BytesIO(bucket.objects[Key])}
            raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")

    monkeypatch.setattr(b2_bulk, "get_s3_client", DeniedManifestRead)
    response = await client.post(
        "/runs", json={"dataset_id": dataset_id, "version": 1, "kind": kind, "benchmark_items": "500"},
    )
    assert response.status_code == 202
    run_id = response.json()["run_id"]
    jobs.drain()

    records.forget_status(records.report_prefix(run_id))
    response = await client.get(f"/runs/{run_id}")
    assert response.status_code == 200
    status = response.json()["status"]
    assert status["state"] == "failed"
    _assert_access_denied(status["error"], prefix, selected_count)
    _assert_sanitized(response.text, caplog, "AccessDenied", prefix)


@pytest.mark.asyncio
async def test_unhandled_exception_returns_500(client, monkeypatch):
    """Global handler catches unhandled exceptions and returns 500 JSON."""

    def explode(**kwargs):
        raise RuntimeError("B2 exploded")

    monkeypatch.setattr(files_service, "list_files", explode)

    response = await client.get("/files")
    assert response.status_code == 500
    body = response.json()
    assert body["detail"] == "Internal server error"
    # Ensure raw error message is NOT leaked to the client
    assert "B2 exploded" not in body["detail"]


@pytest.mark.asyncio
async def test_unhandled_exception_500_carries_cors_headers(client, monkeypatch):
    """An uncaught-exception 500 must still carry CORS headers.

    Regression guard for the structural bug where the catch-all middleware sat
    OUTSIDE CORSMiddleware: its 500 shipped without `Access-Control-Allow-Origin`,
    so browsers blocked it and the frontend saw an opaque "network error" instead
    of the real server failure. CORS must be the outermost middleware (main.py)
    so the 500 produced by the inner catch-all flows back out through it.
    """

    def explode(*args, **kwargs):
        raise RuntimeError("B2 exploded")

    monkeypatch.setattr(files_service, "list_files", explode)

    origin = "http://localhost:3000"
    response = await client.get("/files", headers={"Origin": origin})

    assert response.status_code == 500
    assert response.json()["detail"] == "Internal server error"
    # The whole point: the error response is readable cross-origin.
    assert response.headers.get("access-control-allow-origin") == origin


@pytest.mark.asyncio
async def test_stats_b2_failure_returns_500(client, monkeypatch):
    """Stats endpoint returns 500 when B2 is unreachable."""

    def explode():
        raise RuntimeError("B2 stats query failed")

    monkeypatch.setattr(files_service, "get_upload_stats", explode)

    response = await client.get("/files/stats")
    assert response.status_code == 500
    assert response.json()["detail"] == "Internal server error"


@pytest.mark.asyncio
async def test_download_not_found_returns_404(client, monkeypatch):
    """Download for a missing file returns 404 with detail."""
    monkeypatch.setattr(files_service, "get_file_metadata", lambda key: None)

    response = await client.get("/files/uploads/missing.txt/download")
    assert response.status_code == 404
    assert "not found" in response.json()["detail"].lower()


def test_traversal_keys_are_rejected():
    """validate_key blocks empty keys and path-traversal patterns."""
    from app.service.files import FileKeyError, validate_key

    bad_keys = [
        "",
        "uploads/../secret.txt",
        "../etc/passwd",
        "uploads\\secret.txt",
        "uploads/%2e%2e/secret",
        "uploads/\x00null",
    ]
    for bad in bad_keys:
        with pytest.raises(FileKeyError):
            validate_key(bad)

    # Sanity: ordinary keys (including those outside uploads/) pass.
    validate_key("uploads/file.txt")
    validate_key("photos/2026/vacation.jpg")
    validate_key("readme.md")
