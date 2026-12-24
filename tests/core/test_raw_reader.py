from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Barrier, Lock, Thread

import boto3
import pytest
from botocore.awsrequest import AWSResponse
from botocore.exceptions import ClientError, EndpointConnectionError, ReadTimeoutError
from streaming_transport import _Raw

from b2_dataset_chunks.storage import StorageError, storage_operation


@pytest.mark.parametrize(("code", "status", "transient"), [
    ("SlowDown", 400, True), ("Unknown", 429, True), ("Unknown", 502, True), ("503", None, True),
    ("NoSuchKey", 404, False), ("NoSuchBucket", 404, False), ("AccessDenied", 403, False),
])
def test_storage_types_retryable_http_failures(code, status, transient):
    from b2_dataset_chunks.storage_errors import TransientStorageError

    with pytest.raises(TransientStorageError if transient else StorageError) as failure, storage_operation("read", "source/"):
        raise ClientError(
            {"Error": {"Code": code, "Message": "private endpoint"},
             "ResponseMetadata": {"HTTPStatusCode": status}}, "GetObject",
        )
    assert isinstance(failure.value, TransientStorageError) is transient
    assert "private endpoint" not in str(failure.value)


@pytest.mark.parametrize("error", [
    EndpointConnectionError(endpoint_url="https://private.example"),
    ReadTimeoutError(endpoint_url="https://private.example"),
])
def test_storage_types_connection_failures(error):
    from b2_dataset_chunks.storage_errors import TransientStorageError

    with pytest.raises(TransientStorageError, match="source/") as failure, storage_operation("read", "source/"):
        raise error
    assert "private.example" not in str(failure.value)
    with pytest.raises(AttributeError), storage_operation("read", "source/"):
        raise AttributeError("unrelated application error")


def test_storage_types_botocore_parser_attribute_error():
    from botocore.parsers import RestXMLParser

    from b2_dataset_chunks.storage_errors import TransientStorageError

    with pytest.raises(TransientStorageError), storage_operation("read", "source/"):
        RestXMLParser().parse({"status_code": 503, "headers": {}, "body": object()}, None)


def test_raw_retry_stops_at_deadline_and_leaves_permanent_errors_alone(monkeypatch):
    from b2_dataset_chunks import raw_reader, storage
    from b2_dataset_chunks.storage_errors import TransientStorageError

    now = 0
    attempts = []

    def advance(seconds):
        nonlocal now
        now += seconds

    def fail():
        attempts.append(now)
        raise TransientStorageError("safe")

    monkeypatch.setattr(storage, "monotonic", lambda: now)
    monkeypatch.setattr(storage, "sleep", advance)
    monkeypatch.setattr(storage, "uniform", lambda a, b: 0.5)
    with pytest.raises(StorageError, match="retry"):
        raw_reader._retry_read(fail)
    assert attempts == [i * 1.5 for i in range(80)] and now == 120
    for error in (StorageError, AttributeError):
        def permanent(error=error):
            attempts.append(now)
            raise error("permanent")

        before = len(attempts)
        with pytest.raises(error, match="permanent"):
            raw_reader._retry_read(permanent)
        assert attempts[before:] == [120]


@contextmanager
def serve_gets(handler, monkeypatch):
    from b2_dataset_chunks.storage import B2Config

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            status, body = handler(self.path)
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        monkeypatch.setattr(B2Config, "endpoint_url", property(lambda self: f"http://127.0.0.1:{server.server_port}"))
        monkeypatch.setenv("NO_PROXY", "127.0.0.1")
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield
        finally:
            server.shutdown()
            thread.join(5)


@contextmanager
def inject_gets(handler, monkeypatch):
    from b2_dataset_chunks.storage import B2Config

    make_client = boto3.Session.client

    def send(request, **kwargs):
        status, body = handler(request.url)
        return AWSResponse(request.url, status, {"Content-Length": str(len(body))}, _Raw(body))

    def client(self, *args, **kwargs):
        result = make_client(self, *args, **kwargs)
        result.meta.events.register("before-send.s3", send)
        return result

    monkeypatch.setattr(boto3.Session, "client", client)
    monkeypatch.setattr(B2Config, "endpoint_url", property(lambda self: "http://127.0.0.1:1"))
    yield


@pytest.mark.parametrize("transport", [serve_gets, inject_gets], ids=["loopback", "sdk"])
@pytest.mark.parametrize(("status", "bodies"), [
    (503, [b"<Error><Code>SlowDown</Code></Error>", b"unparseable response body"]),
    (404, [b"<Error><Code>NoSuchKey</Code></Error>"]),
    (404, [b"<Error><Code>NoSuchBucket</Code></Error>"]),
    (403, [b"<Error><Code>AccessDenied</Code></Error>"]),
])
def test_raw_download_retries_injected_http_503_and_leaves_permanent_errors_alone(
    status, bodies, transport, configured, tmp_path, monkeypatch,
):
    from dataclasses import replace

    from b2_dataset_chunks.raw_reader import RawReader, WorkerFailure
    from b2_dataset_chunks.request_log import summarize_attempts
    from b2_dataset_chunks.storage import load_config

    def handler(path):
        requests.append(path)
        attempt = len(requests) - 1
        return (status, bodies[attempt]) if attempt < len(bodies) else (200, b"body")

    requests = []
    log = tmp_path / "raw.log"
    rows = tmp_path / "rows.json"
    rows.write_text('{"items":[{"files":[{"path":"sub/file","size":4}]}]}')
    reader = RawReader(replace(load_config(), request_log=log), "source/", rows, 1, 1, dict)
    with transport(handler, monkeypatch), reader:
        if status == 503:
            assert reader[0] == (0, {"file": b"body"})
            counts = summarize_attempts(log, [("GET", "source/sub/file")], 1, "Estimate")
            assert (counts["label"], counts["count"]) == ("measured", 3)
        else:
            _, error = reader[0]
            assert isinstance(error, WorkerFailure)
            assert not any(secret in error.message for secret in ("fixture-bucket", "127.0.0.1", "fixture-secret"))
            assert len(requests) == 1


@pytest.mark.parametrize("transport", [serve_gets, inject_gets], ids=["loopback", "sdk"])
def test_raw_downloads_concurrently_across_items(transport, configured, tmp_path, monkeypatch):
    from b2_dataset_chunks.raw_reader import RawReader
    from b2_dataset_chunks.storage import load_config

    barrier = Barrier(3, timeout=5)
    lock = Lock()
    active = peak = 0

    def handler(path):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(active, peak)
        try:
            barrier.wait()
            return 200, b"x"
        finally:
            with lock:
                active -= 1

    rows = tmp_path / "rows.json"
    rows.write_text('{"items":[{"files":[{"path":"a","size":1},{"path":"b","size":1}]},{"files":[{"path":"c","size":1}]}]}')
    with transport(handler, monkeypatch), RawReader(load_config(), "source/", rows, 2, 3, dict) as reader:
        assert reader.__getitems__([0, 1]) == [(0, {"a": b"x", "b": b"x"}), (1, {"c": b"x"})]
        assert reader.storage.client.meta.config.max_pool_connections == peak == 3
