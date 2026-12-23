import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Event, Thread
from time import monotonic
from urllib.parse import urlsplit

import pytest

ROOT = "sample/fixture/"
PACKED = ROOT + "demo/v1/"
SECOND_RANGE = "bytes=8388608-"


# The SDK and transfer manager give up after at most 10 requests here, so 12 needs the sample's own retries.
@pytest.mark.parametrize("stalls", [1, 12, None])
def test_stalled_b2_range_is_retried_within_chunk_wait_limit(s3, tmp_path, monkeypatch, stalls):
    from b2_dataset_chunks import litdata_io, open_dataset, packing, storage
    from b2_dataset_chunks.catalog import Catalog

    sent = []
    resume = Event()
    blobs = {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_HEAD(self):
            self.respond()

        def do_GET(self):
            self.respond()

        def respond(self):
            key = urlsplit(self.path).path.removeprefix("/fixture-bucket/").removeprefix("/")
            data = blobs[key]
            byte_range = self.headers.get("Range", "")
            sent.append((self.command, key, byte_range, monotonic(), self.headers["User-Agent"]))
            if byte_range.startswith(SECOND_RANGE):
                attempts = sum(row[2].startswith(SECOND_RANGE) for row in sent)
                if stalls is None or attempts <= stalls:
                    resume.wait(90)
                    return
            headers = {"ETag": '"local-etag"'}
            if byte_range:
                span = re.fullmatch(r"bytes=(\d+)-(\d*)", byte_range)
                start = int(span[1])
                stop = min(len(data) - 1, int(span[2])) if span[2] else len(data) - 1
                headers["Content-Range"] = f"bytes {start}-{stop}/{len(data)}"
                data = data[start:stop + 1]
            self.send_response(206 if byte_range else 200)
            self.send_header("Content-Length", str(len(data)))
            for name, value in headers.items():
                self.send_header(name, value)
            self.end_headers()
            if self.command == "GET":
                self.wfile.write(data)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        monkeypatch.setattr(litdata_io, "STREAM_CONNECT_TIMEOUT", 0.25)
        monkeypatch.setattr(litdata_io, "STREAM_READ_TIMEOUT", 0.25)
        monkeypatch.setattr(litdata_io, "STREAM_TOTAL_ATTEMPTS", 2)
        source = tmp_path / "input"
        source.mkdir()
        payload = b"q" * (9 * 1024 * 1024)
        (source / "sample").write_bytes(payload)
        catalog = Catalog(storage.B2Storage(storage.load_config()))
        packing.pack_dataset(
            catalog, "demo", folder=source, from_prefix=None,
            chunk_bytes=16_000_000, workers=1, include_sensitive=False,
            note=lambda message: None, report=lambda *args: None,
        )
        blobs.update({key: versions[0].body for key, versions in s3.objects.items()})
        endpoint = f"http://127.0.0.1:{server.server_port}"
        monkeypatch.setattr(storage.B2Config, "endpoint_url", property(lambda self: endpoint))
        monkeypatch.setenv("NO_PROXY", "127.0.0.1")
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            reader = open_dataset("demo")
            start = monotonic()
            if stalls is None:
                monkeypatch.setattr(storage, "READ_RETRY_SECONDS", 0)
                with pytest.raises(RuntimeError, match="packed read stalled") as error:
                    next(iter(reader))
                message = str(error.value)
                assert PACKED in message and "retry" in message.lower()
                assert "cache limit" in message and "connection" in message
                assert "127.0.0.1" not in message and "fixture-bucket" not in message
            else:
                assert next(iter(reader))["data"] == payload
            assert monotonic() - start < 40
        finally:
            resume.set()
            server.shutdown()
            thread.join(5)

    retries = [row for row in sent if row[2].startswith(SECOND_RANGE)]
    if stalls is None:
        # The SDK bounds HTTP retries and the transfer manager bounds its own read attempts.
        assert 2 <= len(retries) <= 10
    else:
        assert len(retries) == stalls + 1
    assert 0 < retries[1][3] - retries[0][3] < 15
    assert any(row[0] == "HEAD" for row in sent)
    assert any(row[2].startswith("bytes=0-8388607") for row in sent)
    assert all("b2ai-litdata-small-file-packing" in row[4] for row in sent)
