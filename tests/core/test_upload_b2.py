import io
import socket
import sys

import pytest
from botocore.exceptions import (
    ClientError,
    ConnectionClosedError,
    EndpointConnectionError,
    ReadTimeoutError,
)

ROOT = "sample/fixture/"
BUCKET = "fixture-bucket"


@pytest.mark.parametrize(("filename", "prefix", "reason"), [
    ("line\nbreak", "", "control character"),
    ("del\x7fete", "", "control character"),
    ("emoji😀-" + "é" * 10 + ".bin", "x" * 986 + "/", "1,024 UTF-8 bytes"),
])
def test_invalid_upload_keys_fail_before_any_request(s3, tmp_path, monkeypatch, capsys, filename, prefix, reason):
    from b2_dataset_chunks.cli import main

    folder = tmp_path / "input"
    folder.mkdir()
    (folder / filename).touch()

    def no_request(*args, **kwargs):
        pytest.fail("B2 was called for an invalid upload key")

    monkeypatch.setattr(s3, "get_paginator", no_request)
    args = ["upload", "demo", str(folder), "--json"]
    if prefix:
        args += ["--prefix", prefix]
    assert main(args) == 2
    result = capsys.readouterr()
    assert not result.out
    assert repr(filename)[1:-1] in result.err
    assert reason in result.err
    assert "pack --folder" in result.err


@pytest.mark.parametrize("suffix", ["tab\tfile", "delete\x7f", "😀" * 256])
@pytest.mark.parametrize("boundary", ["client", "double"])
def test_direct_writes_and_s3_double_refuse_invalid_object_keys(s3, suffix, boundary):
    from b2_dataset_chunks.storage import B2Storage, InputError, load_config

    storage = B2Storage(load_config())
    key = ROOT + suffix
    if boundary == "client":
        with pytest.raises(InputError):
            storage.put_json(key, {})
    else:
        with pytest.raises(ClientError):
            s3.put_object(Bucket=BUCKET, Key=key, Body=b"")
    assert not s3.objects


@pytest.mark.parametrize("terminal", [True, False])
def test_progress_limits_updates_but_always_prints_start_and_completion(monkeypatch, terminal):
    from b2_dataset_chunks import cli

    class Stream(io.StringIO):
        def isatty(self):
            return terminal

    stream = Stream()
    times = iter([0, 0.01, 0.17, 0.33, 0.66, 1.01, 1.03])
    monkeypatch.setattr(cli, "monotonic", lambda: next(times), raising=False)
    monkeypatch.setattr(sys, "stderr", stream)
    reporter = cli.Reporter()
    for n in range(7):
        reporter.progress("Uploading", n, 6, n, 6)

    lines = stream.getvalue().splitlines()
    assert "0 of 6" in lines[0] and "6 of 6" in lines[-1]
    assert len(lines) == (5 if terminal else 3)
    assert ("\r" in stream.getvalue()) is terminal
    assert stream.getvalue().endswith("\n")


@pytest.mark.parametrize(("failure", "cause"), [
    (ClientError({"Error": {"Code": "SlowDown", "Message": "private-endpoint fixture-bucket"}}, "PutObject"), "SlowDown"),
    (ConnectionClosedError(endpoint_url="https://private-endpoint", request="fixture-bucket"), "connection closed"),
    (ReadTimeoutError(endpoint_url="https://private-endpoint"), "timed out"),
    (EndpointConnectionError(endpoint_url="private-endpoint", error=socket.gaierror("fixture-bucket")), "name resolution failed"),
    (ClientError({"Error": {"Code": "private-endpoint", "Message": "fixture-bucket"}}, "PutObject"), "request rejected"),
])
def test_upload_reports_safe_cause_and_the_object(s3, tmp_path, monkeypatch, capsys, failure, cause):
    from b2_dataset_chunks.cli import main

    folder = tmp_path / "input"
    folder.mkdir()
    (folder / "sample.bin").touch()

    def fail(*args, **kwargs):
        raise failure

    monkeypatch.setattr(s3, "upload_fileobj", fail)
    assert main(["upload", "demo", str(folder), "--json"]) == 1
    result = capsys.readouterr()
    assert not result.out
    assert cause in result.err and "sample.bin" in result.err
    assert "private-endpoint" not in result.err and BUCKET not in result.err
