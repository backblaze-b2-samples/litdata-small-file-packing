import io
import socket
import sys

import pytest
from boto3.exceptions import S3UploadFailedError
from botocore.exceptions import (
    ClientError,
    ConnectionClosedError,
    ConnectTimeoutError,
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


def put_error(code, status=None):
    return ClientError({
        "Error": {"Code": code, "Message": "private-endpoint fixture-bucket"},
        "ResponseMetadata": {"HTTPStatusCode": status},
    }, "PutObject")


@pytest.mark.parametrize("failure", [
    put_error("RequestTimeout", 400), put_error("SlowDown"), put_error("ServiceUnavailable"),
    put_error("InternalError"), put_error("Other", 502), put_error("Other", 429),
    ConnectTimeoutError(endpoint_url="https://private-endpoint"),
    ReadTimeoutError(endpoint_url="https://private-endpoint"),
])
def test_upload_retries_a_transient_error_with_a_fresh_stream(s3, tmp_path, monkeypatch, upload_backoff, failure):
    from b2_dataset_chunks.cli import main

    folder = tmp_path / "input"
    folder.mkdir()
    (folder / "sample.bin").write_bytes(b"dataset payload")
    send = s3.upload_fileobj
    attempts = []

    def lose_first_transfer(file, bucket, key, **kwargs):
        attempts.append(file)
        if len(attempts) == 1:
            assert file.read() == b"dataset payload"
            file.close()
            if isinstance(failure, ClientError):
                raise S3UploadFailedError("private-endpoint fixture-bucket") from failure
            raise failure
        send(file, bucket, key, **kwargs)

    monkeypatch.setattr(s3, "upload_fileobj", lose_first_transfer)
    assert main(["upload", "demo", str(folder), "--json"]) == 0
    assert len(attempts) == 2 and len(upload_backoff) == 1
    assert s3.objects[ROOT + "demo/raw/sample.bin"][0].body == b"dataset payload"


@pytest.mark.parametrize(("failure", "cause", "retryable"), [
    (put_error("RequestTimeout", 400), "RequestTimeout", True),
    (ConnectionClosedError(endpoint_url="https://private-endpoint", request="fixture-bucket"), "connection closed", True),
    (ReadTimeoutError(endpoint_url="https://private-endpoint"), "timed out", True),
    (EndpointConnectionError(endpoint_url="private-endpoint", error=socket.gaierror("fixture-bucket")), "name resolution failed", True),
    (put_error("private-endpoint"), "request rejected", False),
    (put_error("AccessDenied", 403), "AccessDenied", False),
    (put_error("NoSuchBucket", 404), "NoSuchBucket", False),
])
def test_upload_reports_safe_cause_and_the_object(
    s3, tmp_path, monkeypatch, capsys, upload_backoff, failure, cause, retryable,
):
    from b2_dataset_chunks.cli import main

    folder = tmp_path / "input"
    folder.mkdir()
    (folder / "sample.bin").touch()

    attempts = []

    def fail(*args, **kwargs):
        attempts.append(None)
        if isinstance(failure, ClientError):
            # boto3 upload_file uses implicit exception chaining.
            try:
                raise failure
            except ClientError as exc:
                raise S3UploadFailedError(str(exc)) from None
        raise failure

    monkeypatch.setattr(s3, "upload_fileobj", fail)
    assert main(["upload", "demo", str(folder), "--json"]) == 1
    result = capsys.readouterr()
    assert not result.out
    assert cause in result.err and "sample.bin" in result.err
    if cause != "AccessDenied":
        assert f"Could not complete upload for object 'sample.bin' under prefix {ROOT + 'demo/raw/'!r} ({cause})." in result.err
    assert "private-endpoint" not in result.err and BUCKET not in result.err
    if retryable:
        assert 2 <= len(attempts) <= 10
        assert len(upload_backoff) == len(attempts) - 1
        assert 120 <= sum(upload_backoff) <= 200
        assert upload_backoff[:3] == sorted(set(upload_backoff[:3]))
    else:
        assert len(attempts) == 1 and not upload_backoff


def test_upload_detects_a_source_change_before_waiting_to_retry(s3, tmp_path, monkeypatch, capsys, upload_backoff):
    from b2_dataset_chunks.cli import main

    folder = tmp_path / "input"
    folder.mkdir()
    source = folder / "sample.bin"
    source.write_bytes(b"original")

    def change_source(*args, **kwargs):
        source.write_bytes(b"changed")
        raise put_error("RequestTimeout", 400)

    monkeypatch.setattr(s3, "upload_fileobj", change_source)
    assert main(["upload", "demo", str(folder), "--json"]) == 1
    assert "Input file changed during upload" in capsys.readouterr().err
    assert not upload_backoff
