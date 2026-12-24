import hashlib
import json
import re
import weakref
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from types import SimpleNamespace
from urllib.parse import unquote, urlsplit

import pytest
from fake_s3 import FakeS3
from streaming_transport import install_transport, run_spawn_reader, store_objects

from b2_dataset_chunks.storage import make_s3_client

ROOT = "sample/fixture/"
SOURCE = "protected/source/"
# The s3 fixture replaces this function, and one test needs the real client.
REAL_S3_CLIENT = make_s3_client
PACKED = ROOT + "sample/v1/"
INLINE = ["--packed-workers", "0", "--raw-workers", "0", "--repeats", "1", "--cooldown", "0"]


@pytest.fixture(scope="module")
def bundles(tmp_path_factory):
    from b2_dataset_chunks import packing, storage
    from b2_dataset_chunks.catalog import Catalog

    root = tmp_path_factory.mktemp("benchmarks")
    item = root / "item.py"
    item.write_text("def build_item(files):\n    return {'converted': files[0].read_bytes().upper()}\n")
    results = {}
    for custom in (False, True):
        fake = FakeS3()
        files = {"a": b"small source", "b": b"q" * (9 * 1024 * 1024) if not custom else b"other source"}
        for name, body in files.items():
            fake.put_object(Bucket="fixture-bucket", Key=SOURCE + name, Body=body)
        config = storage.B2Config(ROOT, "fixture-id", "fixture-key", "fixture-bucket", "fixture-region")
        with pytest.MonkeyPatch.context() as change:
            change.setattr(storage, "make_s3_client", lambda config, fake=fake: fake)
            packing.pack_dataset(
                Catalog(storage.B2Storage(config)), "sample", folder=None, from_prefix=SOURCE, workers=2,
                chunk_bytes=16_000_000, include_sensitive=False, item_fn=f"{item}:build_item" if custom else None,
                note=lambda message: None, report=lambda *args: None,
            )
        results[custom] = {key: versions[0].body for key, versions in fake.objects.items()}
    return results


def seed(s3, objects):
    for key, body in objects.items():
        s3.put_object(Bucket="fixture-bucket", Key=key, Body=body)


@pytest.mark.parametrize("custom", [False, True])
def test_benchmark_reports_cold_reads_and_distinguishes_transformed_bytes(
    s3, bundles, tmp_path, monkeypatch, capsys, custom,
):
    from b2_dataset_chunks import comparison
    from b2_dataset_chunks.cli import main

    objects = bundles[custom]
    seed(s3, objects)
    data = tmp_path / "bucket"
    store_objects(data, objects)
    log = tmp_path / "requests.log"
    install_transport(monkeypatch, data, log)
    read = s3.get_object
    raw_reads = []

    def track_raw(**kwargs):
        if kwargs["Key"].startswith(SOURCE):
            raw_reads.append(kwargs["Key"])
        return read(**kwargs)

    monkeypatch.setattr(s3, "get_object", track_raw)
    monkeypatch.setattr(comparison, "sleep", lambda _: None)
    if custom:
        parent = tmp_path / "physical"
        parent.mkdir()
        alias = tmp_path / "alias"
        alias.symlink_to(parent, target_is_directory=True)
        report_dir = alias / "reports"
    else:
        report_dir = tmp_path / "reports"
    assert main(["benchmark", "sample", *INLINE, "--cooldown", "1", "--report-dir", str(report_dir), "--json"]) == 0
    capture = capsys.readouterr()
    result = json.loads(capture.out)
    assert result["version"] == "v1" and result["read_order"] == ["packed", "raw"]
    assert "packed" in capture.err.lower() and SOURCE in capture.err
    assert "Planned 1 read per source" in capture.err
    assert "Waiting 1 second before packed read." in capture.err
    progress = [
        line.split(",", 1)[0] for line in capture.err.splitlines()
        if line.startswith(("Packed read ", "Raw read "))
    ]
    boundaries = [line for line in progress if not line.endswith("1 of 2")]
    assert boundaries == [
        "Packed read 0 of 2", "Packed read 2 of 2",
        "Raw read 0 of 2", "Raw read 2 of 2",
    ]
    assert sorted(raw_reads) == [SOURCE + "a", SOURCE + "b"]
    assert result["raw"]["requests"]["count"] == 2
    assert result["raw"]["requests"]["label"] == "estimated"
    assert result["packed"]["requests"]["label"] == "estimated"  # Metadata GET uses the in-memory double.
    assert result["packed"]["bytes"] == sum(
        len(body) for key, body in objects.items() if key.startswith(PACKED) and key.endswith((".bin", "/index.json"))
    )
    checks = result["verification"]
    expected_mode = "independent" if custom else "raw_digest_match"
    assert checks["mode"] == expected_mode
    assert (result["packed"]["sha256"] == result["raw"]["sha256"]) is not custom
    report = Path(result["report_dir"])
    json_report = (report / "run.json").read_text()
    record = json.loads(json_report)
    assert record == json.loads(s3.objects[result["prefix"] + "run.json"][0].body)
    markdown = (report / "benchmark.md").read_text()
    assert "estimated" in markdown and "Packed, Raw" in markdown
    assert "Median" in markdown and "range" in markdown and "Extra attempts" in markdown
    assert "request rate limit per account" in markdown
    assert ("packed_checksum" if custom else "matching raw-file digests") in markdown
    if custom:
        assert "Custom item payloads and raw files" in markdown
        assert "verified independently" in markdown
    assert json_report.startswith('{\n  "')
    assert s3.objects[result["prefix"] + "benchmark.md"][0].body == markdown.encode()
    assert all("fixture-bucket" not in text for text in (capture.out, capture.err, markdown))


@pytest.mark.parametrize(("packed_requests", "raw_requests", "packed_seconds", "raw_seconds", "comparison"), [
    (62, 17224, 2.0, 5.0, "used fewer HTTP requests and finished faster"),
    (5, 2, 5.0, 2.0, "used more HTTP requests and finished more slowly"),
    (5, 5, 2.0, 2.0, "used the same number of HTTP requests and took the same time"),
])
def test_benchmark_report_compares_recorded_results(
    packed_requests, raw_requests, packed_seconds, raw_seconds, comparison,
):
    from b2_dataset_chunks.benchmark import _markdown

    def read(requests, seconds):
        counts = {"count": requests, "label": "measured", "method": "Counted attempts.", "extra_attempts": 0}
        run = {"items": 2, "bytes": 500, "seconds_total": seconds, "seconds_open": 0.1, "seconds_wait": 0.2,
               "seconds_consume": 0.3, "requests": counts, "cooldown_seconds": 65, "peak_cache_bytes": 500}
        return {"items": 2, "bytes": 500, "median_seconds": seconds, "range_seconds": [seconds, seconds],
                "requests": counts, "runs": [run], "sha256": "hash"}

    chunks = 21 if packed_requests == 62 else 2
    report = _markdown({
        "packed_prefix": "sample/packed/", "raw_prefix": "sample/raw/", "read_order": ["packed", "raw"],
        "configuration": {"packed_workers": 8, "raw_workers": 12, "raw_threads": 32, "repeats": 1,
                          "cooldown": 65, "cooldown_reason": "Account rate limit.",
                          "packed_batch_size": 1, "raw_batch_size": 2, "cache_limit_bytes": 512_000_000},
        "packed": {**read(packed_requests, packed_seconds), "chunks": chunks},
        "raw": read(raw_requests, raw_seconds),
        "verification": {"summary": "Verified all items."},
    }).decode()
    assert comparison in report
    assert f"{packed_requests - chunks:,} more requests than its {chunks:,} chunks" in report
    assert all(term in report for term in ("index GET", "one HEAD per chunk", "range GETs"))


def test_custom_benchmark_workers_return_only_the_packed_checksum():
    from b2_dataset_chunks.benchmark import _hash_custom
    from b2_dataset_chunks.integrity import packed_checksum

    fields = {"body": b"bytes", "label": "text"}
    assert _hash_custom(dict(fields, index=0, checksum="source")) == packed_checksum(fields)


def test_benchmark_refuses_folder_sources_and_corrupt_raw_objects(s3, bundles, tmp_path, monkeypatch, capsys):
    from b2_dataset_chunks.cli import main

    objects = bundles[False]
    seed(s3, objects)
    receipt = json.loads(objects[PACKED + "version.json"])
    receipt["source"] = {"kind": "folder", "prefix": None}
    s3.put_object(Bucket="fixture-bucket", Key=PACKED + "version.json", Body=json.dumps(receipt).encode())
    assert main(["benchmark", "sample", "--json"]) == 2
    capture = capsys.readouterr()
    assert not capture.out and "no raw objects" in capture.err
    s3.put_object(Bucket="fixture-bucket", Key=PACKED + "version.json", Body=objects[PACKED + "version.json"])
    data = tmp_path / "objects"
    store_objects(data, objects)
    install_transport(monkeypatch, data, tmp_path / "requests")
    s3.put_object(Bucket="fixture-bucket", Key=SOURCE + "a", Body=b"small sourcb")
    assert main(["benchmark", "sample", *INLINE, "--json"]) == 1
    capture = capsys.readouterr()
    assert not capture.out and "SHA-256" in capture.err
    assert not any("/runs/" in key for key in s3.objects)


@pytest.mark.parametrize(("field", "value", "message"), [
    ("index", 0, "invalid or repeated item index"),
    ("converted", b"changed", "failed packed checksum verification"),
])
def test_benchmark_rejects_repeated_or_corrupt_packed_items(
    s3, bundles, tmp_path, monkeypatch, capsys, field, value, message,
):
    from b2_dataset_chunks import litdata_io
    from b2_dataset_chunks.cli import main

    objects = bundles[True]
    seed(s3, objects)
    data = tmp_path / "bucket"
    store_objects(data, objects)
    install_transport(monkeypatch, data, tmp_path / "requests")
    open_version = litdata_io.open_verified_version

    first = {}

    def alter_second(item):
        if item["index"] == 0:
            first.update(item)
            return item
        return first if field == "index" else {**item, field: value}

    def open_with_transform(*args, **kwargs):
        return open_version(*args, transform=alter_second, **kwargs)

    monkeypatch.setattr(litdata_io, "open_verified_version", open_with_transform)
    assert main(["benchmark", "sample", *INLINE, "--json"]) == 1
    result = capsys.readouterr()
    assert not result.out and message in result.err
    assert PACKED in result.err
    assert "Raw read" not in result.err
    assert not any("/runs/" in key for key in s3.objects)


def test_run_round_trip_lists_and_deletes_only_its_files(s3, tmp_path, capsys):
    from b2_dataset_chunks import read_run_file, save_run
    from b2_dataset_chunks.cli import main

    checkpoint = tmp_path / "artifact"
    checkpoint.write_bytes(b"checkpoint payload")
    run = save_run("sample", {"kind": "training", "items": 3}, {"checkpoint.bin": checkpoint, "report.md": b"Report"})
    prefix = run["prefix"]
    assert next(iter(s3.objects)) == prefix + "owner.json"
    assert list(s3.objects)[-1] == prefix + "run.json"
    assert run["files"] == {
        "checkpoint.bin": {"size": len(b"checkpoint payload"), "sha256": hashlib.sha256(b"checkpoint payload").hexdigest()},
        "report.md": {"size": len(b"Report"), "sha256": hashlib.sha256(b"Report").hexdigest()},
    }
    assert read_run_file("sample", run["run"], "checkpoint.bin") == b"checkpoint payload"
    assert json.loads(read_run_file("sample", run["run"], "run.json"))["items"] == 3
    assert main(["list", "sample", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["items"][0]["prefix"] == prefix
    assert main(["delete", "sample", "--run", run["run"], "--yes", "--json"]) == 0
    assert not s3.objects


def test_real_spawned_benchmark_reader_logs_all_chunk_and_index_attempts(configured, bundles, tmp_path):
    run, log = run_spawn_reader(tmp_path, bundles[False], """
import json
from b2_dataset_chunks import compare_sources

def from_packed(item):
    return item["path"]

def from_raw(files):
    return next(iter(files))

if __name__ == '__main__':
    batches = []
    def make_consumer():
        run = []
        batches.append(run)
        return run.extend
    result = compare_sources(
        'sample', batch_size=1, packed_workers=2, raw_workers=2, raw_threads=1, repeats=1, cooldown=0,
        from_packed=from_packed, from_raw=from_raw, collate=list, make_consumer=make_consumer,
    )
    assert batches == [["a", "b"], ["a", "b"]]
    print(json.dumps({side: result[side]["requests"] for side in ("packed", "raw")}))
""")
    assert run.returncode == 0, run.stderr
    counts = json.loads(run.stdout)
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    index_reads = [row for row in rows if row["key"].endswith("/index.json")]
    chunks = [row for row in rows if row["key"].endswith(".bin")]
    assert len(index_reads) == 1
    assert len({row["pid"] for row in chunks}) == 2
    assert counts["packed"]["count"] == len(chunks) + len(index_reads)
    assert counts["raw"]["count"] == 2
    raw_attempts = [row for row in rows if row["key"].startswith(SOURCE)]
    assert len(raw_attempts) == 2 and len({row["pid"] for row in raw_attempts}) == 2
    assert counts["packed"]["label"] == counts["raw"]["label"] == "measured"


def test_spawned_comparison_notices_worker_exit_with_shared_tensors(configured, bundles, tmp_path):
    run, _ = run_spawn_reader(tmp_path, bundles[False], """
import json
from time import perf_counter

import torch
from torch.utils.data.dataloader import _MultiProcessingDataLoaderIter

from b2_dataset_chunks import compare_sources

# macOS uses this strategy by default. It starts a helper process in each worker that shares a tensor.
torch.multiprocessing.set_sharing_strategy("file_system")

def size(sample):
    return len(sample)

if __name__ == "__main__":
    pauses = []
    shutdown = _MultiProcessingDataLoaderIter._shutdown_workers
    def timed(iterator):
        started = perf_counter()
        shutdown(iterator)
        pauses.append(perf_counter() - started)
    _MultiProcessingDataLoaderIter._shutdown_workers = timed
    compare_sources(
        "sample", batch_size=1, packed_workers=1, raw_workers=1, raw_threads=1, repeats=1, cooldown=0,
        from_packed=size, from_raw=size, collate=torch.tensor, make_consumer=lambda: lambda batch: None,
    )
    print(json.dumps(pauses))
""")
    assert run.returncode == 0, run.stderr
    # PyTorch waits up to five seconds for each worker whose exit it cannot see.
    pauses = json.loads(run.stdout)
    assert len(pauses) >= 2 and max(pauses) < 4, pauses


def test_independent_http_counts_match_benchmark_with_injected_503_retry(s3, bundles, tmp_path, monkeypatch, capsys):
    from b2_dataset_chunks import storage
    from b2_dataset_chunks.cli import main

    objects = bundles[False]
    seed(s3, objects)
    requests = []
    failed = False
    raw_failures = iter((b"<Error><Code>SlowDown</Code></Error>", b"unparseable response body"))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_HEAD(self):
            self.respond()

        def do_GET(self):
            self.respond()

        def respond(self):
            nonlocal failed
            key = unquote(urlsplit(self.path).path).removeprefix("/").removeprefix("fixture-bucket/")
            byte_range = self.headers.get("Range")
            requests.append((self.command, key, byte_range))
            if key.startswith(PACKED) and key.endswith(".bin") and self.command == "GET" and not failed:
                failed = True
                self.send_response(503)
                self.end_headers()
                return
            if key == SOURCE + "a" and (body := next(raw_failures, None)) is not None:
                self.send_response(503)
                self.end_headers()
                self.wfile.write(body)
                return
            body = objects[key]
            if byte_range:
                match = re.fullmatch(r"bytes=(\d+)-(\d*)", byte_range)
                begin = int(match[1])
                end = int(match[2]) if match[2] else len(body) - 1
                end = min(end, len(body) - 1)
                content_range = f"bytes {begin}-{end}/{len(body)}"
                body = body[begin:end + 1]
            self.send_response(206 if byte_range else 200)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("ETag", '"fixture-etag"')
            if byte_range:
                self.send_header("Content-Range", content_range)
            self.end_headers()
            if self.command == "GET":
                self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        local = f"http://127.0.0.1:{server.server_port}"
        client = REAL_S3_CLIENT

        # Keep discovery and report writes on the double. Both timed readers use actual S3 clients.
        monkeypatch.setattr(storage, "make_s3_client", lambda config: client(config) if config.request_log else s3)
        monkeypatch.setattr(storage.B2Config, "endpoint_url", property(lambda self: local))
        monkeypatch.setenv("NO_PROXY", "127.0.0.1")
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            assert main(["benchmark", "sample", *INLINE, "--report-dir", str(tmp_path / "reports"), "--json"]) == 0
        finally:
            server.shutdown()
            thread.join(5)
    data = json.loads(capsys.readouterr().out)
    assert failed
    packed = [row for row in requests if row[1].startswith(PACKED)]
    raw = [row for row in requests if row[1].startswith(SOURCE)]
    assert any(row[0] == "HEAD" for row in packed)
    assert any(row[2] and row[2].startswith("bytes=8388608-") for row in packed)
    assert sum(row[1].endswith("/index.json") for row in packed) == 1
    assert data["packed"]["requests"]["label"] == data["raw"]["requests"]["label"] == "measured"
    assert data["packed"]["requests"]["count"] == len(packed)
    assert data["raw"]["requests"]["count"] == len(raw) == 4
    assert data["raw"]["requests"]["extra_attempts"] == 2


def test_benchmark_checks_report_permissions_before_reading(s3, tmp_path, monkeypatch, capsys):
    from b2_dataset_chunks.cli import main

    reports = tmp_path / "reports"
    reports.mkdir()
    reports.chmod(0o500)

    def unexpected(operation):
        pytest.fail("Benchmark read from B2 before checking the report directory")

    monkeypatch.setattr(s3, "get_paginator", unexpected)
    assert main(["benchmark", "sample", *INLINE, "--report-dir", str(reports)]) == 1
    assert "Permission denied" in capsys.readouterr().err
    assert not list(reports.iterdir())


def test_failed_second_local_report_leaves_no_completed_run(s3, bundles, tmp_path, monkeypatch, capsys):
    from datetime import UTC, datetime

    from b2_dataset_chunks import runs
    from b2_dataset_chunks.cli import main

    class Clock:
        @staticmethod
        def now(tz):
            return datetime(2026, 1, 1, tzinfo=UTC)

    monkeypatch.setattr(runs, "datetime", Clock)
    objects = bundles[False]
    seed(s3, objects)
    data = tmp_path / "bucket"
    store_objects(data, objects)
    install_transport(monkeypatch, data, tmp_path / "requests")
    reports = tmp_path / "reports"
    directory = reports / "benchmark-20260101T000000.000000Z"
    directory.mkdir(parents=True)
    markdown = directory / "benchmark.md"
    markdown.write_bytes(b"existing")
    assert main(["benchmark", "sample", *INLINE, "--report-dir", str(reports), "--json"]) == 2
    capture = capsys.readouterr()
    assert "overwrite" in capture.err and not capture.out
    assert (directory / "run.json").is_file() and markdown.read_bytes() == b"existing"
    assert not any(key.endswith("/run.json") for key in s3.objects)


def test_save_run_refuses_to_publish_a_receipt_after_failed_readback(s3, monkeypatch):
    from b2_dataset_chunks import save_run
    from b2_dataset_chunks.catalog import Catalog
    from b2_dataset_chunks.storage import B2Storage, StorageError, load_config

    put_object = s3.put_object

    def alter(**kwargs):
        if kwargs["Key"].endswith("/report.md"):
            kwargs["Body"] = b"changed!"
        return put_object(**kwargs)

    monkeypatch.setattr(s3, "put_object", alter)
    with pytest.raises(StorageError, match="SHA-256"):
        save_run("sample", {"kind": "training"}, {"report.md": b"original"})
    assert not any(key.endswith("/run.json") for key in s3.objects)

    catalog = Catalog(B2Storage(load_config()))
    ready, [run] = catalog.list_records("sample")
    assert ready == catalog.list_completed("sample") == []
    assert (run["kind"], run["status"], run["count"]) == ("run", "unfinished", 2)
    assert f"--run {run['name']} " in run["delete_command"]


@pytest.mark.parametrize("oversized", [False, True])
def test_read_run_file_rejects_modified_artifacts(s3, monkeypatch, oversized):
    from b2_dataset_chunks import read_run_file, save_run
    from b2_dataset_chunks.storage import StorageError

    run = save_run("sample", {"kind": "training"}, {"report.md": b"original"})
    key = run["prefix"] + "report.md"
    get_object = s3.get_object

    class NeverRead:
        def read(self, *args):
            pytest.fail("Read an oversized run file")

        def close(self):
            pass

    def alter(**kwargs):
        response = get_object(**kwargs)
        if kwargs["Key"] == key and oversized:
            response.update(Body=NeverRead(), ContentLength=100)
        return response

    s3.put_object(Bucket="fixture-bucket", Key=key, Body=b"changed!")
    monkeypatch.setattr(s3, "get_object", alter)
    with pytest.raises(StorageError, match="size" if oversized else "SHA-256"):
        read_run_file("sample", run["run"], "report.md")


def test_read_run_file_rejects_invalid_receipt_digest_before_opening_artifact(s3, monkeypatch):
    from b2_dataset_chunks import read_run_file, save_run
    from b2_dataset_chunks.storage import StorageError

    run = save_run("sample", {"kind": "training"}, {"report.md": b"original"})
    run["files"]["report.md"]["sha256"] = "invalid"
    seed(s3, {run["prefix"] + "run.json": json.dumps(run).encode()})
    get_object = s3.get_object
    opened = []

    def record_get(**kwargs):
        opened.append(kwargs["Key"])
        return get_object(**kwargs)

    monkeypatch.setattr(s3, "get_object", record_get)
    with pytest.raises(StorageError, match="has no valid size and SHA-256 in the receipt"):
        read_run_file("sample", run["run"], "report.md")
    assert run["prefix"] + "report.md" not in opened


@pytest.mark.parametrize("shuffle", [False, True])
def test_compare_sources_uses_native_streaming_and_releases_each_cache(s3, bundles, tmp_path, monkeypatch, shuffle):
    import litdata

    from b2_dataset_chunks import compare_sources, comparison, litdata_io

    objects = bundles[False]
    seed(s3, objects)
    clock = 0
    waits = []
    notes = []
    batches = []
    caches = []
    consumers = []
    packed_loaders = []
    original_open = litdata_io.open_verified_version
    original_loader = litdata.StreamingDataLoader

    def streaming_loader(dataset, *args, **kwargs):
        assert isinstance(dataset, litdata_io.VerifiedDataset)
        assert dataset.shuffle == shuffle
        packed_loaders.append(dataset._snapshot)
        return original_loader(dataset, *args, **kwargs)

    def advance(seconds):
        nonlocal clock
        waits.append(seconds)
        clock += seconds

    def open_packed(*args, **kwargs):
        nonlocal clock
        assert all(not directory.exists() for directory in caches)
        cache = kwargs["cache_dir"]
        assert not cache.exists() or not any(cache.iterdir())
        reader = original_open(*args, **kwargs)
        caches.append(reader._snapshot.parent)
        clock += 1 + 2 * len(caches)
        return reader

    def consumer_factory():
        nonlocal clock
        assert all(not directory.exists() for directory in caches)
        assert all(ref() is None for ref in consumers)
        clock += 17
        run = []
        batches.append(run)

        def consume(batch):
            nonlocal clock
            clock += 2
            run.extend(batch)

        consumers.append(weakref.ref(consume))
        return consume

    monkeypatch.setattr(litdata_io, "open_verified_version", open_packed)
    monkeypatch.setattr(litdata, "StreamingDataLoader", streaming_loader)
    monkeypatch.setattr(comparison, "sleep", advance)
    monkeypatch.setattr(comparison, "perf_counter", lambda: clock)
    data = tmp_path / "store"
    store_objects(data, objects)
    install_transport(monkeypatch, data, tmp_path / "transport")
    result = compare_sources(
        "sample", batch_size=1, from_packed=lambda item: item["path"],
        from_raw=lambda files: next(iter(files)), collate=list, make_consumer=consumer_factory,
        packed_workers=0, raw_workers=0, raw_threads=1, repeats=3, cooldown=7, shuffle=shuffle, seed=1,
        note=notes.append,
    )

    assert result["read_order"] == ["packed", "raw", "raw", "packed", "packed", "raw"]
    assert waits == [7, 7, 7]
    assert notes[0].startswith("Planned 3 reads per source")
    assert "Waiting 7 seconds before packed read." in notes[1]
    expected = ["b", "a"] if shuffle else ["a", "b"]
    assert len(packed_loaders) == 3
    for source, batch in zip(result["read_order"], batches, strict=True):
        assert batch == expected if source == "raw" else sorted(batch) == ["a", "b"]
    assert caches and all(not directory.exists() for directory in caches)
    assert result["region"] == "fixture-region"
    assert result["packed"]["median_seconds"] == 9
    assert result["packed"]["range_seconds"] == [7, 11]
    for side, openings in (("packed", [3, 5, 7]), ("raw", [0, 0, 0])):
        assert [(run["seconds_open"], run["seconds_wait"], run["seconds_consume"], run["items"])
                for run in result[side]["runs"]] == [(opening, 0, 4, 2) for opening in openings]


@pytest.mark.parametrize(("flag", "value"), [
    ("--packed-workers", "-1"), ("--raw-workers", "257"), ("--raw-threads", "0"),
    ("--raw-threads", "257"), ("--repeats", "0"), ("--repeats", "101"),
    ("--cooldown", "-1"), ("--cooldown", "inf"), ("--cooldown", "NaN"),
    ("--cooldown", "3600.01"), ("--cooldown", "1e100"),
])
def test_benchmark_rejects_out_of_range_options_during_parsing(flag, value, capsys):
    from b2_dataset_chunks.cli import main

    assert main(["benchmark", "sample", flag, value]) == 2
    assert f"argument {flag}:" in capsys.readouterr().err


def test_benchmark_parser_defaults_and_removed_option(capsys):
    from b2_dataset_chunks.cli import build_parser, main

    args = build_parser().parse_args(["benchmark", "sample"])
    assert (args.packed_workers, args.raw_workers, args.raw_threads, args.repeats, args.cooldown) == (8, 12, 32, 3, 65)
    assert build_parser().parse_args(["benchmark", "sample", "--cooldown", "3600"]).cooldown == 3600
    assert main(["benchmark", "sample", "--workers", "1"]) == 2
    assert "unrecognized arguments: --workers" in capsys.readouterr().err


def test_compare_sources_validates_options_before_accessing_storage():
    from b2_dataset_chunks import compare_sources
    from b2_dataset_chunks.storage import InputError

    with pytest.raises(InputError, match="--raw-workers"):
        compare_sources(
            "sample", raw_workers=-1, from_packed=dict, from_raw=dict, collate=list,
            make_consumer=lambda: lambda batch: None,
        )


def test_measure_includes_worker_startup_and_excludes_shutdown(monkeypatch):
    from contextlib import contextmanager

    from b2_dataset_chunks import comparison

    now = 0

    class Loader:
        def __iter__(self):
            nonlocal now
            now += 3
            return self

        def __next__(self):
            nonlocal now
            now += 5
            if now >= 17:
                raise StopIteration
            return (0,), "sample"

    @contextmanager
    def open_loader():
        nonlocal now
        now += 2
        yield Loader()
        now += 100

    def consume(indices, batch):
        nonlocal now
        assert indices == (0,)
        assert batch == "sample"
        now += 7

    monkeypatch.setattr(comparison, "perf_counter", lambda: now)
    result = comparison._measure(open_loader, consume, "packed", [4], lambda *args: None)
    assert result == {"source": "packed", "seconds_total": 17, "seconds_open": 2,
                      "seconds_wait": 8, "seconds_consume": 7, "items": 1, "peak_cache_bytes": 0}
    assert now == 122


@pytest.mark.parametrize("interrupted", [True, False])
def test_packed_shutdown_error_does_not_hide_interrupt(s3, monkeypatch, capsys, interrupted):
    from b2_dataset_chunks import benchmark, comparison
    from b2_dataset_chunks.cli import main

    class Loader:
        def __iter__(self):
            return self

        def __next__(self):
            if interrupted:
                raise KeyboardInterrupt
            raise StopIteration

        def _shutdown_workers(self):
            raise RuntimeError("worker shutdown failed")

    def read(*args, **kwargs):
        return comparison._measure(lambda: nullcontext(Loader()), None, "packed", [], lambda *args: None)

    monkeypatch.setattr(benchmark, "benchmark", read)
    if interrupted:
        assert main(["benchmark", "sample", *INLINE]) == 130
        capture = capsys.readouterr()
        assert not capture.out and capture.err.splitlines()[-1] == "Interrupted."
    else:
        with pytest.raises(RuntimeError, match="worker shutdown failed"):
            main(["benchmark", "sample", *INLINE])


@pytest.mark.parametrize(("side", "function"), [("packed", "_hash_default"), ("raw", "_hash_raw")])
def test_benchmark_rejects_a_sample_without_computed_hashes(s3, bundles, tmp_path, monkeypatch, capsys, side, function):
    from b2_dataset_chunks import benchmark
    from b2_dataset_chunks.cli import main

    objects = bundles[False]
    seed(s3, objects)
    data = tmp_path / "store"
    store_objects(data, objects)
    install_transport(monkeypatch, data, tmp_path / "transport")
    monkeypatch.setattr(benchmark, function, lambda sample: [])
    assert main(["benchmark", "sample", *INLINE, "--json"]) == 1
    capture = capsys.readouterr()
    assert not capture.out and "did not include every file" in capture.err
    progress = "Raw read" if side == "raw" else "Packed read"
    assert f"{progress} 0 of 2" in capture.err
    assert not any("/runs/" in key for key in s3.objects)


@pytest.mark.parametrize("side", ["packed", "raw", "collate"])
def test_spawned_compare_returns_safe_callback_errors(configured, bundles, tmp_path, side):
    run, _ = run_spawn_reader(tmp_path, bundles[True], """
import sys
from b2_dataset_chunks import compare_sources

def fail(sample):
    raise RuntimeError("fixture-secret fixture-bucket http://127.0.0.1:1 /private/path")

if __name__ == '__main__':
    side = sys.argv[1]
    try:
        compare_sources(
            'sample', batch_size=1, packed_workers=1, raw_workers=1, raw_threads=1, repeats=1, cooldown=0,
            from_packed=fail if side == 'packed' else dict, from_raw=fail if side == 'raw' else dict,
            collate=fail if side == 'collate' else list, make_consumer=lambda: lambda batch: None,
        )
    except RuntimeError as error:
        print(str(error))
        sys.exit(2)
""", side)
    assert run.returncode == 2
    operation = "Batch collation" if side == "collate" else f"{side.title()} sample conversion"
    assert f"{operation} failed" in run.stdout
    for term in ("fixture-secret", "fixture-bucket", "127.0.0.1:1", "/private/path", "Traceback"):
        assert term not in run.stdout + run.stderr


@pytest.mark.parametrize(("batches", "reason"), [
    ([((0, 0), ())], "invalid or repeated item index"),
    ([((2,), ())], "invalid or repeated item index"),
    ([((False,), ())], "invalid or repeated item index"),
    ([((0,), ())], "did not yield every item exactly once"),
])
def test_measure_checks_raw_indices_independently_of_samples(batches, reason):
    from b2_dataset_chunks.comparison import _measure
    from b2_dataset_chunks.storage import StorageError

    with pytest.raises(StorageError, match=reason):
        _measure(lambda: nullcontext(batches), lambda indices, batch: None, "raw", [1, 1], lambda *args: None)


@pytest.mark.parametrize(
    ("failure", "diagnostic"),
    [
        ("startup", "packed reader stopped"),
        ("worker", "packed reader stopped"),
        ("short", r"did not yield every item exactly once\. Check the loader workers and verify the dataset\."),
    ],
)
def test_measure_rejects_incomplete_packed_epochs(failure, diagnostic):
    from b2_dataset_chunks.comparison import _measure
    from b2_dataset_chunks.storage import StorageError

    class Loader:
        def __iter__(self):
            if failure == "startup":
                raise RuntimeError("DataLoader worker exited: /private/path")
            return batches()

    def batches():
        yield (0,), "first"
        if failure == "worker":
            raise RuntimeError("DataLoader worker exited: /private/path")

    consumed = []
    with pytest.raises(StorageError, match=diagnostic) as error:
        _measure(
            lambda: nullcontext(Loader()), lambda indices, batch: consumed.append(batch),
            "packed", [1, 1], lambda *args: None, prefix=PACKED,
        )
    assert "/private/path" not in str(error.value)
    assert consumed == ([] if failure == "startup" else ["first"])


@pytest.mark.parametrize("coverage", ["missing", "partial", "complete"])
def test_packed_request_counts_require_log_coverage_and_include_extra_attempts(tmp_path, coverage):
    from b2_dataset_chunks.comparison import _request_counts
    from b2_dataset_chunks.request_log import request_id

    log = tmp_path / "requests.log"
    chunk = "chunk-0.bin"
    sources = SimpleNamespace(scope=SimpleNamespace(prefix=PACKED))
    if coverage != "missing":
        attempts = [request_id("GET", PACKED + "index.json"), *[request_id("GET", PACKED + chunk)] * 3]
        if coverage == "complete":
            attempts.append(request_id("HEAD", PACKED + chunk))
        log.write_text("\n".join(attempts) + "\n", encoding="ascii")
    result = _request_counts(sources, "packed", log, {"chunks": {chunk: 8 * 1024 * 1024 + 1}})
    expected = (5, "measured", 1) if coverage == "complete" else (4, "estimated", None)
    assert (result["count"], result["label"], result["extra_attempts"]) == expected


@pytest.mark.parametrize("estimated", [False, True])
def test_summary_reports_fractional_medians_and_marks_mixed_request_counts(estimated):
    from b2_dataset_chunks.comparison import _summary

    summary = _summary([
        {"seconds_total": 6, "requests": {"count": 12, "label": "measured", "method": "HTTP attempts", "extra_attempts": 3}},
        {"seconds_total": 3, "requests": {
            "count": 9, "label": "estimated" if estimated else "measured",
            "method": "Logical requests" if estimated else "HTTP attempts", "extra_attempts": None if estimated else 0,
        }},
    ])
    assert (summary["median_seconds"], summary["range_seconds"]) == (4.5, [3, 6])
    assert summary["requests"] == {
        "count": 10.5, "label": "estimated" if estimated else "measured",
        "method": "Includes runs with estimated request counts." if estimated else "HTTP attempts",
        "extra_attempts": None if estimated else 1.5,
    }


@pytest.mark.parametrize("problem", ["missing", "digest", "layout"])
def test_read_manifest_distinguishes_unverified_content_from_invalid_layout(s3, problem):
    from b2_dataset_chunks.catalog import MANIFEST
    from b2_dataset_chunks.integrity import read_manifest
    from b2_dataset_chunks.storage import B2Storage, StorageError, load_config

    body = b'{"items":[{}],"fields":{"data":"text"}}'
    receipt = {"item_count": 1, "fields": {"data": "file"}, "manifest_sha256": hashlib.sha256(body).hexdigest()}
    if problem != "missing":
        seed(s3, {PACKED + MANIFEST: body if problem == "layout" else b"changed"})
    with pytest.raises(StorageError, match="Invalid packed manifest" if problem == "layout" else "wrong digest"):
        read_manifest(B2Storage(load_config()), PACKED, receipt)


@pytest.mark.parametrize("stage", ["factory", "consumer"])
def test_compare_sources_reports_safe_parent_callback_errors(s3, bundles, tmp_path, monkeypatch, stage):
    from b2_dataset_chunks import compare_sources
    from b2_dataset_chunks.storage import StorageError

    objects = bundles[True]
    seed(s3, objects)
    data = tmp_path / "store"
    store_objects(data, objects)
    install_transport(monkeypatch, data, tmp_path / "transport")

    def fail(*args):
        raise RuntimeError("fixture-bucket fixture-secret https://private.endpoint /private/path")

    with pytest.raises(StorageError, match="batch consumer") as error:
        compare_sources(
            "sample", packed_workers=0, raw_workers=0, repeats=1, cooldown=0,
            from_packed=dict, from_raw=dict, collate=list,
            make_consumer=fail if stage == "factory" else lambda: fail,
        )
    for detail in ("fixture-bucket", "fixture-secret", "private.endpoint", "/private/path"):
        assert detail not in str(error.value)


def test_benchmark_reads_versions_without_optional_size_totals(s3, bundles, tmp_path, monkeypatch, capsys):
    from b2_dataset_chunks.cli import main

    objects = dict(bundles[True])
    version_key = PACKED + "version.json"
    receipt = json.loads(objects[version_key])
    del receipt["packed_bytes"], receipt["chunk_count"]
    objects[version_key] = json.dumps(receipt).encode()
    seed(s3, objects)
    data = tmp_path / "store"
    store_objects(data, objects)
    install_transport(monkeypatch, data, tmp_path / "transport")
    assert main(["benchmark", "sample", *INLINE, "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["packed"]["bytes"] > 0 and result["packed"]["chunks"] == 2


@pytest.fixture(scope="module")
def many_chunks():
    from b2_dataset_chunks import packing, storage
    from b2_dataset_chunks.catalog import Catalog

    fake = FakeS3()
    for i in range(18):
        fake.put_object(Bucket="fixture-bucket", Key=SOURCE + f"{i:02d}", Body=bytes([i]) * 1_000_000)
    config = storage.B2Config(ROOT, "fixture-id", "fixture-key", "fixture-bucket", "fixture-region")
    with pytest.MonkeyPatch.context() as change:
        change.setattr(storage, "make_s3_client", lambda config: fake)
        packing.pack_dataset(
            Catalog(storage.B2Storage(config)), "sample", folder=None, from_prefix=SOURCE, workers=2,
            chunk_bytes=900_000, include_sensitive=False, item_fn=None,
            note=lambda message: None, report=lambda *args: None,
        )
    objects = {key: versions[0].body for key, versions in fake.objects.items()}
    assert sum(key.endswith(".bin") for key in objects) >= 12
    return objects


@pytest.mark.parametrize(("limit", "fit"), [("8MB", False), ("30MB", True)])
def test_spawned_packed_cache_limit_and_eviction(configured, many_chunks, tmp_path, limit, fit):
    run, log = run_spawn_reader(tmp_path, many_chunks, """
import json
import sys
from pathlib import Path
from time import sleep

from b2_dataset_chunks import compare_sources

def from_packed(item):
    return item["path"]

def from_raw(files):
    return next(iter(files))

if __name__ == '__main__':
    batches, observed = [], set()
    evicted = []
    def make_consumer():
        batch = []
        batches.append(batch)
        def consume(items):
            batch.extend(items)
            resident = set(Path(".").glob("b2-compare-*/packed-*/cache/**/*.bin"))
            if resident:
                evicted.extend(observed - resident)
                observed.update(resident)
                sleep(0.06)
        return consume
    result = compare_sources(
        'sample', batch_size=1, packed_workers=2, raw_workers=2, raw_threads=1, repeats=1,
        cooldown=0, cache_limit=sys.argv[1], shuffle=True, seed=17,
        from_packed=from_packed, from_raw=from_raw, collate=list, make_consumer=make_consumer,
    )
    for batch in batches:
        assert sorted(batch) == [f"{i:02d}" for i in range(18)]
    assert len(batches) == 2 and observed
    assert not list(Path(".").glob("b2-compare-*/packed-*/cache/**/*.bin"))
    print(json.dumps({
        "packed": result["packed"]["runs"][0], "raw": result["raw"]["runs"][0],
        "limit": result["configuration"]["cache_limit_bytes"], "evicted": bool(evicted),
    }))
""", limit)
    assert run.returncode == 0, run.stderr
    assert "less than 25GB" not in run.stderr
    result = json.loads(run.stdout)
    packed = result["packed"]
    assert (packed["bytes"] <= result["limit"]) is fit
    if fit:
        assert 0 < packed["peak_cache_bytes"] <= result["limit"]
    else:
        assert 0 < packed["peak_cache_bytes"] < packed["bytes"]
    assert result["raw"]["peak_cache_bytes"] == 0
    if not fit:
        assert result["evicted"]
    loads = [json.loads(line) for line in log.read_text().splitlines()]
    assert len({row["pid"] for row in loads if row["method"] == "GET" and row["key"].endswith(".bin")}) == 2


def test_benchmark_cache_limit_reports_minimum_and_disk_use(s3, bundles, tmp_path, monkeypatch, capsys):
    from b2_dataset_chunks.cli import main

    objects = bundles[False]
    seed(s3, objects)
    data = tmp_path / "store"
    store_objects(data, objects)
    install_transport(monkeypatch, data, tmp_path / "transport")
    largest = max(len(body) for key, body in objects.items() if key.endswith(".bin"))
    assert main(["benchmark", "sample", *INLINE, "--json", "--cache-limit", "1MB"]) == 2
    assert f"{3 * largest:,} bytes" in capsys.readouterr().err
    assert main(["benchmark", "sample", *INLINE, "--json", "--cache-limit", "40MB"]) == 0
    result = json.loads(capsys.readouterr().out)
    markdown = (Path(result["report_dir"]) / "benchmark.md").read_text()
    assert result["configuration"]["cache_limit_bytes"] == 40_000_000
    assert "40,000,000 bytes" in markdown and "fit within the limit" in markdown
    assert "Peak cache bytes" in markdown and "keeps no data on disk" in markdown


def test_default_cache_limit_grows_with_largest_chunk():
    from b2_dataset_chunks.comparison import _cache_limit

    assert _cache_limit(None, 8, 16_000_000) == 512_000_000
    assert _cache_limit(None, 8, 32_000_000) == 768_000_000
    assert _cache_limit(120_000_000, 0, 40_000_000) == 120_000_000


@pytest.mark.parametrize(("status", "cause"), [
    (404, "chunk is missing"), (403, "access denied"), (408, "packed read stalled"),
])
def test_spawned_comparison_preserves_safe_packed_read_cause(configured, bundles, tmp_path, status, cause):
    objects = bundles[True]
    key = next(key for key in objects if key.endswith(".bin"))
    run, _ = run_spawn_reader(tmp_path, objects, """
import sys
from b2_dataset_chunks import compare_sources, storage

# Spawned workers run this line too.
storage.READ_RETRY_SECONDS = 0

if __name__ == '__main__':
    try:
        compare_sources(
            'sample', batch_size=1, packed_workers=2, raw_workers=1, repeats=1, cooldown=0,
            from_packed=dict, from_raw=dict, collate=list, make_consumer=lambda: lambda batch: None,
        )
    except RuntimeError as error:
        print(str(error))
        sys.exit(2)
""", failures={key: status})
    assert run.returncode == 2
    assert cause in run.stdout and PACKED in run.stdout
    if status == 408:
        assert "cache" in run.stdout.lower() and "connection" in run.stdout.lower()
    for term in ("fixture-secret", "fixture-bucket", "private.endpoint", "/private/path", "Traceback", str(tmp_path)):
        assert term not in run.stdout + run.stderr
