import hashlib
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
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
    if custom:
        parent = tmp_path / "physical"
        parent.mkdir()
        alias = tmp_path / "alias"
        alias.symlink_to(parent, target_is_directory=True)
        report_dir = alias / "reports"
    else:
        report_dir = tmp_path / "reports"
    assert main(["benchmark", "sample", "--workers", "1", "--report-dir", str(report_dir), "--json"]) == 0
    capture = capsys.readouterr()
    result = json.loads(capture.out)
    assert result["version"] == "v1" and result["read_order"] == ["packed", "raw"]
    assert "packed" in capture.err.lower() and SOURCE in capture.err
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
    json_report = (report / "benchmark.json").read_text()
    record = json.loads(json_report)
    assert record == json.loads(s3.objects[result["prefix"] + "run.json"][0].body)
    markdown = (report / "benchmark.md").read_text()
    assert "estimated" in markdown and "Packed first" in markdown
    assert ("packed_checksum" if custom else "matching raw-file digests") in markdown
    if custom:
        assert "item function changed or left out original bytes" in markdown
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
        return {"items": 2, "bytes": 500, "seconds": seconds, "sha256": "hash",
                "requests": {"count": requests, "label": "measured", "method": "Counted attempts."}}

    chunks = 21 if packed_requests == 62 else 2
    report = _markdown({
        "parallelism": "Fixture.", "packed_prefix": "sample/packed/", "raw_prefix": "sample/raw/",
        "packed": {**read(packed_requests, packed_seconds), "chunks": chunks},
        "raw": read(raw_requests, raw_seconds),
        "verification": {"summary": "Verified all items."},
    }).decode()
    assert comparison in report
    assert f"{packed_requests - chunks:,} more requests than its {chunks:,} chunks" in report
    assert all(term in report for term in ("index GET", "one HEAD per chunk", "range GETs"))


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
    assert main(["benchmark", "sample", "--workers", "1", "--json"]) == 1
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
    from b2_dataset_chunks import benchmark
    from b2_dataset_chunks.cli import main

    objects = bundles[True]
    seed(s3, objects)
    data = tmp_path / "bucket"
    store_objects(data, objects)
    install_transport(monkeypatch, data, tmp_path / "requests")
    open_version = benchmark.open_verified_version

    def alter_second(item):
        return {**item, field: value} if item["index"] == 1 else item

    def open_with_transform(*args, **kwargs):
        return open_version(*args, transform=alter_second, **kwargs)

    monkeypatch.setattr(benchmark, "open_verified_version", open_with_transform)
    assert main(["benchmark", "sample", "--workers", "1", "--json"]) == 1
    result = capsys.readouterr()
    assert not result.out and message in result.err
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
from dataclasses import replace
from pathlib import Path
from b2_dataset_chunks.benchmark import _inventory, _packed_read, _raw_read
from b2_dataset_chunks.catalog import Catalog
from b2_dataset_chunks.integrity import read_manifest
from b2_dataset_chunks.storage import B2Storage, load_config

if __name__ == '__main__':
    config = load_config()
    metadata = B2Storage(config)
    scope, receipt = Catalog(metadata).resolve_version_record('sample')
    manifest = read_manifest(metadata, scope.prefix, receipt)
    packed, same = _packed_read(B2Storage(replace(config, request_log=Path('packed.log').absolute())),
                                scope, receipt, manifest, 2, lambda *args: None)
    raw = _raw_read(B2Storage(replace(config, request_log=Path('raw.log').absolute())),
                    receipt['source']['prefix'], manifest, _inventory(manifest), lambda *args: None)
    assert same and raw['sha256'] == packed['sha256']
    print(json.dumps({'packed': packed['requests'], 'raw': raw['requests']}))
""")
    assert run.returncode == 0, run.stderr
    counts = json.loads(run.stdout)
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    index_reads = [row for row in rows if row["key"].endswith("/index.json")]
    chunks = [row for row in rows if row["key"].endswith(".bin")]
    assert len(index_reads) == 1
    assert len({row["pid"] for row in chunks}) == 2
    assert counts["packed"]["count"] == len(chunks) + len(index_reads)
    assert counts["raw"]["count"] == sum(row["key"].startswith(SOURCE) for row in rows) == 2
    assert counts["packed"]["label"] == counts["raw"]["label"] == "measured"


def test_independent_http_counts_match_benchmark_with_503_retry(s3, bundles, tmp_path, monkeypatch, capsys):
    from b2_dataset_chunks import storage
    from b2_dataset_chunks.cli import main

    objects = bundles[False]
    seed(s3, objects)
    requests = []
    failed = False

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
            assert main(["benchmark", "sample", "--workers", "2", "--report-dir", str(tmp_path / "reports"), "--json"]) == 0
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
    assert data["raw"]["requests"]["count"] == len(raw) == 2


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
    assert main(["benchmark", "sample", "--workers", "1", "--report-dir", str(reports), "--json"]) == 2
    capture = capsys.readouterr()
    assert "overwrite" in capture.err and not capture.out
    assert (directory / "benchmark.json").is_file() and markdown.read_bytes() == b"existing"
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
