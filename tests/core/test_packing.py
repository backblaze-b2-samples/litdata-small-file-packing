import errno
import hashlib
import io
import json
import subprocess
import sys
from threading import Barrier

import pytest
from botocore.exceptions import ReadTimeoutError

ROOT = "sample/fixture/"
BUCKET = "fixture-bucket"


def invoke(*args):
    from b2_dataset_chunks.cli import main

    return main(list(args))


def put(s3, key, body):
    s3.put_object(Bucket=BUCKET, Key=key, Body=body)


@pytest.fixture
def folder(tmp_path):
    directory = tmp_path / "input"
    directory.mkdir()
    (directory / "file").write_bytes(b"dataset input")
    return directory


@pytest.mark.parametrize("outcome", ["accepted", "missing", "interrupted"])
def test_publish_handles_an_unconfirmed_index_put(s3, tmp_path, monkeypatch, upload_backoff, outcome):
    from b2_dataset_chunks.catalog import Catalog
    from b2_dataset_chunks.packing import _publish
    from b2_dataset_chunks.storage import B2Storage, StorageError, load_config

    catalog = Catalog(B2Storage(load_config("sample/team qa/")))
    scope = catalog.version_scope("demo", "v1")
    key = scope.prefix + "index.json"
    chunk = {"filename": "chunk-0.bin", "chunk_bytes": 4}
    (tmp_path / chunk["filename"]).write_bytes(b"data")
    index = {"chunks": [chunk], "config": {"chunk_bytes": 4, "types": {}}}
    index_body = json.dumps(index).encode()
    manifest = {"items": [{}], "source": {"kind": "folder", "prefix": None}, "group_by": "file", "custom": False}
    put_object = s3.put_object

    def lose_response(**kwargs):
        if kwargs["Key"] != key:
            return put_object(**kwargs)
        if outcome != "missing":
            put_object(**kwargs)
        if outcome == "interrupted":
            raise KeyboardInterrupt
        raise ReadTimeoutError(endpoint_url="https://example.test")

    monkeypatch.setattr(s3, "put_object", lose_response)
    notes = []
    args = (catalog, scope, tmp_path, index_body, index, manifest, 4, lambda *args: None, notes.append)
    if outcome == "accepted":
        assert _publish(*args)["prefix"] == scope.prefix
        assert notes == []
    else:
        with pytest.raises(KeyboardInterrupt if outcome == "interrupted" else StorageError):
            _publish(*args)
        assert "Could not confirm whether version v1 is ready" in notes[0]
        assert "b2-dataset-chunks delete demo --version v1 --prefix 'sample/team qa/'" in notes[0]
    assert bool(catalog.list_completed()) is (outcome != "missing")


def assert_published_bytes(s3, prefix, expected, tmp_path):
    from litdata import StreamingDataset

    version_keys = [key for key in s3.objects if key.startswith(prefix)]
    assert version_keys[0] == prefix + "owner.json"
    assert version_keys[-3:] == [prefix + "manifest.json", prefix + "version.json", prefix + "index.json"]
    destination = tmp_path / "read"
    destination.mkdir()
    for key in version_keys:
        (destination / key.removeprefix(prefix)).write_bytes(s3.objects[key][0].body)
    manifest_body = (destination / "manifest.json").read_bytes()
    manifest = json.loads(manifest_body)
    receipt = json.loads((destination / "version.json").read_bytes())
    index_body = (destination / "index.json").read_bytes()
    assert receipt["manifest_sha256"] == hashlib.sha256(manifest_body).hexdigest()
    assert receipt["index_sha256"] == hashlib.sha256(index_body).hexdigest()
    assert receipt["fields"] == {"path": "text", "data": "file", "index": "int", "checksum": "text"}
    assert manifest["fields"] == receipt["fields"]
    dataset = StreamingDataset(str(destination), shuffle=False)
    assert len(dataset) == len(expected)
    assert len(manifest["items"]) == len(expected)
    for index, (path, body) in enumerate(sorted(expected.items())):
        record = manifest["items"][index]
        assert record["index"] == index
        assert record["files"] == [{"path": path, "size": len(body), "sha256": hashlib.sha256(body).hexdigest()}]
        checksum = hashlib.sha256(
            json.dumps(record["files"], sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        ).hexdigest()
        assert record["checksum"] == checksum
        assert dataset[index] == {"path": path, "data": body, "index": index, "checksum": checksum}
    return manifest, receipt


def test_mixed_folder_packs_without_writing_raw_objects(s3, folder, tmp_path, capfd):
    hidden = ".nested"
    (folder / hidden).mkdir()
    expected = {
        ".nested/a #25%\né.txt": b"%PDF-1.7\n",
        "empty": b"",
        "file": (folder / "file").read_bytes(),
        "image": b"\xff\xd8\xff\xe0",
        "sample": bytes(range(256)),
    }
    for path, body in expected.items():
        (folder / path).write_bytes(body)
    # Use the relative names as returned by the actual filesystem.
    expected = {path.relative_to(folder).as_posix(): path.read_bytes() for path in folder.rglob("*") if path.is_file()}
    assert invoke("pack", "demo", "--folder", str(folder), "--workers", "2", "--chunk-size", "1k", "--json") == 0
    result = capfd.readouterr()
    data = json.loads(result.out)
    assert data["version"] == "v1"
    assert data["prefix"] == ROOT + "demo/v1/"
    assert data["items"] == len(expected)
    assert data["raw_bytes"] == sum(map(len, expected.values()))
    assert data["chunks"] >= 1 and data["packed_bytes"] > data["raw_bytes"]
    assert "requests" not in data
    assert "1 hidden file" in result.err and "Verifying" in result.err
    assert all(key.startswith(data["prefix"]) for key in s3.objects)
    manifest, receipt = assert_published_bytes(s3, data["prefix"], expected, tmp_path)
    assert manifest["source"] == {"kind": "folder", "prefix": None}
    assert receipt["litdata_version"] == "0.2.78"


def test_one_oversized_item_with_four_workers(s3, folder, tmp_path, capfd):
    data = b"z" * 4000
    (folder / "file").write_bytes(data)
    assert invoke("pack", "demo", "--folder", str(folder), "--workers", "4", "--chunk-size", "20B", "--json") == 0
    result = json.loads(capfd.readouterr().out)
    assert result["items"] == result["chunks"] == 1
    assert result["packed_bytes"] > 4000
    assert_published_bytes(s3, result["prefix"], {"file": data}, tmp_path)


@pytest.mark.parametrize("managed_chunk_upload", [False, True])
def test_lost_put_responses_preserve_resume_pack_and_delete(
    s3, folder, tmp_path, monkeypatch, capfd, upload_backoff, managed_chunk_upload,
):
    from b2_dataset_chunks import packing

    if managed_chunk_upload:
        monkeypatch.setattr(packing, "SINGLE_PUT_LIMIT", 0)
    raw = ROOT + "demo/raw/"
    raw_key = raw + "file"
    put_object = s3.put_object
    lost = set()

    def lose_response(**kwargs):
        key = kwargs["Key"]
        if key == raw + "upload.json" and key not in lost:
            lost.add(key)
            raise KeyboardInterrupt
        result = put_object(**kwargs)
        if (key == raw_key or key.rsplit("/", 1)[-1].startswith("chunk-")) and key not in lost:
            lost.add(key)
            raise ReadTimeoutError(endpoint_url="https://example.test")
        return result

    monkeypatch.setattr(s3, "put_object", lose_response)
    assert invoke("upload", "demo", str(folder), "--json") == 130
    assert raw + "upload.json" not in s3.objects
    raw_versions = s3.objects[raw_key].copy()
    assert len(raw_versions) == 2 and raw_versions[0].body == raw_versions[1].body
    capfd.readouterr()
    assert invoke("upload", "demo", str(folder), "--json") == 0
    assert "Resuming" in capfd.readouterr().err
    assert s3.objects[raw_key] == raw_versions

    assert invoke("pack", "demo", "--workers", "1", "--json") == 0
    prefix = json.loads(capfd.readouterr().out)["prefix"]
    assert_published_bytes(s3, prefix, {"file": (folder / "file").read_bytes()}, tmp_path)
    chunk_key, = (key for key in lost if key.startswith(prefix))
    assert len(s3.objects[chunk_key]) == 2
    assert len(upload_backoff) == 2

    put(s3, ROOT + "demo/raw/unowned", b"keep")
    assert invoke("delete", "demo", "--yes", "--json") == 0
    assert set(s3.objects) == {ROOT + "demo/raw/unowned"}


def test_from_prefix_stages_in_parallel_and_preserves_protected_objects(s3, monkeypatch, tmp_path, capfd):
    source = "external/data/"
    expected = {"a": b"A", "a/b": b"B", "A": b"C", "larger/" + "x" * 280: b"D", "empty": b""}
    for path, data in expected.items():
        put(s3, source + path, data)
    put(s3, source + "placeholder/", b"")
    put(s3, "external/data-other/neighbor", b"neighbor")
    originals = {key: versions.copy() for key, versions in s3.objects.items()}
    both = Barrier(2, timeout=8)
    get = s3.get_object

    def synchronized_get(**kwargs):
        if kwargs["Key"] in {source + "a", source + "A"}:
            assert kwargs.get("IfMatch")
            both.wait()
        return get(**kwargs)

    monkeypatch.setattr(s3, "get_object", synchronized_get)
    assert invoke("pack", "demo", "--from-prefix", source.rstrip("/"), "--workers", "2", "--json") == 0
    result = capfd.readouterr()
    data = json.loads(result.out)
    assert "Skipped 1 folder placeholder" in result.err
    assert source in result.err and "Staging 5 of 5" in result.err
    manifest, _ = assert_published_bytes(s3, data["prefix"], expected, tmp_path)
    assert manifest["source"] == {"kind": "prefix", "prefix": source}
    capfd.readouterr()
    assert invoke("delete", "demo", "--yes", "--json") == 0
    assert s3.objects == originals


def test_pack_reads_completed_raw_receipt(s3, folder, tmp_path, capfd):
    expected = {"file": (folder / "file").read_bytes()}
    assert invoke("upload", "demo", str(folder)) == 0
    capfd.readouterr()
    assert invoke("pack", "demo", "--workers", "1", "--json") == 0
    data = json.loads(capfd.readouterr().out)
    manifest, _ = assert_published_bytes(s3, data["prefix"], expected, tmp_path)
    assert manifest["source"] == {"kind": "raw", "prefix": ROOT + "demo/raw/"}


class _InterruptedBody(io.BytesIO):
    """Deliver part of an object, then lose the connection."""

    def read(self, size=-1):
        if self.tell():
            raise ReadTimeoutError(endpoint_url="https://private-endpoint")
        return super().read(4)


def test_pack_retries_a_source_download_that_stalls_midway(s3, folder, tmp_path, monkeypatch, capfd, upload_backoff):
    expected = {"file": (folder / "file").read_bytes()}
    assert invoke("upload", "demo", str(folder)) == 0
    get, stalled = s3.get_object, []

    def stall_once(**kwargs):
        response = get(**kwargs)
        if kwargs["Key"] == ROOT + "demo/raw/file" and not stalled:
            stalled.append(kwargs["Key"])
            response["Body"] = _InterruptedBody(response["Body"].read())
        return response

    monkeypatch.setattr(s3, "get_object", stall_once)
    capfd.readouterr()
    assert invoke("pack", "demo", "--workers", "1", "--json") == 0
    assert len(stalled) == 1 and len(upload_backoff) == 1
    assert_published_bytes(s3, json.loads(capfd.readouterr().out)["prefix"], expected, tmp_path)


@pytest.mark.parametrize("record", ["raw/upload.json", "v1/owner.json", "v1/manifest.json", "v1/version.json", "v1/index.json"])
def test_record_write_retries_a_transient_error(s3, folder, tmp_path, monkeypatch, capfd, upload_backoff, record):
    put_object, failed = s3.put_object, []

    def fail_once(**kwargs):
        if kwargs["Key"] == ROOT + "demo/" + record and not failed:
            failed.append(record)
            raise ReadTimeoutError(endpoint_url="https://private-endpoint")
        return put_object(**kwargs)

    monkeypatch.setattr(s3, "put_object", fail_once)
    assert invoke("upload", "demo", str(folder)) == 0
    capfd.readouterr()
    assert invoke("pack", "demo", "--workers", "1", "--json") == 0
    assert failed == [record] and len(upload_backoff) == 1
    expected = {"file": (folder / "file").read_bytes()}
    assert_published_bytes(s3, json.loads(capfd.readouterr().out)["prefix"], expected, tmp_path)


@pytest.mark.parametrize("wrong", [b"short", b"dataset inpuX"])
def test_pack_refuses_raw_size_or_digest_changes(s3, folder, capfd, wrong):
    assert invoke("upload", "demo", str(folder)) == 0
    put(s3, ROOT + "demo/raw/file", wrong)
    capfd.readouterr()
    assert invoke("pack", "demo", "--json") == 1
    result = capfd.readouterr()
    assert "size or SHA-256" in result.err
    assert not result.out
    assert not any("/v1/" in key for key in s3.objects)


def test_pack_refuses_a_changed_external_object_before_staging(s3, monkeypatch, capfd):
    key = "external/data/file"
    put(s3, key, b"old")
    get = s3.get_object

    def update(**kwargs):
        assert kwargs["Key"] == key and kwargs.get("IfMatch")
        put(s3, key, b"new")
        return get(**kwargs)

    monkeypatch.setattr(s3, "get_object", update)
    assert invoke("pack", "demo", "--from-prefix", "external/data/", "--json") == 1
    result = capfd.readouterr()
    assert "Source changed under prefix 'external/data/'." in result.err and not result.out
    assert set(s3.objects) == {key}


def test_pack_detects_source_changes_during_optimization(s3, monkeypatch, capfd):
    from b2_dataset_chunks import packing

    source = "external/data/"
    put(s3, source + "file", b"old")
    optimize = packing.run_optimizer

    def change_source(*args, **kwargs):
        result = optimize(*args, **kwargs)
        put(s3, source + "file", b"new")
        return result

    monkeypatch.setattr(packing, "run_optimizer", change_source)
    assert invoke("pack", "demo", "--from-prefix", source, "--workers", "1", "--json") == 1
    result = capfd.readouterr()
    assert f"Source changed under prefix {source!r} during packing." in result.err and not result.out
    assert set(s3.objects) == {source + "file"}


@pytest.mark.parametrize(("case", "message"), [
    ("empty", "no files"), ("missing-raw", "completed raw upload"), ("collision", "Unicode"),
    ("overlap", "overlaps"), ("sensitive", "--include-sensitive-files"),
    ("chunk", "chunk size"), ("workers", "workers"),
])
def test_pack_rejects_invalid_input_before_publication(s3, folder, capfd, case, message):
    args = ["pack", "demo", "--json"]
    if case == "empty":
        (folder / "file").unlink()
        args += ["--folder", str(folder)]
    elif case == "collision":
        put(s3, "external/data/caf\u00e9", b"first")
        put(s3, "external/data/cafe\u0301", b"second")
        args += ["--from-prefix", "external/data/"]
    elif case == "overlap":
        put(s3, ROOT + "other/source", b"data")
        args += ["--from-prefix", ROOT]
    elif case == "sensitive":
        (folder / ".env.local").write_bytes(b"fixture")
        args += ["--folder", str(folder)]
    elif case == "chunk":
        args += ["--chunk-size", "0.1KBps"]
    elif case == "workers":
        args += ["--workers", "0"]
    originals = set(s3.objects)
    assert invoke(*args) == 2
    output = capfd.readouterr()
    assert message in output.err and not output.out
    assert set(s3.objects) == originals


@pytest.mark.parametrize("no_space", [True, False])
def test_staging_disk_error_has_an_actionable_message(s3, folder, capfd, monkeypatch, no_space):
    from b2_dataset_chunks import packing

    if no_space:
        monkeypatch.setattr(packing, "disk_usage", lambda path: type("Disk", (), {"free": 0})())
    else:
        digest = packing.hash_file

        def disk_fills(file, copy=None):
            if copy is not None:
                raise OSError(errno.ENOSPC, "No space left on device")
            return digest(file)

        monkeypatch.setattr(packing, "hash_file", disk_fills)
    assert invoke("pack", "demo", "--folder", str(folder), "--json") == 1
    result = capfd.readouterr()
    assert "disk space" in result.err.lower() and not result.out
    assert not s3.objects


def test_bad_chunk_size_stops_before_any_b2_calls(s3, capfd, monkeypatch):
    def must_not_list(*args, **kwargs):
        pytest.fail("The storage listing started before argument validation")

    monkeypatch.setattr(s3, "get_paginator", must_not_list)
    assert invoke("pack", "demo", "--chunk-size", "NaNMB", "--json") == 2
    assert "chunk size" in capfd.readouterr().err


def test_cli_help_and_other_commands_stay_lightweight(tmp_path):
    script = """
import sys
from b2_dataset_chunks.cli import main
assert main(['--help']) == 0
assert main(['upload', 'demo', '.']) == 2
assert main(['list']) == 2
assert all(name not in sys.modules for name in ('litdata', 'torch', 'b2_dataset_chunks.packing',
                                                  'b2_dataset_chunks.litdata_io'))
"""
    run = subprocess.run([sys.executable, "-c", script], cwd=tmp_path, capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    assert "pack" in run.stdout




def test_pack_refuses_an_explicit_source_inside_its_own_dataset(s3, folder, capfd):
    (folder / "nested").mkdir()
    (folder / "nested" / "data").write_bytes(b"data")
    assert invoke("upload", "demo", str(folder)) == 0
    capfd.readouterr()
    original = {key: versions.copy() for key, versions in s3.objects.items()}
    assert invoke("pack", "demo", "--from-prefix", ROOT + "demo/raw/nested/", "--json") == 2
    result = capfd.readouterr()
    assert not result.out and "pack demo" in result.err and "without --from-prefix" in result.err
    assert s3.objects == original


def test_ordinary_packed_chunks_are_uploaded_with_one_put(s3, folder, monkeypatch):
    (folder / "file").write_bytes(b"x" * (9 * 1024 * 1024))
    put_object = s3.put_object
    chunks = []

    def record(**kwargs):
        if kwargs["Key"].endswith(".bin"):
            chunks.append(kwargs["Key"])
        return put_object(**kwargs)

    def no_managed_upload(*args, **kwargs):
        pytest.fail("The chunk was sent through the multipart upload path")

    monkeypatch.setattr(s3, "put_object", record)
    monkeypatch.setattr(s3, "upload_fileobj", no_managed_upload)
    assert invoke("pack", "demo", "--folder", str(folder), "--workers", "1") == 0
    assert len(chunks) == len(set(chunks)) == 1


def test_four_real_workers_keep_manifest_order(s3, folder, tmp_path, capfd):
    (folder / "file").unlink()
    expected = {f"file-{i:02d}": bytes([i]) * 32 for i in reversed(range(16))}
    for name, data in expected.items():
        (folder / name).write_bytes(data)
    assert invoke("pack", "demo", "--folder", str(folder), "--workers", "4", "--chunk-size", "200", "--json") == 0
    result = json.loads(capfd.readouterr().out)
    index = json.loads(s3.objects[result["prefix"] + "index.json"][0].body)
    assert {chunk["filename"].split("-")[1] for chunk in index["chunks"]} == {"0", "1", "2", "3"}
    assert_published_bytes(s3, result["prefix"], expected, tmp_path)


@pytest.mark.parametrize("managed", [True, False])
def test_from_prefix_excludes_only_sample_upload_records(s3, folder, tmp_path, capfd, managed):
    for name in ("owner.json", "upload.json"):
        (folder / "nested").mkdir(exist_ok=True)
        (folder / "nested" / name).write_text(name)
    expected = {path.relative_to(folder).as_posix(): path.read_bytes() for path in folder.rglob("*") if path.is_file()}
    if managed:
        assert invoke("upload", "source", str(folder)) == 0
        source = ROOT + "source/raw/"
    else:
        source = "external/source/raw/"
        expected.update({"owner.json": b"user owner", "upload.json": b"user upload"})
        for name, data in expected.items():
            put(s3, source + name, data)
    capfd.readouterr()
    original = {key: history.copy() for key, history in s3.objects.items()}
    assert invoke("pack", "demo", "--from-prefix", source, "--workers", "1", "--json") == 0
    result = capfd.readouterr()
    assert ("Skipped sample raw upload records" in result.err) is managed
    assert "folder placeholder" not in result.err
    assert_published_bytes(s3, json.loads(result.out)["prefix"], expected, tmp_path)
    assert {key: s3.objects[key] for key in original} == original


@pytest.mark.parametrize(("phase", "code"), [("owner.json", 1), ("index.json", 1), ("chunk-", 130)])
def test_failed_pack_reports_cleanup_only_after_upload_starts(s3, folder, monkeypatch, capfd, phase, code):
    from b2_dataset_chunks.storage import StorageError

    original = s3.put_object

    def fail(**kwargs):
        if kwargs["Key"].rsplit("/", 1)[-1].startswith(phase):
            if code == 130:
                raise KeyboardInterrupt
            raise StorageError("Fixture upload failed.")
        return original(**kwargs)

    monkeypatch.setattr(s3, "put_object", fail)
    assert invoke("pack", "demo", "--folder", str(folder), "--workers", "1", "--json") == code
    result = capfd.readouterr()
    assert not result.out
    if phase == "owner.json":
        assert "unfinished" not in result.err.lower() and not s3.objects
    else:
        status = (
            "Could not confirm whether version v1 is ready"
            if phase == "index.json" else "Unfinished version v1 is hidden"
        )
        assert status in result.err
        assert "The next pack uses a new version" in result.err
        assert "b2-dataset-chunks delete demo --version v1 --prefix " + ROOT in result.err
        assert ROOT + "demo/v1/owner.json" in s3.objects
        assert ROOT + "demo/v1/index.json" not in s3.objects


def test_pack_omits_zero_hidden_file_line(s3, folder, capfd):
    assert invoke("pack", "demo", "--folder", str(folder), "--workers", "1") == 0
    assert "hidden file" not in capfd.readouterr().err


def test_list_shows_partial_pack_but_inspect_refuses_it(s3, folder, monkeypatch, capfd):
    original = s3.put_object

    def interrupt(**kwargs):
        if kwargs["Key"].endswith("/v1/index.json"):
            raise KeyboardInterrupt
        return original(**kwargs)

    monkeypatch.setattr(s3, "put_object", interrupt)
    assert invoke("pack", "demo", "--folder", str(folder), "--workers", "1") == 130
    interrupted = capfd.readouterr().err
    prefix = ROOT + "demo/v1/"
    stored = [versions[0].body for key, versions in s3.objects.items() if key.startswith(prefix)]
    command = f"b2-dataset-chunks delete demo --version v1 --prefix {ROOT}"
    assert command in interrupted and len(stored) >= 4
    total = sum(map(len, stored))
    assert invoke("list", "--json") == 0
    listing = json.loads(capfd.readouterr().out)
    assert listing["items"] == []
    assert listing["unfinished"] == [{
        "dataset": "demo", "kind": "version", "name": "v1", "prefix": prefix,
        "status": "unfinished", "count": len(stored), "bytes": total, "delete_command": command,
    }]
    assert listing["unfinished_totals"] == {"count": 1, "objects": len(stored), "bytes": total}
    assert invoke("list", "demo") == 0
    output = capfd.readouterr().out
    assert "0 ready records" in output and "1 unfinished record" in output
    assert "demo" in output and "v1" in output and "unfinished" in output
    assert f"{len(stored):,} objects" in output and f"{total:,} bytes" in output and command in output
    for version in ((), ("v1",)):
        assert invoke("inspect", "demo", *version) == 2
        assert "No ready version" in capfd.readouterr().err
