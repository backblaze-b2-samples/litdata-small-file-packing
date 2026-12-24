import hashlib
import io
import json
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from threading import Event

import pytest
from botocore.exceptions import ClientError

ROOT = "sample/fixture/"
BUCKET = "fixture-bucket"
ENTRY_POINT = Path(sys.executable).with_name("b2-dataset-chunks")


def invoke(*args):
    from b2_dataset_chunks.cli import main

    return main(list(args))


def put(s3, key, body=b"foreign"):
    return s3.put_object(Bucket=BUCKET, Key=key, Body=body)


@pytest.fixture
def folder(tmp_path):
    path = tmp_path / "input"
    path.mkdir()
    (path / "data.txt").write_bytes(b"content")
    return path


@pytest.mark.parametrize("command", ["pack", "inspect", "benchmark"])
def test_commands_announce_the_object_check_before_any_request(s3, monkeypatch, capsys, tmp_path, command):
    from b2_dataset_chunks.storage import StorageError

    def stop(*args, **kwargs):
        raise StorageError("Fixture stop.")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(s3, "get_paginator", stop)
    monkeypatch.setattr(s3, "get_object", stop)
    assert invoke(command, "demo", "--json") == 1
    result = capsys.readouterr()
    assert not result.out
    assert result.err.splitlines() == ["Checking stored objects for dataset 'demo'.", "Error: Fixture stop."]


def test_installed_command_help_and_version_work_from_another_directory(tmp_path):
    for flag, expected in [
        ("--help", ("usage:", "upload", "list", "delete")),
        ("--version", (version("b2-dataset-chunks"),)),
    ]:
        result = subprocess.run([ENTRY_POINT, flag], cwd=tmp_path, capture_output=True, text=True, check=False)
        assert result.returncode == 0, result.stderr
        assert not result.stderr
        assert all(text in result.stdout for text in expected)


def test_one_root_flow_json_and_preserved_relative_paths(s3, folder, capsys):
    prefix = "custom/path/"
    raw = prefix + "demo/raw/"
    nested = folder / ".hidden"
    nested.mkdir()
    filename = "a #25%\\音😀.bin"
    payload = bytes(range(256)) * 4097
    (nested / filename).write_bytes(payload)
    (folder / "empty").touch()
    assert invoke("upload", "demo", str(folder), "--prefix", "custom/path", "--json") == 0
    uploaded = capsys.readouterr()
    result = json.loads(uploaded.out)
    assert result["prefix"] == raw
    assert result["count"] == 3
    assert result["bytes"] == len(payload) + len(b"content")
    assert "1 hidden file" in uploaded.err
    assert f"Hashing 3 of 3, {len(payload) + 7:,} bytes" in uploaded.err
    assert "3 of 3" in uploaded.err and "bytes" in uploaded.err
    assert "\r" not in uploaded.err
    keys = list(s3.objects)
    assert keys[0] == raw + "owner.json"
    assert keys[-1] == raw + "upload.json"
    assert s3.objects[raw + f".hidden/{filename}"][0].body == payload
    assert s3.objects[raw + "empty"][0].body == b""
    record = json.loads(s3.objects[keys[-1]][0].body)
    assert record["files"] == [
        {"path": f".hidden/{filename}", "size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()},
        {"path": "data.txt", "size": 7, "sha256": hashlib.sha256(b"content").hexdigest()},
        {"path": "empty", "size": 0, "sha256": hashlib.sha256(b"").hexdigest()},
    ]

    assert invoke("list", "demo", "--prefix", prefix, "--json") == 0
    listed = capsys.readouterr()
    assert json.loads(listed.out)["items"][0]["prefix"] == raw
    assert prefix + "demo/" in listed.err

    assert invoke("delete", "demo", "--yes", "--prefix", prefix, "--json") == 0
    deleted = capsys.readouterr()
    assert json.loads(deleted.out)["count"] == 5
    assert "Permanently delete" in deleted.err
    assert "5 of 5" in deleted.err
    assert all(BUCKET not in stream for stream in (*uploaded, *listed, *deleted))
    assert s3.objects == {}


def test_human_output_reports_scope_counts_and_bytes(s3, folder, capsys):
    (folder / "data.txt").write_bytes(b"x" * 1234)
    assert invoke("upload", "demo", str(folder)) == 0
    result = capsys.readouterr()
    assert f"{ROOT}demo/raw/" in result.out
    assert "1 file" in result.out and "1,234 bytes" in result.out
    assert "Uploading" in result.err
    stored = sum(len(versions[0].body) for versions in s3.objects.values())
    assert invoke("list") == 0
    result = capsys.readouterr()
    assert f"{ROOT}demo/raw/" in result.out and f"{stored:,} bytes" in result.out
    assert ROOT in result.err
    assert BUCKET not in result.out + result.err
    assert invoke("delete", "demo", "--yes") == 0
    result = capsys.readouterr()
    assert f"{stored:,} bytes" in result.out
    assert f"{stored:,} bytes" in result.err


@pytest.mark.parametrize(("args", "match"), [
    (["list", "--json"], "B2_SAMPLE_ROOT"),
    (["list", "--json", "--prefix", "roots//bad"], "prefix"),
    (["list", "--json", "--prefix", "root"], "B2_APPLICATION_KEY_ID"),
    (["delete", "demo", "--version", "v1", "--run", "test-20261221T010101Z", "--json"], "not allowed"),
    (["--json", "list"], "unrecognized arguments"),
])
def test_input_errors_return_two_without_stdout(capsys, args, match):
    assert invoke(*args) == 2
    output = capsys.readouterr()
    assert output.out == ""
    assert match in output.err


def test_access_denied_names_refused_scope_and_omits_sdk_details(s3, folder, monkeypatch, capsys):
    def denied(operation):
        raise ClientError({
            "Error": {"Code": "AccessDenied", "Message": "fixture-secret fixture-bucket"},
        }, "ListObjectVersions")

    monkeypatch.setattr(s3, "get_paginator", denied)
    assert invoke("upload", "demo", str(folder), "--json") == 1
    result = capsys.readouterr()
    assert result.out == ""
    assert ROOT + "demo/raw/" in result.err
    assert "docs/setup-b2.md#if-it-does-not-work" in result.err
    assert "fixture-secret" not in result.err and BUCKET not in result.err


@pytest.mark.parametrize("name", [".git", ".env", ".env.production", ".envrc", "production.env"])
def test_sensitive_inputs_require_explicit_opt_in(s3, folder, capsys, name):
    file = folder / name
    if name == ".git":
        file.mkdir()
        file /= "config"
    file.write_bytes(b"dummy")
    assert invoke("upload", "demo", str(folder), "--json") == 2
    stopped = capsys.readouterr()
    assert stopped.out == "" and "--include-sensitive-files" in stopped.err
    assert s3.objects == {}
    assert invoke("upload", "demo", str(folder), "--include-sensitive-files", "--json") == 0
    assert json.loads(capsys.readouterr().out)["count"] == 2
    assert ROOT + "demo/raw/" + file.relative_to(folder).as_posix() in s3.objects


def test_example_and_template_env_files_are_allowed(s3, folder, capsys):
    for name in (".env.example", ".env.local.template", "example.env", "template.env"):
        (folder / name).write_bytes(b"placeholder")
    assert invoke("upload", "demo", str(folder), "--json") == 0
    result = capsys.readouterr()
    assert json.loads(result.out)["count"] == 5
    assert "2 hidden files" in result.err


@pytest.mark.parametrize("kind", ["file link", "directory link", "folder link", "fifo", "empty", "reserved"])
def test_refuses_unsafe_or_empty_input_without_b2_mutation(s3, folder, capsys, kind):
    match = "symlink"
    if kind == "file link":
        (folder / "link").symlink_to(folder / "data.txt")
    elif kind == "directory link":
        (folder / "link").symlink_to(folder.parent, target_is_directory=True)
    elif kind == "folder link":
        link = folder.parent / "link"
        link.symlink_to(folder, target_is_directory=True)
        folder = link
    elif kind == "fifo":
        os.mkfifo(folder / "pipe")
        match = "special file"
    elif kind == "empty":
        (folder / "data.txt").unlink()
        match = "no files"
    else:
        (folder / "owner.json").touch()
        match = "reserved"
    assert invoke("upload", "demo", str(folder), "--json") == 2
    result = capsys.readouterr()
    assert not result.out and match in result.err.lower()
    assert not s3.objects


def test_unicode_collision_refused_before_storage(s3, folder, monkeypatch, capsys):
    first, second = "caf\u00e9.txt", "cafe\u0301.txt"
    (folder / first).touch()
    (folder / second).touch()
    if len(list(folder.iterdir())) == 2:
        # Some filesystems fold equivalent names before a directory can report both.
        walk = os.walk

        def with_equivalent_name(*args, **kwargs):
            for directory, subdirs, _names in walk(*args, **kwargs):
                yield directory, subdirs, ["data.txt", first, second]

        monkeypatch.setattr(os, "walk", with_equivalent_name)
    assert invoke("upload", "demo", str(folder), "--json") == 2
    result = capsys.readouterr()
    assert "Unicode" in result.err and not result.out
    assert not s3.objects


@pytest.mark.parametrize("change_input", [False, True])
def test_list_shows_interrupted_upload_until_matching_inventory_resumes(s3, folder, monkeypatch, capsys, change_input):
    (folder / "z.txt").write_bytes(b"second")
    upload = s3.upload_fileobj
    first_uploaded = Event()

    def interrupt(file, bucket, key, **kwargs):
        if key.endswith("/z.txt"):
            assert first_uploaded.wait(2)
            raise KeyboardInterrupt
        upload(file, bucket, key, **kwargs)
        first_uploaded.set()

    monkeypatch.setattr(s3, "upload_fileobj", interrupt)
    assert invoke("upload", "demo", str(folder), "--json") == 130
    interrupted = capsys.readouterr()
    assert "Interrupted" in interrupted.err and not interrupted.out
    raw = ROOT + "demo/raw/"
    assert raw + "upload.json" not in s3.objects
    uploaded_version = s3.objects[raw + "data.txt"][0].version_id
    assert invoke("list", "--json") == 0
    listing = json.loads(capsys.readouterr().out)
    raw_bytes = sum(len(versions[0].body) for key, versions in s3.objects.items() if key.startswith(raw))
    assert listing["items"] == []
    assert listing["ready"] == {"count": 0, "objects": 0, "bytes": 0}
    assert listing["unfinished"] == [{
        "dataset": "demo", "kind": "raw", "name": "raw", "prefix": raw,
        "status": "unfinished", "count": 2, "bytes": raw_bytes,
        "delete_command": f"b2-dataset-chunks delete demo --prefix {ROOT}",
    }]
    assert listing["unfinished_totals"] == {"count": 1, "objects": 2, "bytes": raw_bytes}

    monkeypatch.setattr(s3, "upload_fileobj", upload)
    if change_input:
        alternate = folder.parent / "alternate"
        alternate.mkdir()
        (alternate / "data.txt").write_bytes(b"content")
        (alternate / "z.txt").write_bytes(b"differ")
        assert invoke("upload", "demo", str(alternate), "--json") == 2
        result = capsys.readouterr()
        assert "inventory" in result.err and not result.out
        assert raw + "upload.json" not in s3.objects

    assert invoke("upload", "demo", str(folder), "--json") == 0
    resumed = capsys.readouterr()
    assert "Resuming" in resumed.err
    assert json.loads(resumed.out)["count"] == 2
    assert invoke("list", "--json") == 0
    listing = json.loads(capsys.readouterr().out)
    assert listing["items"][0]["status"] == "ready"
    assert listing["unfinished"] == []
    assert listing["ready"]["count"] == 1
    assert [item.version_id for item in s3.objects[raw + "data.txt"]] == [uploaded_version]
    assert invoke("upload", "demo", str(folder), "--json") == 2
    completed = capsys.readouterr()
    assert "complete" in completed.err and not completed.out
    assert "pack demo" in completed.err and "another dataset name" in completed.err


def test_file_changed_after_inventory_is_refused_before_upload(s3, folder, monkeypatch, capsys):
    put_object = s3.put_object

    def change_input(**kwargs):
        stored = put_object(**kwargs)
        if kwargs["Key"].endswith("/owner.json"):
            (folder / "data.txt").write_bytes(b"changed")
        return stored

    monkeypatch.setattr(s3, "put_object", change_input)
    assert invoke("upload", "demo", str(folder), "--json") == 1
    result = capsys.readouterr()
    assert "changed" in result.err and not result.out
    assert set(s3.objects) == {ROOT + "demo/raw/owner.json"}


def test_delete_refuses_non_terminal_without_yes(s3, folder, capsys):
    assert invoke("upload", "demo", str(folder)) == 0
    capsys.readouterr()
    assert invoke("delete", "demo", "--json") == 1
    result = capsys.readouterr()
    assert "Permanently delete" in result.err
    assert "terminal" in result.err and "--yes" in result.err
    assert not result.out and not s3.delete_calls


@pytest.mark.parametrize(("answer", "status"), [("no\n", 1), ("yes\n", 0), ("", 1)])
def test_delete_terminal_confirmation(s3, folder, monkeypatch, capsys, answer, status):
    assert invoke("upload", "demo", str(folder)) == 0
    capsys.readouterr()

    class Terminal(io.StringIO):
        def isatty(self):
            return True

    monkeypatch.setattr(sys, "stdin", Terminal(answer))
    assert invoke("delete", "demo", "--json") == status
    result = capsys.readouterr()
    assert "Permanently delete" in result.err and "[y/N]" in result.err
    assert bool(s3.delete_calls) is (status == 0)
    if status:
        assert result.out == "" and "Deletion cancelled. Nothing was deleted." in result.err
        assert "Error" not in result.err
    else:
        assert json.loads(result.out)["count"] == 3


def test_delete_preview_mentions_kept_objects_and_other_datasets(s3, folder, capsys):
    from b2_dataset_chunks.catalog import Catalog
    from b2_dataset_chunks.storage import B2Storage, load_config

    assert invoke("upload", "demo", str(folder)) == 0
    catalog = Catalog(B2Storage(load_config()))
    foreign = ROOT + "demo/raw/foreign"
    put(s3, foreign)
    raw = ROOT + "demo/raw/"
    dependent = catalog.version_scope("demo-2", "v1")
    catalog.write_owner(dependent, ["index.json", "version.json", "manifest.json"])
    catalog.storage.put_json(dependent.prefix + "manifest.json", {"source": {"kind": "raw", "prefix": raw}})
    catalog.storage.put_json(dependent.prefix + "version.json", {})
    catalog.storage.put_json(dependent.prefix + "index.json", {})
    capsys.readouterr()

    assert invoke("delete", "demo", "--yes", "--json") == 0
    result = capsys.readouterr()
    assert "Keep" in result.err and foreign in result.err
    assert "depend" in result.err.lower() and dependent.prefix in result.err
    assert json.loads(result.out)["count"] == 3
    assert foreign in s3.objects and dependent.prefix + "index.json" in s3.objects


def test_run_and_version_flags_select_exact_prefix(s3, capsys):
    from b2_dataset_chunks.catalog import Catalog
    from b2_dataset_chunks.storage import B2Storage, load_config

    catalog = Catalog(B2Storage(load_config()))
    version_scope = catalog.version_scope("demo", "v1")
    run = catalog.run_scope("demo", "benchmark-20261221T123456Z")
    catalog.write_owner(version_scope, ["manifest.json", "version.json", "index.json"])
    catalog.write_owner(run, ["run.json"])
    assert invoke("delete", "demo", "--run", run.name, "--yes", "--json") == 0
    assert json.loads(capsys.readouterr().out)["prefix"] == run.prefix
    assert version_scope.owner_key in s3.objects
    assert invoke("delete", "demo", "--version", "v1", "--yes", "--json") == 0
    assert json.loads(capsys.readouterr().out)["prefix"] == version_scope.prefix
    assert not s3.objects


def test_delete_failure_keeps_stdout_empty(s3, folder, monkeypatch, capsys):
    assert invoke("upload", "demo", str(folder)) == 0
    capsys.readouterr()
    monkeypatch.setattr(s3, "delete_objects", lambda **kwargs: {"Errors": [
        {"Key": ROOT + "demo/raw/data.txt", "Code": "AccessDenied", "Message": BUCKET},
    ]})
    assert invoke("delete", "demo", "--yes", "--json") == 1
    result = capsys.readouterr()
    assert result.out == ""
    assert "docs/setup-b2.md#if-it-does-not-work" in result.err
    assert BUCKET not in result.err
    assert ROOT + "demo/raw/owner.json" in s3.objects


@pytest.mark.parametrize("args", [("inspect", "unknown"), ("benchmark", "unknown"), ("inspect", "demo", "v9")])
def test_unknown_packed_version_suggests_listing(s3, capsys, args):
    assert invoke(*args, "--json") == 2
    result = capsys.readouterr()
    assert not result.out and f"b2-dataset-chunks list --prefix {ROOT}" in result.err


def test_delete_with_no_matches_reports_it(s3, capsys):
    assert invoke("delete", "missing", "--json") == 0
    result = capsys.readouterr()
    assert json.loads(result.out)["count"] == 0
    assert f"No such dataset was found under prefix {ROOT + 'missing/'!r}" in result.err
    assert f"b2-dataset-chunks list --prefix {ROOT}" in result.err


def test_list_clean_root_reports_separate_zero_totals(s3, capsys):
    assert invoke("list", "--json") == 0
    listing = json.loads(capsys.readouterr().out)
    assert listing["count"] == listing["bytes"] == 0
    assert listing["items"] == listing["unfinished"] == []
    assert listing["ready"] == listing["unfinished_totals"] == {"count": 0, "objects": 0, "bytes": 0}


def test_list_damaged_records_explains_cleanup_scope(s3, capsys):
    from b2_dataset_chunks.catalog import Catalog
    from b2_dataset_chunks.storage import B2Storage, load_config

    catalog = Catalog(B2Storage(load_config()))
    raw = catalog.raw_scope("demo")
    ready = catalog.version_scope("demo", "v1")
    damaged = catalog.version_scope("demo", "v2")
    run = catalog.run_scope("demo", "benchmark-20261221T123456Z")
    for scope, records in (
        (raw, {"upload.json": b"{"}),
        (ready, {"index.json": b"{}", "manifest.json": b"{}", "version.json": b"{}"}),
        (damaged, {"index.json": b"{}", "manifest.json": b"{}", "version.json": b"{"}),
        (run, {"run.json": b"{"}),
    ):
        catalog.write_owner(scope, list(records))
        for name, body in records.items():
            put(s3, scope.prefix + name, body)

    assert invoke("list", "demo") == 0
    output = capsys.readouterr().out
    assert f"version {ready.prefix!r} (ready," in output
    assert "If no command is still writing it" not in output
    for scope, target in ((raw, "the dataset and its packed versions"), (damaged, "this damaged version"),
                          (run, "this damaged run")):
        assert f"  Remove {target} with {catalog.delete_command(scope)}" in output.splitlines()


def test_upload_omits_zero_hidden_file_line(s3, folder, capsys):
    assert invoke("upload", "demo", str(folder)) == 0
    assert "hidden file" not in capsys.readouterr().err


def test_pack_missing_raw_upload_suggests_both_source_flags(s3, capsys):
    assert invoke("pack", "unknown") == 2
    error = capsys.readouterr().err
    assert all(option in error for option in ("upload", "--folder", "--from-prefix"))


@pytest.mark.parametrize(("command", "expected"), [
    ("pack", ("Without a source flag", "dataset's completed raw upload")),
    ("benchmark", ("requires a raw source in B2", "upload then pack", "pack --from-prefix",
                   "Versions packed with --folder are unsupported")),
])
def test_packing_and_benchmark_help_explain_raw_sources(command, expected, capsys):
    assert invoke(command, "--help") == 0
    # argparse can wrap inside a hyphenated flag, so compare without whitespace.
    help_text = "".join(capsys.readouterr().out.split())
    assert all("".join(phrase.split()) in help_text for phrase in expected)


def test_all_cli_arguments_have_help(capsys):
    from b2_dataset_chunks.cli import build_parser

    parser = build_parser()
    commands = next(action.choices for action in parser._actions if isinstance(action.choices, dict))
    missing = [(name, action.dest) for name, command in {"root": parser, **commands}.items()
               for action in command._actions if action.dest != "command" and not action.help]
    assert missing == []
    assert invoke("pack", "--help") == 0
    assert "Each worker writes its own chunks" in " ".join(capsys.readouterr().out.split())
