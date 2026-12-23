import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from base64 import b64decode
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from live_b2_probe import RequestRecorder

from b2_dataset_chunks.storage import B2Storage, load_config

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.getenv("RUN_LIVE_B2_TESTS") != "1", reason="Set RUN_LIVE_B2_TESTS=1 to use B2."),
]

DATASETS = ("external", "interrupted", "custom", "mixed", "folder-only")
CONSOLE = Path(sys.executable).parent / "b2-dataset-chunks"
PROBE = Path(__file__).resolve().parents[1] / "live_b2_probe.py"
USER_AGENT = "b2ai-litdata-small-file-packing"
JPEG = b64decode(
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIs"
    "IxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMj"
    "IyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAARCAABAAEDASIAAhEBAxEB/8QAFQABAQAAAAAAAAAAAAAAAAAAAA"
    "j/xAAUEAEAAAAAAAAAAAAAAAAAAAAA/8QAFAEBAAAAAAAAAAAAAAAAAAAAAP/EABQRAQAAAAAAAAAAAAAAAAAAAAD/"
    "2gAMAwEAAhEDEQA/AJ/AB//Z"
)


def _hash(body):
    return {"size": len(body), "sha256": hashlib.sha256(body).hexdigest()}


class LiveB2:
    def __init__(self, storage, work, evidence):
        self.storage, self.work, self.evidence = storage, work, evidence
        self.root = storage.config.root
        self.recorder = RequestRecorder(work)

    def command(self, *args, log=None):
        name = log or "other-requests"
        result = subprocess.run(
            [CONSOLE, *args, "--json"], **self.recorder.options(name), capture_output=True, text=True, timeout=180,
        )
        assert result.returncode == 0, f"{args[0]} failed with exit code {result.returncode}: {result.stderr}"
        return json.loads(result.stdout)

    def read(self, dataset, source=""):
        output = self.work / f"{dataset}-read.json"
        result = subprocess.run(
            [sys.executable, PROBE, dataset, str(source), output], **self.recorder.options(f"{dataset}-read"),
            capture_output=True, text=True, timeout=180,
        )
        assert result.returncode == 0, f"{dataset} reader failed with exit code {result.returncode}"
        return json.loads(output.read_text(encoding="utf-8"))

    def save(self, name, data):
        if self.evidence is not None:
            self.evidence.mkdir(parents=True, exist_ok=True)
            (self.evidence / f"{name}.json").write_text(
                json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
            )

    def inventory(self, prefix):
        rows = {}
        for obj in self.storage.list_objects(prefix):
            key = obj["Key"]
            assert key.startswith(prefix)
            body = self.storage.read_bytes(key, scope=prefix)
            assert body is not None and len(body) == obj["Size"]
            rows[key.removeprefix(self.root)] = _hash(body)
        return rows

    def versions(self, prefix=None):
        return [
            {"key": entry.key.removeprefix(self.root), "size": entry.size,
             "latest": entry.latest, "delete_marker": entry.delete_marker}
            for entry in self.storage.list_versions(prefix or self.root)
        ]

    def empty(self):
        return not self.versions() and not any(self.storage.list_objects(self.root))

    def cleanup(self):
        remaining = {row["key"].partition("/")[0] for row in self.versions()}
        for dataset in DATASETS:
            if dataset in remaining:
                self.command("delete", dataset, "--yes")


@pytest.fixture(scope="module")
def live():
    if os.getenv("PYTEST_XDIST_WORKER"):
        pytest.fail("Run the live tests serially with one dedicated B2_SAMPLE_ROOT.")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("PYTHON_DOTENV_DISABLED", "1")
        config = load_config()
        if config.root != os.getenv("B2_SAMPLE_ROOT"):
            pytest.fail("Set B2_SAMPLE_ROOT to an explicit, slash-terminated prefix.")
        storage = B2Storage(config)
        if any(storage.list_versions(config.root)) or any(storage.list_objects(config.root)):
            pytest.fail("B2_SAMPLE_ROOT already contains objects or delete markers. Use an empty root.")
        evidence = os.getenv("LIVE_EVIDENCE_DIR")
        # Keep the user function outside the checkout and PyTorch's Unix socket path short.
        with TemporaryDirectory(prefix="b2-core-", dir="/tmp") as directory:
            suite = LiveB2(storage, Path(directory).resolve(), Path(evidence).resolve() if evidence else None)
            try:
                yield suite
            finally:
                suite.cleanup()
                assert suite.empty(), "Live cleanup left objects or delete markers under B2_SAMPLE_ROOT."


@pytest.fixture(scope="module")
def mixed_folder(live):
    files = {
        "00-first.pdf": b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF\n",
        "notes.txt": b"plain text\n",
        "image.jpg": JPEG,
        "binary.bin": bytes(range(256)) * (9 * 1024 * 4),
        "empty": b"",
        "nested/a b # %.txt": b"literal punctuation",
        "nested/café ☕.txt": b"non-ASCII",
        "nested/back\\slash.dat": b"backslash",
    }
    source = live.work / "mixed-input"
    for name, body in files.items():
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
    files = {path.relative_to(source).as_posix(): path.read_bytes() for path in source.rglob("*") if path.is_file()}
    return source, files


@pytest.fixture(scope="module")
def mixed(live, mixed_folder):
    source, files = mixed_folder
    uploaded = live.command("upload", "mixed", str(source), log="mixed-upload")
    assert uploaded["count"] == len(files)
    packed = live.command("pack", "mixed", "--workers", "2", log="mixed-pack")
    assert packed["items"] == len(files)
    return files, packed, live.read("mixed", source)


@pytest.fixture(scope="module")
def custom(live):
    folder = live.work / "grouped-input"
    fn = live.work / "user-item.py"
    fn.write_text(
        "def build_item(files):\n"
        "    payload, label = files\n"
        "    assert payload.name == 'a.bin' and label.name == 'z.txt'\n"
        "    text = label.read_text()\n"
        "    return {'payload': payload.read_bytes(), 'label': text, 'score': int(text) + 10}\n",
        encoding="utf-8",
    )
    expected = []
    for index in range(12):
        group = folder / f"{index:02d}"
        group.mkdir(parents=True)
        data, label = bytes([index]) * 300, str(index)
        (group / "a.bin").write_bytes(data)
        (group / "z.txt").write_text(label, encoding="utf-8")
        expected.append({"index": index, "label": label, "score": index + 10, **_hash(data)})
    packed = live.command(
        "pack", "custom", "--folder", str(folder), "--group-by", "folder", "--workers", "2",
        "--chunk-size", "800", "--item-fn", f"{fn}:build_item", log="custom-pack",
    )
    assert packed["items"] == len(expected)
    return expected, live.read("custom")


def test_mixed_folder_upload_pack_and_read_back_every_original_byte(live, mixed, mixed_folder):
    files, _, observed = mixed
    raw = live.inventory(live.root + "mixed/raw/")
    raw = {key: value for key, value in raw.items() if key not in {"mixed/raw/owner.json", "mixed/raw/upload.json"}}
    expected = [{"index": i, "path": name, **_hash(body)} for i, (name, body) in enumerate(sorted(files.items()))]
    live.save("mixed-inventory", raw)
    live.save("mixed-items", observed["items"])
    assert raw == {"mixed/raw/" + name: _hash(body) for name, body in files.items()}
    assert [{k: v for k, v in item.items() if k != "checksum"} for item in observed["items"]] == expected

    source, _ = mixed_folder
    packed = live.command("pack", "folder-only", "--folder", str(source), log="folder-only-pack")
    directly_packed = live.read("folder-only", source)
    assert packed["items"] == len(expected)
    assert directly_packed["items"] == observed["items"]
    assert live.versions(live.root + "folder-only/v1/")
    assert all(row["key"].startswith("folder-only/v1/") for row in live.versions(live.root + "folder-only/"))
    live.save("folder-only-items", directly_packed["items"])


def test_external_item_function_batches_grouped_fields_with_two_workers(live, custom):
    expected, observed = custom
    live.save("custom-items", observed["items"])
    rows = [{k: v for k, v in item.items() if k not in {"checksum", "packed_checksum"}} for item in observed["items"]]
    assert sorted(rows, key=lambda item: item["index"]) == expected


def test_from_prefix_preserves_source_objects_through_pack_and_delete(live, mixed):
    files, _, _ = mixed
    source = live.root + "mixed/raw/nested/"
    before = live.inventory(source)
    assert before == {"mixed/raw/" + name: _hash(body) for name, body in files.items() if name.startswith("nested/")}
    versions_before = live.versions(source)
    packed = live.command("pack", "external", "--from-prefix", source, "--workers", "2", log="external-pack")
    assert packed["items"] == len(before)
    after_pack, versions_after_pack = live.inventory(source), live.versions(source)
    assert live.command("delete", "external", "--yes")["count"] > 0
    after_delete, versions_after_delete = live.inventory(source), live.versions(source)
    live.save("source-inventories", {"before": before, "after_pack": after_pack, "after_delete": after_delete})
    live.save("requests-external-pack", live.recorder.requests("external-pack"))
    assert before == after_pack == after_delete
    assert versions_before == versions_after_pack == versions_after_delete


def test_all_uploads_and_reads_carry_the_user_agent_including_spawned_workers(live, mixed, custom):
    files, packed, _ = mixed
    _, custom_read = custom
    phases = ("mixed-upload", "mixed-pack", "mixed-read", "custom-pack", "custom-read")
    logs = {phase: live.recorder.requests(phase) for phase in phases}
    for phase, rows in logs.items():
        live.save(f"requests-{phase}", rows)
        assert rows and all(USER_AGENT in row["user_agent"].split() for row in rows)
    writes = {row["key"] for row in logs["mixed-upload"] if row["method"] in {"PUT", "POST"}}
    assert {"mixed/raw/" + name for name in files} <= writes
    for phase, dataset in (("mixed-pack", "mixed"), ("custom-pack", "custom")):
        assert any(row["method"] == "PUT" and (row["key"] or "").startswith(f"{dataset}/v1/chunk-") for row in logs[phase])
    mixed_chunks = {row["key"] for row in logs["mixed-read"] if (row["key"] or "").startswith("mixed/v1/chunk-")}
    assert len(mixed_chunks) == packed["chunks"]
    chunk_readers = {
        row["pid"] for row in logs["custom-read"]
        if row["method"] == "GET" and (row["key"] or "").startswith("custom/v1/chunk-")
    }
    assert len(chunk_readers) == 2 and custom_read["pid"] not in chunk_readers


def test_benchmark_measures_the_independently_recorded_attempts(live, mixed):
    files, _, _ = mixed
    record = live.command(
        "benchmark", "mixed", "--packed-workers", "2", "--raw-workers", "2", "--repeats", "1", "--cooldown", "0",
        "--report-dir", str(live.work), log="benchmark",
    )
    rows = live.recorder.requests("benchmark")
    live.save("requests-benchmark", rows)
    record.pop("report_dir")
    for field in ("prefix", "packed_prefix", "raw_prefix"):
        record[field] = record[field].removeprefix(live.root)
    live.save("benchmark", record)
    packed, raw = record["packed_prefix"], record["raw_prefix"]
    measured_packed = [
        row for row in rows if row["method"] in {"GET", "HEAD"} and
        (row["key"] == packed + "index.json" or (row["key"] or "").startswith(packed + "chunk-"))
    ]
    raw_keys = {raw + name for name in files}
    measured_raw = [row for row in rows if row["method"] == "GET" and row["key"] in raw_keys]
    assert any(row["method"] == "HEAD" for row in measured_packed)
    for side, observed in (("packed", measured_packed), ("raw", measured_raw)):
        assert observed and all(USER_AGENT in row["user_agent"].split() for row in observed)
        assert record[side]["requests"]["label"] == "measured"
        assert record[side]["requests"]["count"] == len(observed)
    assert record["raw"]["sha256"] == record["packed"]["sha256"]


def test_sigkill_during_chunk_upload_leaves_no_ready_version_and_retry_uses_new_version(live):
    folder = live.work / "interrupt-input"
    folder.mkdir()
    (folder / "data.bin").write_bytes(b"interrupt after the first confirmed PUT")
    args = ("pack", "interrupted", "--folder", str(folder), "--workers", "1")
    pause = live.work / "chunk-accepted"
    with subprocess.Popen(
        [CONSOLE, *args, "--json"], **live.recorder.options("interrupted-pack", LIVE_B2_PAUSE_AFTER_CHUNK=str(pause)),
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    ) as process:
        try:
            deadline = time.monotonic() + 120
            while not pause.exists() and process.poll() is None and time.monotonic() < deadline:
                time.sleep(0.05)
            assert pause.exists() and process.poll() is None, "The chunk PUT never reached B2."
            process.kill()
            assert process.wait(timeout=10) == -signal.SIGKILL
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=10)
    versions = live.versions(live.root + "interrupted/")
    keys = {entry["key"] for entry in versions}
    before = live.command("list", "interrupted")["items"]
    live.save("requests-interrupted-pack", live.recorder.requests("interrupted-pack"))
    live.save("interrupted-objects", versions)
    assert before == [] and "interrupted/v1/owner.json" in keys
    assert any(key.startswith("interrupted/v1/chunk-") for key in keys) and "interrupted/v1/index.json" not in keys
    assert live.command(*args)["version"] == "v2"
    after = live.command("list", "interrupted")["items"]
    assert [row["name"] for row in after] == ["v2"]
    for row in after:
        row["prefix"] = row["prefix"].removeprefix(live.root)
    live.save("version-listings", {"after_kill": before, "after_retry": after})


def test_delete_everything_leaves_no_object_versions(live, mixed):
    before = live.versions()
    assert before
    live.cleanup()
    after = live.versions()
    live.save("cleanup-versions", {"before": before, "after": after})
    assert after == [] and not any(live.storage.list_objects(live.root))
