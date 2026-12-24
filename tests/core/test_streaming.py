import errno
import gc
import hashlib
import json
import os
import subprocess
import sys
from functools import partial
from pathlib import Path
from threading import Lock
from time import sleep

import pytest
from fake_s3 import FakeS3
from streaming_transport import (
    install_spawn_transport,
    install_transport,
    run_spawn_reader,
    store_objects,
)

ROOT = "sample/fixture/"
V1 = ROOT + "demo/v1/"
DISK_FULL = "The disk is full while caching packed chunks. Free up disk space or use a smaller cache limit if configurable."


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    from b2_dataset_chunks import packing, storage
    from b2_dataset_chunks.catalog import Catalog

    folder = tmp_path_factory.mktemp("stream-input")
    for i in range(12):
        path = folder / "nested"
        path.mkdir(exist_ok=True)
        (path / f"{i:02d}.txt").write_bytes(f"private-payload-{i:02d}".encode())
    fake = FakeS3()
    config = storage.B2Config(ROOT, "fixture-id", "fixture-key", "fixture-bucket", "fixture-region")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(storage, "make_s3_client", lambda config: fake)
        packing.pack_dataset(
            Catalog(storage.B2Storage(config)), "demo", folder=folder, from_prefix=None,
            chunk_bytes=225, workers=2, include_sensitive=False,
            note=lambda message: None, report=lambda *args: None,
        )
    return {key: versions[0].body for key, versions in fake.objects.items()}


@pytest.fixture
def published(s3, bundle, tmp_path, monkeypatch):
    def load(objects, *, old=V1, target=V1):
        for key, body in objects.items():
            relative = key.removeprefix(old)
            if old != target and relative in {"owner.json", "version.json"}:
                record = json.loads(body)
                record["prefix"] = target
                field = "name" if relative == "owner.json" else "version"
                record[field] = target.rstrip("/").rsplit("/", 1)[-1]
                body = json.dumps(record).encode()
            s3.put_object(Bucket="fixture-bucket", Key=target + relative, Body=body)

    load(bundle)
    data = tmp_path / "objects"
    requests = tmp_path / "requests.log"
    store_objects(data, bundle)
    install_transport(monkeypatch, data, requests)
    return load, data, requests


def test_package_import_is_lazy(tmp_path):
    script = """
import sys
from b2_dataset_chunks import open_dataset
assert callable(open_dataset)
assert 'torch' not in sys.modules and 'litdata' not in sys.modules
"""
    result = subprocess.run([sys.executable, "-c", script], cwd=tmp_path, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_production_streaming_timeouts_and_retry_budget(published):
    from b2_dataset_chunks import open_dataset

    config = open_dataset("demo").storage_options["config"]
    assert (config.connect_timeout, config.read_timeout, config.retries) == (
        5, 10, {"mode": "standard", "total_max_attempts": 4}
    )


@pytest.fixture
def cache_write_reader(s3, tmp_path, monkeypatch):
    from litdata.streaming.writer import BinaryWriter

    from b2_dataset_chunks.catalog import Catalog
    from b2_dataset_chunks.litdata_io import open_verified_version, wrap_item
    from b2_dataset_chunks.storage import B2Storage, load_config

    objects = tmp_path / "objects"
    source = objects / V1
    writer = BinaryWriter(str(source), chunk_bytes=225)
    writer[0] = wrap_item({"index": 0, "data": b"sample"})
    writer.done()
    writer.merge()
    body = (source / "index.json").read_bytes()
    s3.put_object(Bucket="fixture-bucket", Key=V1 + "index.json", Body=body)
    requests = tmp_path / "requests.log"
    install_transport(monkeypatch, objects, requests)
    catalog = Catalog(B2Storage(load_config()))
    receipt = {
        "item_count": 1,
        "index_sha256": hashlib.sha256(body).hexdigest(),
        "fields": json.loads(body)["config"]["types"],
    }
    reader = open_verified_version(
        catalog.storage, catalog.version_scope("demo", "v1"), receipt, cache_dir=tmp_path / "cache",
    )
    return reader, objects, requests


def _fail_cache_write(self, filename, mode):
    raise OSError(errno.ENOSPC, "Injected cache write failure", filename)


def _fail_worker_cache_writes(worker_id, *, objects, requests):
    from s3transfer.utils import OSUtils

    install_spawn_transport(objects, requests)
    OSUtils.open = _fail_cache_write


def test_streaming_cache_disk_full(cache_write_reader, monkeypatch):
    from s3transfer.utils import OSUtils
    from torch._utils import ExceptionWrapper

    from b2_dataset_chunks.comparison import _loader_error
    from b2_dataset_chunks.storage import StorageError

    reader, _, _ = cache_write_reader
    monkeypatch.setattr(OSUtils, "open", _fail_cache_write)
    iter(reader)
    with pytest.raises(StorageError) as failure:
        _ = reader[0]
    assert str(failure.value) == DISK_FULL

    wrapped = ExceptionWrapper(
        (type(failure.value), failure.value, failure.value.__traceback__), where="in DataLoader worker process 0",
    )
    with pytest.raises(StorageError) as reconstructed:
        wrapped.reraise()
    assert str(_loader_error(reconstructed.value, "packed", V1)) == DISK_FULL


def test_spawned_streaming_cache_disk_full(cache_write_reader):
    from litdata import StreamingDataLoader

    from b2_dataset_chunks.comparison import _loader_error
    from b2_dataset_chunks.storage import StorageError

    reader, objects, requests = cache_write_reader
    loader = StreamingDataLoader(
        reader, batch_size=1, num_workers=1, multiprocessing_context="spawn", timeout=30,
        worker_init_fn=partial(_fail_worker_cache_writes, objects=objects, requests=requests),
    )
    with pytest.raises(StorageError, match="in DataLoader worker process 0") as failure:
        next(iter(loader))
    assert str(_loader_error(failure.value, "packed", V1)) == DISK_FULL


def test_spawned_prefetch_keeps_slots_for_demand_reads(configured, tmp_path, monkeypatch):
    from litdata.streaming.writer import BinaryWriter

    from b2_dataset_chunks.litdata_io import validate_index, wrap_item

    source = tmp_path / "chunks"
    writer = BinaryWriter(str(source), chunk_bytes=1_000_000)
    payload = b"x" * 3_400
    count = 23_718
    for i in range(count):
        writer[i] = wrap_item({"index": i, "data": payload})
    writer.done()
    writer.merge()
    body = (source / "index.json").read_bytes()
    index = validate_index(body, items=count)
    chunks = index["chunks"]
    assert 75 <= len(chunks) <= 85
    mean_chunk = sum(chunk["chunk_bytes"] for chunk in chunks) // len(chunks)
    limit = 34 * mean_chunk * 100 // 105 + mean_chunk // 20
    objects = {V1 + path.name: path.read_bytes() for path in source.glob("chunk-*.bin")}
    objects[V1 + "index.json"] = body
    monkeypatch.setenv("MAX_WAIT_TIME", "3")
    monkeypatch.setenv("LITDATA_ASYNC_CHUNK_PREFETCH", "1")
    monkeypatch.delenv("MAX_CACHE_SIZE", raising=False)
    run, _ = run_spawn_reader(tmp_path, objects, """
import json
import os
import shutil
import sys
from pathlib import Path
from time import sleep

from litdata import StreamingDataLoader

from b2_dataset_chunks.catalog import Catalog
from b2_dataset_chunks.litdata_io import _B2Downloader, open_verified_version
from b2_dataset_chunks.storage import B2Storage, load_config

download_index = _B2Downloader.download_file

def slow_download(self, remote, local):
    name = Path(remote).name
    if name == "index.json":
        return download_index(self, remote, local)
    sleep(0.15)
    temporary = f"{local}.{os.getpid()}.part"
    shutil.copyfile(Path("store") / sys.argv[1] / name, temporary)
    os.replace(temporary, local)

def indices(items):
    return tuple(item["index"] for item in items)

_B2Downloader.download_file = slow_download

if __name__ == "__main__":
    storage = B2Storage(load_config())
    dataset = open_verified_version(
        storage, Catalog(storage).version_scope("demo", "v1"), json.loads(sys.argv[2]),
        max_cache_size=int(sys.argv[3]), shuffle=True, seed=17, drop_last=False,
    )
    loader = StreamingDataLoader(dataset, batch_size=64, num_workers=8, multiprocessing_context="spawn",
                                 collate_fn=indices, drop_last=False)
    observed = [index for batch in loader for index in batch]
    assert sorted(observed) == list(range(len(dataset)))
""", V1, json.dumps({
        "item_count": count, "fields": index["config"]["types"], "index_sha256": hashlib.sha256(body).hexdigest(),
    }), str(limit))
    assert run.returncode == 0, run.stderr


def test_open_snapshot_verifies_once_resolves_newest_and_cleans_up(s3, published, bundle, tmp_path, monkeypatch):
    from litdata import StreamingDataset

    from b2_dataset_chunks import open_dataset

    load, data, requests = published
    second = ROOT + "demo/v2/"
    load(bundle, target=second)
    store_objects(data, {second + key.removeprefix(V1): body for key, body in bundle.items()})
    third = ROOT + "demo/v3/"
    partial = {key: body for key, body in bundle.items() if not key.endswith("/index.json")}
    load(partial, target=third)
    original_get = s3.get_object
    index_reads = []

    def track_index(**kwargs):
        if kwargs["Key"].endswith("/index.json"):
            index_reads.append(kwargs["Key"])
        return original_get(**kwargs)

    monkeypatch.setattr(s3, "get_object", track_index)
    cache = tmp_path / "cache"
    cache.mkdir()
    caller_file = cache / "preserve.txt"
    caller_file.touch()
    ds = open_dataset(
        "demo", shuffle=True, seed=17, drop_last=False, transform=lambda row: row["data"],
        max_cache_size="100MB", cache_dir=cache,
    )
    assert isinstance(ds, StreamingDataset)
    assert ds.packed_version == "v2" and ds.packed_prefix == second
    assert ds.shuffle and ds.seed == 17 and ds.drop_last is False
    snapshot = Path(ds.input_dir.path)
    assert snapshot.is_relative_to(cache)
    assert (snapshot / "index.json").stat().st_mode & 0o777 == 0o400
    assert index_reads == [second + "index.json"]
    s3.put_object(Bucket="fixture-bucket", Key=second + "index.json", Body=b'{"unsafe": true}')
    (data / second / "index.json").write_bytes(b'{"unsafe": true}')
    assert ds[0] == b"private-payload-00"
    assert index_reads == [second + "index.json"]
    assert "index.json" not in requests.read_text()
    (snapshot / "index.json").unlink()
    with pytest.raises(RuntimeError, match=r"snapshot.*missing"):
        _ = ds[0]
    del ds
    gc.collect()
    assert not snapshot.exists() and caller_file.exists()


def test_explicit_prefetch_limit_bounds_concurrent_downloads(published, monkeypatch):
    from b2_dataset_chunks import litdata_io, open_dataset

    lock = Lock()
    active = peak = 0
    download = litdata_io._B2Downloader.download_file

    def slow_download(self, remote, local):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            sleep(0.05)
            download(self, remote, local)
        finally:
            with lock:
                active -= 1

    monkeypatch.setenv("LITDATA_ASYNC_CHUNK_PREFETCH", "1")
    monkeypatch.setattr(litdata_io._B2Downloader, "download_file", slow_download)
    dataset = open_dataset("demo", max_pre_download=2)
    assert len(dataset.packed_chunks) >= 4
    assert sorted(item["index"] for item in dataset) == list(range(12))
    assert peak == 2


def test_small_cache_opens_without_the_library_size_warning(published, caplog):
    from b2_dataset_chunks import open_dataset

    dataset = open_dataset("demo", max_cache_size="100MB")
    assert len(dataset) and "max_cache_size" not in caplog.text


@pytest.mark.parametrize(("field", "invalid", "error"), [
    ("index_sha256", "0" * 64, "digest"),
    ("item_count", 11, "item count"),
    ("fields", {"data": "pickle"}, "field layout"),
])
def test_open_rejects_invalid_index_receipt_before_reading_chunks(s3, published, bundle, field, invalid, error):
    from b2_dataset_chunks import open_dataset

    receipt = json.loads(bundle[V1 + "version.json"])
    receipt[field] = invalid
    s3.put_object(Bucket="fixture-bucket", Key=V1 + "version.json", Body=json.dumps(receipt).encode())
    with pytest.raises(RuntimeError, match=error):
        open_dataset("demo", "v1")
    assert not published[2].exists()


@pytest.mark.parametrize("option", ["index_path", "storage_options", "item_loader", "serializers", "session_options"])
def test_open_refuses_overrides_of_verified_reader_options(published, option):
    from b2_dataset_chunks import open_dataset

    with pytest.raises(ValueError, match=option):
        open_dataset("demo", **{option: None})


def test_inspect_only_reads_target_chunk_and_exports_original_bytes(published, bundle, tmp_path, capsys):
    from b2_dataset_chunks.cli import main

    output = tmp_path / "export"
    index = json.loads(bundle[V1 + "index.json"])
    count = index["chunks"][0]["chunk_size"]
    assert main(["inspect", "demo", "--index", str(count), "--export-dir", str(output), "--json"]) == 0
    capture = capsys.readouterr()
    result = json.loads(capture.out)
    assert result["version"] == "v1" and result["items"] == 12
    assert result["fields"]["data"] == {"type": "bytes", "size": 18}
    assert "source file paths, byte sizes, and SHA-256 hashes" in result["fields"]["checksum"]["description"]
    assert result["fields"]["path"]["preview"] == f"nested/{count:02d}.txt"
    assert (output / "nested" / f"{count:02d}.txt").read_bytes() == f"private-payload-{count:02d}".encode()
    assert "private-payload" not in capture.out + capture.err
    log = [json.loads(line) for line in published[2].read_text().splitlines()]
    assert {row["key"] for row in log} == {V1 + index["chunks"][1]["filename"]}
    assert {row["method"] for row in log} == {"HEAD", "GET"}
    assert any("b2ai-litdata-small-file-packing" in row["agent"] for row in log)


@pytest.mark.parametrize("export", [False, True])
def test_inspect_rejects_corrupt_item_before_display_or_export(published, bundle, tmp_path, capsys, export):
    from b2_dataset_chunks.cli import main

    chunk = json.loads(bundle[V1 + "index.json"])["chunks"][0]["filename"]
    path = published[1] / V1 / chunk
    body = path.read_bytes()
    assert b"private-payload-00" in body
    path.write_bytes(body.replace(b"private-payload-00", b"private-payload-xx"))
    out = tmp_path / "export"
    args = ["--export-dir", str(out)] if export else []
    assert main(["inspect", "demo", "--json", *args]) == 1
    result = capsys.readouterr()
    assert not result.out and "manifest" in result.err
    assert not out.exists()


@pytest.mark.parametrize("position", ["-1", "12"])
def test_inspect_rejects_out_of_range_positions(published, capsys, position):
    from b2_dataset_chunks.cli import main

    assert main(["inspect", "demo", "--index", position, "--json"]) == 2
    result = capsys.readouterr()
    assert not result.out and "index" in result.err
    assert not published[2].exists()


@pytest.mark.parametrize("name", ["../outside", "/absolute", "nested/../../outside", "nested//file"])
def test_export_rejects_unsafe_item_paths(tmp_path, name):
    from b2_dataset_chunks.local_files import export_files
    from b2_dataset_chunks.storage import InputError

    with pytest.raises(InputError, match=r"export.*path"):
        export_files(tmp_path / "export", {name: b"data"})
    assert not list(tmp_path.iterdir())


def test_export_resolves_the_selected_root_through_a_symlinked_parent(tmp_path):
    from b2_dataset_chunks.local_files import export_files

    parent = tmp_path / "physical"
    parent.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(parent, target_is_directory=True)
    export_files(alias / "new-root", {"nested/file": b"payload"})
    assert (parent / "new-root" / "nested" / "file").read_bytes() == b"payload"


@pytest.mark.parametrize("target", ["directory", "file", "existing"])
def test_export_follows_no_links_and_overwrites_nothing(tmp_path, target):
    from b2_dataset_chunks.local_files import export_files
    from b2_dataset_chunks.storage import InputError

    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "file").write_bytes(b"outside")
    path = root / "nested"
    if target == "directory":
        path.symlink_to(outside, target_is_directory=True)
    else:
        path.mkdir()
        if target == "file":
            (path / "file").symlink_to(outside / "file")
        else:
            (path / "file").write_bytes(b"existing")
    with pytest.raises(InputError, match=r"symlink|overwrite"):
        export_files(root, {"nested/file": b"replacement"})
    assert (outside / "file").read_bytes() == b"outside"
    if target == "existing":
        assert (path / "file").read_bytes() == b"existing"


def test_inspect_recommends_new_directory_for_existing_export(published, tmp_path, capsys):
    from b2_dataset_chunks.cli import main

    output = tmp_path / "export"
    args = ["inspect", "demo", "--export-dir", str(output)]
    assert main(args) == 0
    capsys.readouterr()
    assert main(args) == 2
    failure = capsys.readouterr()
    assert "Refusing to overwrite export path" in failure.err and "new --export-dir" in failure.err
    assert not failure.out


def test_spawned_default_streaming_batches_use_the_attributed_transport(configured, bundle, tmp_path):
    data = tmp_path / "store"
    log = tmp_path / "requests.log"
    store_objects(data, bundle)
    startup = tmp_path / "startup"
    startup.mkdir()
    helper = Path(__file__).resolve().parents[1]
    (startup / "sitecustomize.py").write_text(
        f"import sys\nfrom pathlib import Path\nsys.path.insert(0, {str(helper)!r})\n"
        "from streaming_transport import install_spawn_transport\n"
        f"install_spawn_transport(Path({str(data)!r}), Path({str(log)!r}))\n"
    )
    script = tmp_path / "batch.py"
    script.write_text("""
from torch import nn
from litdata import StreamingDataLoader
from b2_dataset_chunks import open_dataset

if __name__ == '__main__':
    reader = open_dataset('demo')
    loader = StreamingDataLoader(reader, batch_size=4, num_workers=2, multiprocessing_context='spawn')
    model = nn.Linear(1, 1)
    observed = {}
    for batch in loader:
        assert model(batch['index'].float().reshape(-1, 1)).shape[0] == len(batch['data'])
        observed.update(zip(batch['index'].tolist(), batch['data'], strict=True))
    assert observed == {i: f'private-payload-{i:02d}'.encode() for i in range(12)}
""")
    run = subprocess.run(
        # A relative scratch path keeps PyTorch's Unix socket under the platform path limit.
        [sys.executable, str(script)], env={**os.environ, "PYTHONPATH": str(startup), "TMPDIR": "."},
        cwd=tmp_path, capture_output=True, text=True, check=False, timeout=60,
    )
    assert run.returncode == 0, run.stderr
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert sum(row["key"].endswith("/index.json") for row in rows) == 1
    chunks = [row for row in rows if row["key"].endswith(".bin")]
    assert len({row["pid"] for row in chunks}) == 2
    assert all("b2ai-litdata-small-file-packing" in row["agent"] for row in chunks)
    assert {row["method"] for row in chunks} == {"HEAD", "GET"}


def test_check_item_reads_the_manifest_only_on_demand(s3, published, monkeypatch):
    from b2_dataset_chunks import check_item, open_dataset
    from b2_dataset_chunks.storage import StorageError

    reads = []
    get_object = s3.get_object

    def record(**kwargs):
        if kwargs["Key"].endswith("/manifest.json"):
            reads.append(kwargs["Key"])
        return get_object(**kwargs)

    monkeypatch.setattr(s3, "get_object", record)
    reader = open_dataset("demo")
    first, second = reader[0], reader[1]
    assert reads == []
    check_item(reader, first)
    check_item(reader, second)
    for changed in (
        {**first, "index": -1}, {**first, "index": 1}, {**first, "data": b"private-payload-xx"},
        {**first, "checksum": "0" * 64},
    ):
        with pytest.raises(StorageError):
            check_item(reader, changed)
    assert reads == [V1 + "manifest.json"]
