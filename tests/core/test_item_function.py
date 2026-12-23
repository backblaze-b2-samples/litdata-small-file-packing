import json

import pytest
from fake_s3 import FakeS3
from streaming_transport import install_transport, run_spawn_reader, store_objects

ROOT = "sample/fixture/"
PACKED = ROOT + "custom/v1/"


@pytest.mark.parametrize(("mode", "expected"), [
    ("file", [[".config"], [".config.json"], ["a/.hidden.txt"], ["a/log.part.html"], ["a/log.part.json"], ["b/log.part.json"], ["root.txt"]]),
    ("folder", [[".config", ".config.json", "root.txt"], ["a/.hidden.txt", "a/log.part.html", "a/log.part.json"], ["b/log.part.json"]]),
    ("stem", [[".config", ".config.json"], ["root.txt"], ["a/.hidden.txt"], ["a/log.part.html", "a/log.part.json"], ["b/log.part.json"]]),
])
def test_group_order_and_stems(mode, expected):
    from b2_dataset_chunks.items import group_paths

    assert group_paths(list(reversed([path for group in expected for path in group])), mode) == expected


def test_group_without_function_fails_before_staging(s3, tmp_path, monkeypatch, capsys):
    from b2_dataset_chunks import packing
    from b2_dataset_chunks.cli import main

    folder = tmp_path / "source"
    folder.mkdir()
    for name in ("x.txt", "x.json"):
        (folder / name).touch()
    monkeypatch.setattr(packing, "_stage", lambda *args: pytest.fail("Files were staged"))
    assert main(["pack", "sample", "--folder", str(folder), "--group-by", "stem", "--json"]) == 2
    result = capsys.readouterr()
    assert not result.out and "--item-fn" in result.err and ":build_item" in result.err


@pytest.mark.parametrize("script", ["def outside():\n    def build_item(files): pass\n", "from pathlib import Path as build_item\n"])
def test_only_a_local_top_level_definition_is_eligible(s3, tmp_path, capsys, script):
    from b2_dataset_chunks.cli import main

    path = tmp_path / "item.py"
    path.write_text(script)
    assert main(["pack", "sample", "--folder", str(tmp_path), "--item-fn", f"{path}:build_item"]) == 2
    assert "top-level" in capsys.readouterr().err
    assert not s3.objects


@pytest.mark.parametrize(("item", "field", "message"), [
    ([], "<result>", "dictionary"), ({}, "<result>", "empty"),
    ({"bad": True}, "bad", "bool"), ({"bad": None}, "bad", "NoneType"),
    ({"bad": [1, 2]}, "bad", "list"), ({"bad": {}}, "bad", "dict"),
    ({"bad": float("inf")}, "bad", "finite"), ({"bad": 2**63}, "bad", "64-bit"),
    ({"index": 1}, "index", "reserved"), ({"checksum": 1}, "checksum", "reserved"),
    ({"packed_checksum": 1}, "packed_checksum", "reserved"),
    ({"type": "text"}, "type", "reserved"), ({"kind": "text"}, "kind", "reserved"),
])
def test_custom_field_contract(item, field, message):
    from b2_dataset_chunks.items import validate_custom_item
    from b2_dataset_chunks.storage import StorageError

    with pytest.raises(StorageError) as error:
        validate_custom_item(item, {"index": 3, "files": [{"path": "input.txt"}]}, "item.py", "build_item")
    assert all(word in str(error.value) for word in ("Item 3", "input.txt", field, message))


@pytest.fixture(scope="module")
def custom_bundle(tmp_path_factory):
    from b2_dataset_chunks import packing, storage
    from b2_dataset_chunks.catalog import Catalog

    workspace = tmp_path_factory.mktemp("custom-bundle")
    folder = workspace / "input"
    folder.mkdir()
    for i in range(12):
        (folder / f"{i:02d}").mkdir()
        (folder / f"{i:02d}" / "x.photo.jpg").write_bytes(b"photo" + str(i).encode())
        (folder / f"{i:02d}" / "z.label.txt").write_text(str(i))
    module = workspace / "function"
    module.mkdir()
    (module / "local_helper.py").write_text("FACTOR = 2\n")
    path = module / "json.py"
    path.write_text("""
from local_helper import FACTOR
from pathlib import Path

def build_item(files):
    assert Path(__file__).name == 'json.py'
    photo, label = files
    assert photo.name == 'x.photo.jpg' and label.suffix == '.txt'
    assert photo.parent == label.parent
    value = int(label.read_text())
    return {'score': value * FACTOR, 'pixel': photo.read_bytes(), 'weight': value / 3, 'caption': str(value)}
""")
    fake = FakeS3()
    config = storage.B2Config(ROOT, "fixture-id", "fixture-key", "fixture-bucket", "fixture-region")
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(workspace.parent)
        patch.setattr(storage, "make_s3_client", lambda config: fake)
        packing.pack_dataset(
            Catalog(storage.B2Storage(config)), "custom", folder=folder, from_prefix=None,
            chunk_bytes=300, workers=2, include_sensitive=False, group_by="folder", item_fn=f"{path}:build_item",
            note=lambda message: None, report=lambda *args: None,
        )
    return {key: versions[0].body for key, versions in fake.objects.items()}


def test_custom_packed_fields_export_and_train(s3, custom_bundle, tmp_path, monkeypatch, capsys):
    import torch

    from b2_dataset_chunks import open_dataset
    from b2_dataset_chunks.cli import main

    for key, body in custom_bundle.items():
        s3.put_object(Bucket="fixture-bucket", Key=key, Body=body)
    data = tmp_path / "s3"
    store_objects(data, custom_bundle)
    install_transport(monkeypatch, data, tmp_path / "requests")
    manifest = json.loads(custom_bundle[PACKED + "manifest.json"])
    receipt = json.loads(custom_bundle[PACKED + "version.json"])
    assert receipt["group_by"] == "folder" and receipt["custom"] is True
    assert "json.py" not in custom_bundle[PACKED + "version.json"].decode()
    assert all(len(item["files"]) == 2 for item in manifest["items"])
    assert len({entry["packed_checksum"] for entry in manifest["items"]}) == 12
    ds = open_dataset("custom")
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
    losses = []
    for i in range(3):
        row = ds[i]
        assert row["score"] == 2 * i and row["packed_checksum"] == manifest["items"][i]["packed_checksum"]
        loss = (model(torch.tensor([[row["weight"]]])) - row["score"]).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert all(torch.isfinite(torch.tensor(losses)))
    export = tmp_path / "export"
    assert main(["inspect", "custom", "--index", "4", "--export-dir", str(export)]) == 0
    assert (export / "pixel").read_bytes() == b"photo4"
    assert "Version v1" in capsys.readouterr().out


def test_default_batches_custom_fields_in_two_workers(configured, custom_bundle, tmp_path):
    run, _ = run_spawn_reader(tmp_path, custom_bundle, """
from litdata import StreamingDataLoader
from b2_dataset_chunks import open_dataset

if __name__ == '__main__':
    loader = StreamingDataLoader(open_dataset('custom'), batch_size=4, num_workers=2, multiprocessing_context='spawn')
    observed = {}
    for batch in loader:
        assert len(batch['caption']) == len(batch['pixel']) == len(batch['score'])
        observed.update(zip(batch['score'].tolist(), batch['pixel'], strict=True))
    assert observed == {2 * i: b'photo' + str(i).encode() for i in range(12)}
""")
    assert run.returncode == 0, run.stderr


@pytest.mark.parametrize("mode", ["layout", "exception", "result"])
def test_later_worker_reports_one_safe_error(s3, tmp_path, capfd, mode):
    from b2_dataset_chunks.cli import main

    folder = tmp_path / "input"
    folder.mkdir()
    (folder / "a.txt").touch()
    (folder / "z.txt").touch()
    path = tmp_path / "litdata.py"
    bad = {
        "layout": "return {'value': b'wrong type'}",
        "exception": "raise ValueError('private-exception-content')",
        "result": "return [1, 2]",
    }[mode]
    path.write_text(f"def build_item(files):\n    if files[0].name == 'z.txt':\n        {bad}\n    return {{'value': 1}}\n")
    assert main(["pack", "demo", "--folder", str(folder), "--item-fn", f"{path}:build_item", "--workers", "2", "--json"]) == 1
    result = capfd.readouterr()
    assert not result.out and not s3.objects
    errors = [line for line in result.err.splitlines() if line.startswith("Error")]
    assert len(errors) == 1 and "Item 1" in errors[0] and "z.txt" in errors[0]
    expected = {"layout": ("value",), "exception": ("ValueError",), "result": ("build_item", "litdata.py", "list")}
    assert all(word in errors[0] for word in expected[mode])
    if mode == "exception":
        assert "line 3" in errors[0]
    assert "Traceback" not in result.err and "private-exception-content" not in result.err


@pytest.mark.parametrize("fail_at", ["checksum", "item function"])
def test_worker_disk_exhaustion_reports_tmpdir(s3, tmp_path, capfd, fail_at):
    from b2_dataset_chunks.cli import main

    folder = tmp_path / "input"
    folder.mkdir()
    (folder / "a.txt").write_bytes(b"data")
    path = tmp_path / "item.py"
    path.write_text(
        "import errno\n"
        "from pathlib import Path\n\n"
        "original_open = Path.open\n"
        "def open_path(path, mode='r', *args, **kwargs):\n"
        "    if path.name == 'built-items' and mode == 'ab':\n"
        "        raise OSError(errno.ENOSPC, 'private-disk-error')\n"
        "    return original_open(path, mode, *args, **kwargs)\n"
        "def build_item(files):\n"
        + ("    Path.open = open_path\n" if fail_at == "checksum"
           else "    raise OSError(errno.ENOSPC, 'private-disk-error')\n")
        + "    return {'value': 1}\n"
    )
    assert main([
        "pack", "demo", "--folder", str(folder), "--item-fn", f"{path}:build_item", "--workers", "1", "--json",
    ]) == 1
    result = capfd.readouterr()
    assert not result.out and not s3.objects
    assert "Packing ran out of disk space. Use a TMPDIR with more available space." in result.err
    assert "private-disk-error" not in result.err and "Traceback" not in result.err


def test_check_item_rejects_changed_custom_value(s3, custom_bundle, tmp_path, monkeypatch):
    from b2_dataset_chunks import check_item, open_dataset
    from b2_dataset_chunks.storage import StorageError

    for key, body in custom_bundle.items():
        s3.put_object(Bucket="fixture-bucket", Key=key, Body=body)
    data = tmp_path / "s3"
    store_objects(data, custom_bundle)
    install_transport(monkeypatch, data, tmp_path / "requests")
    reader = open_dataset("custom")
    item = reader[0]
    check_item(reader, item)
    with pytest.raises(StorageError, match="packed checksum"):
        check_item(reader, {**item, "score": 999})


def test_pack_forwards_only_user_output_to_stderr(s3, tmp_path, capfd):
    from b2_dataset_chunks.cli import main

    folder = tmp_path / "input"
    folder.mkdir()
    (folder / "a.txt").touch()
    path = tmp_path / "item.py"
    path.write_text(
        "import sys\n"
        "def build_item(files):\n"
        "    sys.stdout.write('user stdout: ' + files[0].name + '\\n')\n"
        "    sys.stderr.write('user stderr\\n')\n"
        "    raise ValueError('private-exception-content')\n"
    )
    assert main(["pack", "demo", "--folder", str(folder), "--item-fn", f"{path}:build_item", "--json"]) == 1
    result = capfd.readouterr()
    assert result.out == ""
    assert "user stdout: a.txt\n" in result.err
    assert "user stderr\n" in result.err
    assert "ValueError at line 5" in result.err
    assert "Traceback" not in result.err and "private-exception-content" not in result.err


def test_packing_reports_work_completed_before_optimizer_exits(s3, tmp_path, capfd, monkeypatch):
    from b2_dataset_chunks.cli import Reporter, main

    folder = tmp_path / "input"
    folder.mkdir()
    (folder / "a.txt").write_bytes(b"a")
    (folder / "z.txt").write_bytes(b"zz")
    path = tmp_path / "item.py"
    release = tmp_path / "continue-packing"
    path.write_text(
        "from pathlib import Path\n"
        "from time import monotonic, sleep\n"
        "def build_item(files):\n"
        "    if files[0].name == 'z.txt':\n"
        "        deadline = monotonic() + 4\n"
        f"        release = Path({str(release)!r})\n"
        "        while not release.exists() and monotonic() < deadline:\n"
        "            sleep(0.01)\n"
        "        if not release.exists():\n"
        "            raise TimeoutError\n"
        "    return {'data': files[0].read_bytes()}\n"
    )
    progress = Reporter.progress

    def observe(self, label, count, total, size, total_bytes=None):
        progress(self, label, count, total, size, total_bytes)
        if (label, count, total) == ("Building items", 1, 2):
            release.touch()

    monkeypatch.setattr(Reporter, "progress", observe)
    assert main(["pack", "demo", "--folder", str(folder), "--item-fn", f"{path}:build_item",
                 "--workers", "1", "--json"]) == 0
    result = capfd.readouterr()
    assert json.loads(result.out)["items"] == 2
    assert "Building items 0 of 2, 0 of 3 bytes" in result.err
    assert "Building items 2 of 2, 3 of 3 bytes" in result.err
