import subprocess
from hashlib import sha256
from pathlib import Path

import pytest
from streaming_transport import install_transport, store_objects

from b2_dataset_chunks import open_dataset
from b2_dataset_chunks.cli import main
from examples.bridgedata.item import reconstruct_step_json

from .conftest import rlds_jpeg


@pytest.fixture
def packed_steps(s3, write_step, tmp_path, monkeypatch, capfd):

    folder = tmp_path / "steps"
    folder.mkdir()
    expected = []
    for i, images in enumerate(({0: rlds_jpeg(32)}, {1: rlds_jpeg(64)}, {0: rlds_jpeg(96)})):
        name = f"step-{i}"
        metadata, paths = write_step(name, images, step=i)
        paths[0].parent.rename(folder / name)
        expected.append((metadata, images))
    item = Path(__file__).resolve().parents[2] / "examples/bridgedata/item.py"
    assert main(["pack", "fixture", "--folder", str(folder), "--group-by", "folder",
                 "--item-fn", f"{item}:build_item", "--workers", "2"]) == 0
    assert "Packed v1" in capfd.readouterr().out
    data = tmp_path / "bucket"
    store_objects(data, {key: versions[0].body for key, versions in s3.objects.items()})
    install_transport(monkeypatch, data, tmp_path / "requests")
    return expected


def test_pack_and_export_prepared_step_folders(packed_steps, tmp_path):
    expected = packed_steps
    reader = open_dataset("fixture")
    seen = []
    for row in reader:
        pos = row["index"]
        seen.append(pos)
        raw, images = expected[pos]
        assert reconstruct_step_json(row) == raw
        output = tmp_path / f"out-{pos}"
        assert main(["inspect", "fixture", "--index", str(pos), "--export-dir", str(output)]) == 0
        for slot, body in images.items():
            exported = (output / f"image_{slot}").read_bytes()
            assert sha256(exported).digest() == sha256(body).digest()
    assert seen == list(range(len(expected)))


@pytest.mark.parametrize("change", [{"instruction": "changed instruction"}, {"image_0": rlds_jpeg(160)}],
                         ids=["instruction", "jpeg"])
def test_training_refuses_changed_first_pass_payload(packed_steps, tmp_path, monkeypatch, capsys, change):
    from examples.bridgedata import train

    dataset = open_dataset("fixture", shuffle=False)
    read_next = type(dataset).__next__

    def altered(reader):
        row = read_next(reader)
        return dict(row, **change) if row["index"] == 0 else row

    monkeypatch.setattr(type(dataset), "__next__", altered)
    monkeypatch.setattr(train, "open_dataset", lambda *_args, **_kwargs: dataset)
    assert train.main(["fixture", "--device", "cpu", "--report-dir", str(tmp_path)]) == 1
    assert "failed packed checksum verification" in capsys.readouterr().err
    assert not list(tmp_path.glob("training-*/checkpoint.pt"))


def test_inspect_exports_to_a_directory_created_with_mktemp(s3, tmp_path, monkeypatch):
    folder = tmp_path / "files"
    folder.mkdir()
    original = b"An example support message.\n"
    (folder / "message.txt").write_bytes(original)
    assert main(["pack", "support-files", "--folder", str(folder)]) == 0
    data = tmp_path / "bucket"
    store_objects(data, {key: versions[0].body for key, versions in s3.objects.items()})
    install_transport(monkeypatch, data, tmp_path / "requests")

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    alias = tmp_path / "linked-scratch"
    alias.symlink_to(scratch, target_is_directory=True)
    monkeypatch.setenv("TMPDIR", str(alias))
    output = Path(subprocess.check_output(["mktemp", "-d"], text=True).strip())
    assert output.parent == alias
    assert main(["inspect", "support-files", "--index", "0", "--export-dir", str(output)]) == 0
    assert (output / "message.txt").read_bytes() == original
