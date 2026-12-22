from hashlib import sha256
from pathlib import Path

from streaming_transport import install_transport, store_objects

from b2_dataset_chunks import open_dataset
from b2_dataset_chunks.cli import main
from examples.bridgedata.item import reconstruct_step_json


def test_pack_and_export_prepared_step_folders(s3, write_step, tmp_path, monkeypatch, capfd):
    folder = tmp_path / "steps"
    folder.mkdir()
    expected = []
    for i, images in enumerate(({0: b"\xff\xd8one\xff\xd9"}, {1: b"\xff\xd8two\xff\xd9"}, {0: b"\xff\xd8three\xff\xd9"})):
        name = f"step-{i}"
        metadata, paths = write_step(name, images, step=i)
        paths[0].parent.rename(folder / name)
        expected.append((metadata, images))
    item = Path(__file__).resolve().parents[2] / "examples/bridgedata/item.py"
    assert main(["pack", "fixture", "--folder", str(folder), "--group-by", "folder",
                 "--item-fn", f"{item}:build_item", "--workers", "2"]) == 0
    data = tmp_path / "bucket"
    store_objects(data, {key: versions[0].body for key, versions in s3.objects.items()})
    install_transport(monkeypatch, data, tmp_path / "requests")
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
    assert "Packed v1" in capfd.readouterr().out
