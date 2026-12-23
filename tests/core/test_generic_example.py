import json
import math
import sys
from collections import Counter
from pathlib import Path

from streaming_transport import install_transport, run_spawn_reader, store_objects

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "generic"


def test_support_messages_have_one_text_and_label_per_stem():
    files = EXAMPLE / "files"
    expected = {f"{position:03d}.{suffix}" for position in range(1, 25) for suffix in ("txt", "json")}
    assert {path.name for path in files.iterdir()} == expected
    assert all(path.read_text(encoding="utf-8").strip() for path in files.glob("*.txt"))
    labels = Counter(json.loads(path.read_bytes())["label"] for path in files.glob("*.json"))
    assert labels == {"billing": 8, "delivery": 8, "technical": 8}


def test_support_examples_upload_pack_and_train(s3, tmp_path, monkeypatch, capfd):
    from b2_dataset_chunks.cli import main

    trainer = EXAMPLE / "train.py"
    assert trainer.is_file()
    # A short page forces packing to consume the complete raw inventory.
    s3.page_size = 3
    assert main(["upload", "support", str(EXAMPLE / "files"), "--json"]) == 0
    uploaded = json.loads(capfd.readouterr().out)
    assert uploaded["count"] == 48
    item_fn = f"{EXAMPLE / 'item.py'}:build_item"
    assert main(["pack", "support", "--group-by", "stem", "--item-fn", item_fn, "--workers", "1", "--json"]) == 0
    packed = capfd.readouterr()
    result = json.loads(packed.out)
    assert result["items"] == 24
    assert "Staging 0 of 48" in packed.err and "Staging 48 of 48" in packed.err

    data = tmp_path / "objects"
    objects = {key: versions[0].body for key, versions in s3.objects.items()}
    store_objects(data, objects)
    install_transport(monkeypatch, data, tmp_path / "requests")
    output = tmp_path / "export"
    assert main(["inspect", "support", "--export-dir", str(output), "--json"]) == 0
    inspected = capfd.readouterr()
    assert json.loads(inspected.out)["exported"] == []
    assert "Nothing to export" in inspected.err and not output.exists()
    run, _ = run_spawn_reader(tmp_path, objects, trainer.read_text(), "support", result["version"])
    assert run.returncode == 0, run.stderr
    epochs = run.stdout.splitlines()
    losses = []
    for index, line in enumerate(epochs, start=1):
        prefix = f"Epoch {index} loss "
        assert line.startswith(prefix), line
        losses.append(float(line.removeprefix(prefix)))
    assert len(losses) >= 3 and all(map(math.isfinite, losses))
    assert losses[-1] < losses[0]


def test_generic_training_configures_persistent_workers(monkeypatch):
    import pytest

    from examples.generic import train

    class Ready(Exception):
        pass

    dataset = object()

    def check_loader(source, **options):
        assert source is dataset
        assert options["num_workers"] == 2 and options["persistent_workers"] is True
        raise Ready

    monkeypatch.setattr(sys, "argv", ["train.py", "support"])
    monkeypatch.setattr(train, "open_dataset", lambda *args: dataset)
    monkeypatch.setattr(train, "StreamingDataLoader", check_loader)
    with pytest.raises(Ready):
        train.main()


def test_generic_training_completes_four_epochs_on_local_chunks(tmp_path, monkeypatch, capsys):
    from litdata import StreamingDataLoader, StreamingDataset
    from litdata.streaming.writer import BinaryWriter

    from b2_dataset_chunks.litdata_io import wrap_item
    from examples.generic import train
    from examples.generic.item import build_item

    directory = tmp_path / "chunks"
    directory.mkdir()
    writer = BinaryWriter(str(directory), chunk_size=6)
    for index, message in enumerate(sorted((EXAMPLE / "files").glob("*.txt"))):
        writer.add_item(index, wrap_item(build_item([message, message.with_suffix(".json")])))
    writer.done()
    writer.merge()
    capsys.readouterr()

    def open_local(dataset, version):
        assert (dataset, version) == ("support", "v1")
        return StreamingDataset(str(directory))

    def inline_loader(dataset, *, batch_size, **_):
        return StreamingDataLoader(dataset, batch_size=batch_size, num_workers=0)

    monkeypatch.setattr(sys, "argv", ["train.py", "support", "v1"])
    monkeypatch.setattr(train, "open_dataset", open_local)
    monkeypatch.setattr(train, "StreamingDataLoader", inline_loader)
    train.main()
    epochs = capsys.readouterr().out.splitlines()
    assert len(epochs) == 4
    losses = []
    for number, line in enumerate(epochs, 1):
        prefix = f"Epoch {number} loss "
        assert line.startswith(prefix)
        losses.append(float(line.removeprefix(prefix)))
    assert all(map(math.isfinite, losses))
    assert losses[-1] < losses[0]
