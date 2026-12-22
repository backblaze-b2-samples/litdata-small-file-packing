import json
import math
import runpy
import sys
from collections import Counter
from pathlib import Path

from streaming_transport import install_transport, store_objects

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
    store_objects(data, {key: versions[0].body for key, versions in s3.objects.items()})
    install_transport(monkeypatch, data, tmp_path / "requests")
    monkeypatch.setattr(sys, "argv", [str(trainer), "support", result["version"]])
    runpy.run_path(str(trainer), run_name="__main__")

    epochs = capfd.readouterr().out.splitlines()
    losses = []
    for index, line in enumerate(epochs, start=1):
        prefix = f"Epoch {index} loss "
        assert line.startswith(prefix), line
        losses.append(float(line.removeprefix(prefix)))
    assert len(losses) >= 3 and all(map(math.isfinite, losses))
    assert losses[-1] < losses[0]
