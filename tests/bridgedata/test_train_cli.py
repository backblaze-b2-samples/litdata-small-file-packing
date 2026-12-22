import json
from hashlib import sha256
from pathlib import Path

import pytest


def _run(tmp_path, *args):
    from examples.bridgedata import train

    return train.main(["example", "--prefix", "sample/test/", "--report-dir", str(tmp_path), *args])


@pytest.mark.parametrize("flags", [("--max-steps", "1", "--full-epoch"), ("--batch-size", "0"), ("--device", "bogus")])
def test_train_rejects_invalid_arguments(tmp_path, capsys, flags):
    assert _run(tmp_path, *flags) == 2
    assert "error:" in capsys.readouterr().err.lower()


def test_train_reports_how_to_pack_an_incompatible_dataset(tmp_path, capsys, monkeypatch):
    from examples.bridgedata import train

    monkeypatch.setattr(train, "open_dataset", lambda *_a, **_k: [{"data": b"x", "index": 0}])
    assert _run(tmp_path) == 2
    assert "--group-by folder --item-fn examples/bridgedata/item.py:build_item" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("corrupt", [False, True])
def test_train_keeps_metrics_local_and_verifies_the_readback(
    tmp_path, monkeypatch, capsys, training_items, cpu_training, corrupt,
):
    from examples.bridgedata import train

    class Dataset(list):
        packed_version = "v3"
        packed_prefix = "sample/test/example/v3/"

    payload = {}

    def open_dataset(dataset, version, **options):
        assert (dataset, version, options["prefix"]) == ("example", None, "sample/test/")
        assert options["shuffle"] is False
        return Dataset(training_items)

    def save_run(dataset, record, files, *, prefix):
        assert (dataset, prefix) == ("example", "sample/test/")
        assert list(files) == ["checkpoint.pt"]
        assert record.keys() == {"kind", "version", "device", "parameters", "checkpoint", "checkpoint_sha256"}
        assert record["version"] == "v3"
        path = files["checkpoint.pt"]
        assert (path.parent / "training.md").is_file() and (path.parent / "training.json").is_file()
        payload["body"] = path.read_bytes()
        assert record["checkpoint_sha256"] == sha256(payload["body"]).hexdigest()
        return dict(record, dataset=dataset, run="training-fixture", prefix=prefix + "example/runs/training-fixture/")

    def read_run_file(dataset, run, name, *, prefix):
        assert (dataset, run, name, prefix) == ("example", "training-fixture", "checkpoint.pt", "sample/test/")
        return payload["body"] + (b"corrupt" if corrupt else b"")

    monkeypatch.setattr(train, "open_dataset", open_dataset)
    monkeypatch.setattr(train, "save_run", save_run)
    monkeypatch.setattr(train, "read_run_file", read_run_file)
    assert _run(tmp_path, "--max-steps", "1", "--device", "cpu", "--json") == int(corrupt)
    out = capsys.readouterr()
    assert "Using CPU because it was requested." in out.err
    assert "Reading metadata" in out.err
    if corrupt:
        assert "SHA-256" in out.err and "Traceback" not in out.err
        assert not out.out
    else:
        result = json.loads(out.out)
        report_dir = Path(result["report_dir"])
        assert result["run"] == "training-fixture" and "held_out_mse" not in result
        local = json.loads((report_dir / "training.json").read_text())
        assert local["held_out_mse"] >= 0 and len(local["losses"]) == 1
        assert "## Held-out evaluation" in (report_dir / "training.md").read_text()


def test_train_maps_expected_open_errors_and_interruptions(tmp_path, capsys, monkeypatch):
    from examples.bridgedata import train

    def fail(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(train, "open_dataset", fail)
    assert _run(tmp_path) == 130
    assert capsys.readouterr().err == "Interrupted.\n"

    def invalid(*_args, **_kwargs):
        raise ValueError("Set a B2 prefix.")

    monkeypatch.setattr(train, "open_dataset", invalid)
    assert _run(tmp_path) == 2
    assert capsys.readouterr().err == "Error: Set a B2 prefix.\n"
