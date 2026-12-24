import json
from hashlib import sha256
from io import BytesIO

import pytest


def _run(tmp_path, *args):
    from examples.bridgedata import train

    return train.main(["example", "--prefix", "sample/test/", "--report-dir", str(tmp_path), *args])


@pytest.mark.parametrize("flags", [("--epochs", "0"), ("--max-steps", "0"), ("--batch-size", "0"), ("--workers", "-1"), ("--device", "bogus")])
def test_train_rejects_invalid_arguments(tmp_path, capsys, flags):
    assert _run(tmp_path, *flags) == 2
    assert "error:" in capsys.readouterr().err.lower()


def test_training_duration_defaults_to_four_epochs_without_a_step_cap():
    from examples.bridgedata.train import _parser

    args = _parser().parse_args(["example"])
    assert args.epochs == 4
    assert args.max_steps is None


def test_training_workers_default_to_eight_and_accept_zero():
    from examples.bridgedata.train import _parser

    assert _parser().parse_args(["example"]).workers == 8
    assert _parser().parse_args(["example", "--workers", "0"]).workers == 0


@pytest.mark.parametrize("failure", [RuntimeError, AttributeError])
def test_train_does_not_print_nested_runtime_details(tmp_path, capsys, monkeypatch, failure):
    from examples.bridgedata import train

    def fail(*_args, **_kwargs):
        raise failure("fixture-secret fixture-bucket https://fixture-endpoint /fixture/path Traceback")

    monkeypatch.setattr(train, "open_dataset", fail)
    assert _run(tmp_path) == 1
    message = capsys.readouterr().err
    assert "Check" in message
    assert all(value not in message for value in ("fixture-", "https://", "/fixture/", "Traceback"))


def test_train_prefetch_reports_a_safe_error_even_without_workers(tmp_path, capsys, monkeypatch):
    from types import SimpleNamespace

    from litdata.streaming.reader import PrepareChunksThread

    from examples.bridgedata import train

    def fail(*_args, **_kwargs):
        failure = RuntimeError("fixture-endpoint /fixture/path")
        thread = SimpleNamespace(_rank=0, _worker_env=SimpleNamespace(rank=0))
        PrepareChunksThread._report_crash(thread, failure)
        raise failure

    monkeypatch.setattr(train, "open_dataset", fail)
    assert _run(tmp_path, "--workers", "0") == 1
    message = capsys.readouterr().err
    assert "packed chunk could not be prefetched" in message
    assert "fixture-endpoint" not in message and "/fixture/path" not in message


def test_train_reports_how_to_pack_an_incompatible_dataset(tmp_path, capsys, monkeypatch):
    from examples.bridgedata import train

    monkeypatch.setattr(train, "open_dataset", lambda *_a, **_k: [{"data": b"x", "index": 0}])
    assert _run(tmp_path) == 2
    assert "--group-by folder --item-fn examples/bridgedata/item.py:build_item" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("mode", ["text", "json", "corrupt"])
def test_train_keeps_metrics_local_and_verifies_the_readback(
    tmp_path, monkeypatch, capsys, training_items, cpu_training, s3, mode,
):
    from b2_dataset_chunks.cli import main as cli
    from examples.bridgedata import train

    from .test_training import FixedOrderItems

    class Dataset(FixedOrderItems):
        packed_version = "v3"
        packed_prefix = "sample/test/example/v3/"

    def open_dataset(dataset, version, **options):
        assert (dataset, version, options["prefix"]) == ("example", None, "sample/test/")
        assert options["shuffle"] is False and options["max_cache_size"] == "4GB"
        assert options["max_pre_download"] == 2
        return Dataset(training_items)

    if mode == "corrupt":
        get_object = s3.get_object

        def corrupt_checkpoint(**options):
            response = get_object(**options)
            if options["Key"].endswith("/checkpoint.pt"):
                body = response["Body"].read()
                response["Body"] = BytesIO(bytes([body[0] ^ 1]) + body[1:])
            return response

        monkeypatch.setattr(s3, "get_object", corrupt_checkpoint)

    checked = []

    def check_item(dataset, item):
        assert dataset.packed_version == "v3"
        checked.append(item["index"])

    monkeypatch.setattr(train, "open_dataset", open_dataset)
    monkeypatch.setattr(train, "check_item", check_item)
    flags = () if mode == "text" else ("--json",)
    assert _run(tmp_path, "--epochs", "2", "--max-steps", "1", "--device", "cpu", "--workers", "0", *flags) == int(mode == "corrupt")
    out = capsys.readouterr()
    assert "Using CPU because it was requested." in out.err
    assert "Reading metadata" in out.err
    run_keys = [key for key in s3.objects if key.endswith("/run.json")]
    if mode == "corrupt":
        assert ("SHA-256" in out.err or "checksum" in out.err) and "Traceback" not in out.err
        assert not out.out
        assert not run_keys
        assert cli(["list", "example", "--prefix", "sample/test/", "--json"]) == 0
        assert json.loads(capsys.readouterr().out)["items"] == []
    else:
        (run_key,) = run_keys
        receipt = json.loads(s3.objects[run_key][0].body)
        (report_dir,) = tmp_path.glob("training-*")
        checkpoint = (report_dir / "checkpoint.pt").read_bytes()
        from b2_dataset_chunks import read_run_file

        assert 44_000_000 <= len(checkpoint) <= 47_000_000
        assert receipt["files"]["checkpoint.pt"]["size"] == len(checkpoint)
        assert read_run_file("example", receipt["run"], "checkpoint.pt", prefix="sample/test/") == checkpoint
        assert receipt["architecture"] == "resnet18"
        assert receipt["image_size"] == [128, 128] and receipt["precision"] == "fp32"
        assert receipt["checkpoint_sha256"] == sha256(checkpoint).hexdigest()
        assert receipt["version"] == "v3" and "held_out_mse" not in receipt
        if mode == "json":
            result = json.loads(out.out)
            assert result["run"] == receipt["run"] and result["report_dir"] == str(report_dir)
            assert result["steps"] == 1 and result["file_count"] == 1 and result["file_bytes"] == len(checkpoint)
        else:
            assert "1 optimizer step" in out.out and "1 file" in out.out
            assert f"{len(checkpoint):,} bytes" in out.out and receipt["prefix"] in out.out
        local = json.loads((report_dir / "training.json").read_text())
        assert local["held_out_mse"] >= 0 and len(local["losses"]) == 1
        assert local["parameters"] == receipt["parameters"] == {
            "batch_size": 64, "epochs": 2, "max_steps": 1, "lr": 0.001, "seed": 0, "workers": 0,
        }
        assert "## Held-out evaluation" in (report_dir / "training.md").read_text()
        assert checked == list(range(len(training_items)))


def test_verify_checkpoint_uses_the_verified_run_file_and_safe_loader(tmp_path, monkeypatch):
    import pickle

    import torch

    from examples.bridgedata import train

    path = tmp_path / "unsafe.pt"
    torch.save({"unsafe": path}, path)
    monkeypatch.setattr(train, "read_run_file", lambda *_args, **_options: path.read_bytes())
    with pytest.raises(pickle.UnpicklingError, match="Weights only load failed"):
        train.verify_checkpoint(
            {"dataset": "example", "run": "training-fixture", "checkpoint": "checkpoint.pt"},
            prefix="sample/test/", directory=tmp_path,
        )


def test_train_maps_expected_open_errors_and_interruptions(tmp_path, capsys, monkeypatch):
    from examples.bridgedata import train

    def fail(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(train, "open_dataset", fail)
    assert _run(tmp_path) == 130
    assert capsys.readouterr().err == "Checking stored objects for dataset 'example'.\nInterrupted.\n"

    def invalid(*_args, **_kwargs):
        raise ValueError("Set a B2 prefix.")

    monkeypatch.setattr(train, "open_dataset", invalid)
    assert _run(tmp_path) == 2
    assert capsys.readouterr().err == "Checking stored objects for dataset 'example'.\nError: Set a B2 prefix.\n"


@pytest.mark.parametrize(("seed", "litdata_seed"), [(7, 7), (-1, 2**32 - 1), (2**32 + 3, 3)])
def test_train_passes_a_numpy_compatible_seed_to_the_open_dataset(tmp_path, monkeypatch, seed, litdata_seed):
    from examples.bridgedata import train

    def open_dataset(*_args, **options):
        assert options["seed"] == litdata_seed
        return []

    monkeypatch.setattr(train, "open_dataset", open_dataset)
    assert _run(tmp_path, "--seed", str(seed)) == 2
