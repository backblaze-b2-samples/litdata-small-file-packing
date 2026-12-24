import json
import weakref
from contextlib import nullcontext
from functools import wraps
from inspect import signature
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from b2_dataset_chunks import compare_sources

from .conftest import rlds_jpeg
from .test_training import FixedOrderItems

PRIVATE = ("private-credential", "private-bucket", "private-endpoint", "private-host", "/private/report-path")


@pytest.mark.parametrize(("count", "requested", "effective"), [(1, 8, 0), (6, 8, 3), (100, 8, 8), (100, 0, 0)])
def test_prepare_uses_packed_workers_with_training_cap(monkeypatch, count, requested, effective):
    from examples.bridgedata import compare

    dataset = MagicMock(spec=compare.training.StreamingDataset)
    dataset.__len__.return_value = count
    dataset.packed_version = "v1"
    monkeypatch.setattr(compare, "open_dataset", lambda *args, **kwargs: dataset)

    def scan(reader, verify, report, *, workers=0, batch_size=64):
        assert reader is dataset
        assert (workers, batch_size) == (effective, 16)
        return [SimpleNamespace(action=(0.0,) * 7, state=(0.0,) * 7, instruction="open", camera_mask=1)]

    monkeypatch.setattr(compare.training, "_scan_metadata", scan)
    args = compare._parser().parse_args(["demo", "--packed-workers", str(requested), "--batch-size", "16"])
    assert compare._prepare(args, 1)[:3] == ("v1", 1, 1)
    dataset.reset.assert_called_once()


@pytest.fixture
def steps(write_step):
    from examples.bridgedata.item import build_item

    rows = []
    cameras_by_step = ({0: rlds_jpeg(30), 1: rlds_jpeg(60), 2: rlds_jpeg(90)}, {}, {1: rlds_jpeg(60), 2: rlds_jpeg(90)})
    for index, cameras in enumerate(cameras_by_step):
        _, paths = write_step(
            f"step-{index}", cameras, step=index, state=[float(index)] * 7, action=[float(index)] * 7,
            instruction=["open drawer", "close gripper", "close drawer"][index],
        )
        rows.append((paths, dict(build_item(paths), index=index, checksum=f"digest-{index}")))
    return rows


def _result():
    def run(source, total, opening, waiting, training, peak, requests, extra):
        return {
            "source": source, "seconds_total": total, "seconds_open": opening, "seconds_wait": waiting,
            "seconds_consume": training, "peak_cache_bytes": peak * 1_000_000,
            "bytes": 700_000_000 if source == "packed" else 900_000_000,
            "items": 3, "cooldown_seconds": 0,
            "requests": {"count": requests, "label": "measured", "extra_attempts": extra, "method": "HTTP attempts."},
        }

    return {
        "version": "v4", "region": "fixture-region", "read_order": ["packed", "raw", "raw", "packed", "packed", "raw"],
        "packed_prefix": PRIVATE[0], "raw_prefix": PRIVATE[-1],
        "configuration": {
            "packed_workers": 2, "raw_workers": 2, "raw_threads": 32, "repeats": 3, "cooldown": 0,
            "packed_batch_size": 2, "raw_batch_size": 2, "cache_limit_bytes": 512_000_000,
            "seed": 7, "shuffle": True, "requested_workers": {"packed_workers": 2, "raw_workers": 2},
            "architecture": "resnet18", "image_size": [128, 128],
            "cooldown_reason": "B2 applies a request rate limit per account.",
        },
        "packed": {"median_seconds": 9, "range_seconds": [7, 13], "runs": [
            run("packed", 13, 1, 6, 3, 510, 10, 1), run("packed", 7, 2, 2, 1, 490, 9, 0),
            run("packed", 9, 1, 2, 5, 500, 9, 0),
        ]},
        "raw": {"median_seconds": 18, "range_seconds": [12, 20], "runs": [
            run("raw", 18, 2, 10, 4, 0, 22, 2), run("raw", 12, 1, 4, 5, 0, 20, 0),
            run("raw", 20, 3, 11, 3, 0, 23, 3),
        ]},
    }


def test_compare_releases_preparation_and_warms_each_run_from_the_same_seed(
    steps, tmp_path, monkeypatch, capsys, cpu_training,
):
    from b2_dataset_chunks import comparison
    from examples.bridgedata import compare

    events, verified, initial = [], [], []
    elapsed = 0
    reader = cache_path = None
    timed = False

    class Dataset(FixedOrderItems):
        packed_version = "v4"

        def __iter__(self):
            events.append("metadata")
            return super().__iter__()

        def reset(self):
            events.append("reset")

    def open_dataset(dataset, requested, **options):
        nonlocal reader, cache_path
        assert (dataset, requested, options["prefix"]) == ("demo", None, "sample/test/")
        assert options["max_pre_download"] == 2
        instance = Dataset([item for _, item in steps])
        reader = weakref.ref(instance)
        cache_path = Path(options["cache_dir"])
        (cache_path / "chunk").write_text("data")
        return instance

    class TinyModel(torch.nn.Linear):
        def __init__(self, words):
            assert words == 6
            super().__init__(7, 7)

    def optimize(model, optimizer, batch, normal, device, *, precision):
        nonlocal elapsed
        assert precision == "fp32"
        assert optimizer.param_groups[0]["lr"] == 0.001
        assert normal["state_mean"].tolist() == [1.0] * 7
        if timed:
            initial.append((model.weight.detach().clone(), len(optimizer.state)))
            elapsed += 3
        else:
            events.append(("warm", len(batch.state), len(batch.images)))
        optimizer.zero_grad()
        model(batch.state).sum().backward()
        optimizer.step()

    @wraps(compare_sources)
    def measure(dataset, version, **options):
        nonlocal timed, elapsed
        assert reader() is None
        assert not cache_path.exists()
        assert events == ["metadata", "reset"]
        assert verified == [0, 1, 2]
        assert (dataset, version, options["shuffle"], options["batch_size"], options["seed"]) == (
            "demo", "v4", True, 2, 7,
        )
        assert options["cache_limit"] == 512_000_000
        for transform in ("from_packed", "from_raw"):
            consumer = options["make_consumer"]()
            assert [event for event in events if isinstance(event, tuple)][-2:] == [("warm", 2, 3), ("warm", 1, 2)]
            paths, item = steps[1]
            sample = (options[transform](item) if transform == "from_packed"
                      else options[transform]({path.name: path.read_bytes() for path in paths}))
            batch = options["collate"]([sample])
            assert len(batch.images) == 0 and batch.instruction_ids.tolist() == [[2, 4]]

            def open_loader(batch=batch):
                nonlocal elapsed
                elapsed += 2

                def batches():
                    nonlocal elapsed
                    elapsed += 5
                    yield (0,), batch

                return nullcontext(batches())

            timed = True
            actual = comparison._measure(
                open_loader, lambda _indices, batch, consumer=consumer: consumer(batch), "raw", [10], lambda *_: None,
            )
            timed = False
            assert [actual[key] for key in ("seconds_open", "seconds_wait", "seconds_consume", "seconds_total")] == [
                2, 5, 3, 10,
            ]
        return _result()

    monkeypatch.setattr(comparison, "perf_counter", lambda: elapsed)
    monkeypatch.setattr(compare, "open_dataset", open_dataset)
    monkeypatch.setattr(compare, "check_item", lambda dataset, item: verified.append(item["index"]))
    monkeypatch.setattr(compare, "compare_sources", measure)
    monkeypatch.setattr(compare.cloning, "BehaviorCloningNet", TinyModel)
    monkeypatch.setattr(compare, "optimizer_step", optimize)
    monkeypatch.setattr(compare, "save_run", lambda *_, **__: {"run": "comparison-test", "prefix": "sample/demo/"})
    assert compare.main([
        "demo", "--prefix", "sample/test/", "--report-dir", str(tmp_path), "--cache-limit", "512MB",
        "--batch-size", "2", "--device", "cpu", "--seed", "7",
    ]) == 0, capsys.readouterr().err
    assert len(initial) == 2
    assert torch.equal(initial[0][0], initial[1][0])
    assert initial[0][1] == initial[1][1] == 0


@pytest.mark.parametrize("modified", [False, True])
def test_reports_match_local_and_published_content_and_use_measured_runs(s3, tmp_path, monkeypatch, capsys, modified):
    from b2_dataset_chunks import read_run_file
    from examples.bridgedata import compare

    for name, value in zip(("B2_APPLICATION_KEY", "B2_BUCKET_NAME", "B2_ENDPOINT_URL", "HOSTNAME"), PRIVATE[:4], strict=True):
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(compare.platform, "node", lambda: PRIVATE[3])
    monkeypatch.setattr(compare.platform, "release", lambda: PRIVATE[3])
    monkeypatch.setattr(compare, "_prepare", lambda *_: ("v4", 3, 1, {}, {}))
    monkeypatch.setattr(compare, "compare_sources", wraps(compare_sources)(lambda *_, **__: _result()))
    git_calls = []
    commit = "a" * 40

    def git(command, **kwargs):
        git_calls.append(command)
        if command[-2:] == ["rev-parse", "HEAD"]:
            return SimpleNamespace(stdout=commit + "\n")
        assert "status" in command and "--untracked-files=no" in command
        return SimpleNamespace(stdout=" M tracked.py\n" if modified else "")

    monkeypatch.setattr(compare.subprocess, "run", git)
    root = tmp_path / PRIVATE[-1].lstrip("/")
    assert compare.main(["demo", "--report-dir", str(root), "--device", "cpu", "--json"]) == 0
    output = capsys.readouterr()
    receipt = json.loads(output.out)
    (directory,) = root.glob("comparison-*")
    assert receipt["report_dir"] == str(directory)
    assert str(directory) in output.err
    bodies = {name: (directory / name).read_bytes() for name in ("comparison.md", "comparison.json")}
    for name, body in bodies.items():
        assert read_run_file("demo", receipt["run"], name) == body
    report = bodies["comparison.md"].decode()
    assert report.splitlines()[2].startswith("| Source | Median epoch time")
    assert "| Peak disk (MB) | Cache limit (MB) |" in report.splitlines()[2]
    assert "| Packed | 9.000 | 7.000 to 13.000 | 3.000 | 4.000 | 510.00 | 512.00 |" in report
    assert "| Raw | 18.000 | 12.000 to 20.000 | 4.000 | 12.000 | 0.00 | n/a |" in report
    assert "2.00 times sooner" in report
    assert [line.split("|")[2].strip().lower() for line in report.splitlines() if line[2:3].isdigit()] == [
        "packed", "raw", "raw", "packed", "packed", "raw",
    ]
    assert "700 MB" in report and "512.00" in report
    assert "Metadata" in report and "warm-up" in report and "request rate limit per account" in report
    data = json.loads(bodies["comparison.json"])
    expected_commit = commit + " (modified)" if modified else commit
    assert f"| Commit | {expected_commit} |" in report
    assert data["environment"]["commit"] == expected_commit
    assert len(git_calls) == 2
    assert data["environment"]["b2_region"] == "fixture-region"
    assert data["configuration"]["lr"] == 0.001
    assert data["packed"]["runs"][0]["requests"]["extra_attempts"] == 1
    assert data["raw"]["runs"][0]["requests"]["extra_attempts"] == 2
    stored = read_run_file("demo", receipt["run"]).decode()
    added = {
        "report_dir": str(directory), "file_count": len(bodies), "file_bytes": sum(map(len, bodies.values())),
    }
    assert receipt == json.loads(stored) | added
    everything = stored + report + bodies["comparison.json"].decode()
    assert all(value not in everything for value in PRIVATE)
    assert str(tmp_path) not in everything
    assert "loss" not in everything.lower()


@pytest.mark.parametrize(("median", "outcome"), [(21, "packed epoch took longer"), (18, "median epoch times were equal")])
def test_report_says_when_packed_did_not_finish_sooner(median, outcome):
    from examples.bridgedata.compare import _render_report

    result = _result()
    result.update(environment={}, dataset="demo")
    result["packed"]["median_seconds"] = median
    result["configuration"]["lr"] = 0.001
    report = _render_report(result)
    assert outcome in report
    assert "times sooner" not in report


def test_report_describes_a_speedup_that_rounds_to_one():
    from examples.bridgedata.compare import _render_report

    result = _result()
    result.update(environment={}, dataset="demo")
    result["configuration"]["lr"] = 0.001
    result["packed"]["median_seconds"] = 17.99
    report = _render_report(result)
    assert "The packed epoch finished slightly sooner" in report
    assert "1.00 times sooner" not in report


@pytest.mark.parametrize("overshoot", [False, True])
def test_report_distinguishes_dataset_size_from_peak_cache_use(overshoot):
    from examples.bridgedata.compare import _render_report

    result = _result()
    result.update(environment={}, dataset="demo")
    result["configuration"]["lr"] = 0.001
    peak_mb = 515 if overshoot else 510
    result["packed"]["runs"][0]["peak_cache_bytes"] = peak_mb * 1_000_000
    report = _render_report(result)
    assert f"| {peak_mb}.00 | 512.00 |" in report
    assert "700 MB and exceeds the 512 MB cache limit" in report


def test_compare_defaults_match_library_and_errors_are_safe(monkeypatch, capsys):
    from examples.bridgedata import compare

    defaults = compare._parser().parse_args(["demo"])
    for name in ("packed_workers", "raw_workers", "raw_threads", "repeats", "cooldown", "batch_size", "seed", "cache_limit"):
        assert getattr(defaults, name) == signature(compare_sources).parameters[name].default
    assert compare._parser().parse_args(["demo", "--cooldown", "3600"]).cooldown == 3600

    def fail(*_, **__):
        raise RuntimeError(" ".join(PRIVATE))

    monkeypatch.setattr(compare, "open_dataset", fail)
    assert compare.main(["demo", "--device", "cpu"]) == 1
    output = capsys.readouterr()
    assert not output.out
    assert "Check" in output.err and "Traceback" not in output.err
    assert all(value not in output.err for value in PRIVATE)


@pytest.mark.parametrize(("flag", "value"), [
    ("--packed-workers", "257"), ("--raw-workers", "257"), ("--raw-threads", "257"),
    ("--repeats", "101"), ("--batch-size", "65537"), ("--cooldown", "3600.01"),
    ("--cooldown", "1e100"), ("--cooldown", "nan"), ("--cache-limit", "0MB"), ("--cache-limit", "invalid"),
])
def test_compare_rejects_invalid_options_before_metadata(monkeypatch, capsys, flag, value):
    from examples.bridgedata import compare

    def unexpected(*args):
        pytest.fail("Invalid arguments reached the metadata scan")

    monkeypatch.setattr(compare, "_prepare", unexpected)
    assert compare.main(["demo", "--device", "cpu", flag, value]) == 2
    assert flag in capsys.readouterr().err


def test_compare_checks_report_permissions_before_reading(tmp_path, monkeypatch, capsys):
    from examples.bridgedata import compare

    reports = tmp_path / "reports"
    reports.mkdir()
    reports.chmod(0o500)

    def unexpected(*args, **kwargs):
        pytest.fail("Comparison opened the dataset before checking the report directory")

    monkeypatch.setattr(compare, "open_dataset", unexpected)
    assert compare.main(["demo", "--device", "cpu", "--report-dir", str(reports)]) == 1
    assert "report directory permissions" in capsys.readouterr().err
    assert not list(reports.iterdir())


def test_compare_rejects_undersized_cache_before_scanning_items(monkeypatch, capsys):
    from examples.bridgedata import compare

    dataset = MagicMock(spec=compare.training.StreamingDataset)
    dataset.__len__.return_value = 12
    dataset.packed_chunks = {"chunk-0-0.bin": 2_000_000}
    monkeypatch.setattr(compare, "open_dataset", lambda *args, **kwargs: dataset)

    def unexpected(*args, **kwargs):
        pytest.fail("An undersized cache reached the metadata scan")

    monkeypatch.setattr(compare.training, "_scan_metadata", unexpected)
    assert compare.main(["demo", "--device", "cpu", "--packed-workers", "4", "--cache-limit", "23MB"]) == 2
    assert "24,000,000 bytes" in capsys.readouterr().err
    dataset.reset.assert_called_once()


@pytest.mark.parametrize(("flags", "diagnostic"), [
    (["--batch-size", "bad-value"], "argument --batch-size"),
    (["--unknown-option=bad-value"], "unrecognized arguments: --unknown-option=bad-value"),
])
def test_compare_reports_argparse_errors(capsys, flags, diagnostic):
    from examples.bridgedata import compare

    assert compare.main(["demo", *flags, "--json"]) == 2
    output = capsys.readouterr()
    assert not output.out
    assert diagnostic in output.err and "bad-value" in output.err
    assert "usage:" in output.err and "error:" in output.err


def test_compare_reports_the_invalid_packed_position(steps, monkeypatch, capsys):
    from examples.bridgedata import compare

    class Dataset(FixedOrderItems):
        packed_version = "v4"

        def reset(self):
            pass

    monkeypatch.setattr(compare, "open_dataset", lambda *_, **__: Dataset([dict(steps[0][1], index=4)]))
    assert compare.main(["demo", "--device", "cpu"]) == 1
    output = capsys.readouterr()
    assert not output.out
    assert "Step at stream position 0 has a packed index out of range" in output.err


@pytest.mark.parametrize(
    ("operation", "error_type", "code", "message"),
    [
        ("open_dataset", "InputError", 2, "Set B2_SAMPLE_ROOT or pass --prefix with a nonempty prefix."),
        ("check_item", "StorageError", 1, "Item 0 failed packed checksum verification. Repack the dataset."),
        ("compare_sources", "StorageError", 1, "The raw loader stopped. Check memory or lower the worker count."),
        ("save_run", "TransientStorageError", 1, "Could not complete upload under prefix 'sample/demo/' (RequestTimeout)."),
    ],
)
def test_compare_shows_expected_library_errors(steps, tmp_path, monkeypatch, capsys, operation, error_type, code, message):
    from b2_dataset_chunks import storage, storage_errors
    from examples.bridgedata import compare

    class Dataset(FixedOrderItems):
        packed_version = "v4"

        def reset(self):
            pass

    error = storage.InputError if error_type == "InputError" else getattr(storage_errors, error_type)

    def fail(*_, **__):
        raise error(message)

    monkeypatch.setattr(compare, "open_dataset", lambda *_, **__: Dataset([item for _, item in steps]))
    monkeypatch.setattr(compare, "check_item", lambda *_, **__: None)
    monkeypatch.setattr(compare, "compare_sources", lambda *_, **__: _result())
    monkeypatch.setattr(compare, operation, fail)
    assert compare.main(["demo", "--device", "cpu", "--report-dir", str(tmp_path)]) == code
    output = capsys.readouterr()
    assert not output.out
    assert output.err.splitlines()[-1] == f"Error: {message}"
    if operation == "open_dataset":
        assert output.err.splitlines()[-2] == "Checking stored objects for dataset 'demo'."


def test_compare_shows_why_the_metadata_pass_stopped(steps, tmp_path, monkeypatch, capsys):
    from examples.bridgedata import compare
    from examples.bridgedata.catalog import BridgeDataError

    class Dataset(FixedOrderItems):
        def reset(self):
            pass

    def fail(*_, **__):
        raise BridgeDataError("Could not read packed steps.")

    monkeypatch.setattr(compare, "open_dataset", lambda *_, **__: Dataset([item for _, item in steps]))
    monkeypatch.setattr(compare.training, "_scan_metadata", fail)
    assert compare.main(["demo", "--device", "cpu", "--report-dir", str(tmp_path)]) == 1
    assert capsys.readouterr().err.splitlines()[-1] == "Error: Could not read packed steps."


def test_compare_reports_all_notes_and_periodic_progress(tmp_path, monkeypatch, capsys):
    from examples.bridgedata import compare

    def measure(*_, note, report, **__):
        note("Planned 1 read per source. Packed total 4096 bytes and about 3 requests.")
        note("Waiting 1 second before raw read.")
        for completed in (0, 16, 33, 48, 68, 82, 100):
            report("Packed read", completed, 100, completed * 10, 1000)
        return _result()

    monkeypatch.setattr(compare, "_prepare", lambda *_: ("v4", 100, 1, {}, {}))
    monkeypatch.setattr(compare, "compare_sources", measure)
    monkeypatch.setattr(compare, "save_run", lambda *_, **__: {"run": "comparison-test", "prefix": "sample/demo/"})
    assert compare.main(["demo", "--report-dir", str(tmp_path), "--device", "cpu"]) == 0
    output = capsys.readouterr()
    assert "4096 bytes and about 3 requests." in output.err
    assert "Waiting 1 second before raw read." in output.err
    assert [line.split(" of ")[0] for line in output.err.splitlines() if line.startswith("Packed read")] == [
        "Packed read 0", "Packed read 33", "Packed read 68", "Packed read 100",
    ]
    (directory,) = tmp_path.glob("comparison-*")
    assert str(directory) in output.out and "2 files" in output.out and "sample/demo/" in output.out


def test_compare_metadata_prefetch_error_has_no_transport_details(steps, monkeypatch, capsys):
    from litdata.streaming.reader import PrepareChunksThread

    from examples.bridgedata import compare

    class Dataset(FixedOrderItems):
        def __iter__(self):
            thread = SimpleNamespace(
                _config=SimpleNamespace(_storage_options={}), _rank=0, _worker_env=SimpleNamespace(rank=0),
            )
            error = RuntimeError(" ".join(PRIVATE))
            PrepareChunksThread._report_crash(thread, error)
            raise error

        def reset(self):
            pass

    original_report_crash = PrepareChunksThread._report_crash
    monkeypatch.setattr(compare, "open_dataset", lambda *_, **__: Dataset([steps[0][1]]))
    assert compare.main(["demo", "--device", "cpu"]) == 1
    message = capsys.readouterr().err
    assert "packed chunk could not be prefetched" in message
    assert "Traceback" not in message and all(value not in message for value in PRIVATE)
    assert PrepareChunksThread._report_crash is original_report_crash


def test_compare_does_not_echo_an_invalid_litdata_cache_setting(steps, monkeypatch, capsys):
    from litdata.utilities.format import _resolve_max_cache_size

    from examples.bridgedata import compare

    class Dataset(FixedOrderItems):
        def __iter__(self):
            _resolve_max_cache_size(None)
            return super().__iter__()

        def reset(self):
            pass

    setting = PRIVATE[-1] + ".mb"
    monkeypatch.setenv("MAX_CACHE_SIZE", setting)
    monkeypatch.setattr(compare, "open_dataset", lambda *_, **__: Dataset([steps[0][1]]))
    assert compare.main(["demo", "--device", "cpu"]) == 1
    output = capsys.readouterr()
    assert setting not in output.err and "Check" in output.err


@pytest.mark.parametrize("workers", [0, 2], ids=["inline", "spawned"])
def test_comparison_command_trains_every_step_from_each_offline_source(s3, steps, tmp_path, workers):
    from streaming_transport import run_spawn_reader

    from b2_dataset_chunks.cli import main

    for paths, _ in steps:
        for path in paths:
            s3.put_object(Bucket="fixture-bucket", Key=f"source/{path.parent.name}/{path.name}", Body=path.read_bytes())
    repo = Path(__file__).resolve().parents[2]
    item = repo / "examples/bridgedata/item.py"
    assert main(["pack", "demo", "--from-prefix", "source/", "--group-by", "folder", "--workers", "1",
                 "--item-fn", f"{item}:build_item"]) == 0
    objects = {key: versions[0].body for key, versions in s3.objects.items()}
    run, log = run_spawn_reader(tmp_path, objects, """
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, sys.argv[1])
from examples.bridgedata import compare

if __name__ == "__main__":
    from fake_s3 import FakeS3
    from pytest import MonkeyPatch
    from b2_dataset_chunks import read_run_file, save_run, storage

    torch.set_num_threads(1)
    trained = []
    net_names = {}
    step = compare.optimizer_step

    class TinyNet(torch.nn.Module):
        def __init__(self, _words):
            super().__init__()
            self.head = torch.nn.Linear(7, 7)
            net_names[self] = len(net_names)

        def forward(self, _images, _owners, state, _ids):
            return self.head(state)

    def observe(model, optimizer, batch, normal, device, *, precision):
        trained.append((net_names[model], batch.state[:, 0].tolist(), batch.owners.tolist()))
        return step(model, optimizer, batch, normal, device, precision=precision)

    def publish(dataset, record, files, *, prefix=None):
        with MonkeyPatch.context() as patch:
            fake = FakeS3()
            patch.setattr(storage, "make_s3_client", lambda _: fake)
            receipt = save_run(dataset, record, files, prefix=prefix)
            for name, body in files.items():
                assert read_run_file(dataset, receipt["run"], name, prefix=prefix) == body
            return receipt

    compare.cloning.BehaviorCloningNet = TinyNet
    compare.optimizer_step = observe
    compare.save_run = publish
    status = compare.main(["demo", "--packed-workers", sys.argv[2], "--raw-workers", sys.argv[2], "--raw-threads", "2",
                           "--repeats", "1", "--cooldown", "0", "--batch-size", "2", "--device", "cpu", "--json"])
    Path("trained.json").write_text(json.dumps({"pid": os.getpid(), "batches": trained}))
    sys.exit(status)
""", str(repo), str(workers))
    assert run.returncode == 0, run.stderr
    trace = json.loads((tmp_path / "trained.json").read_text())
    for model in (1, 3):
        batches = [(values, owners) for identifier, values, owners in trace["batches"] if identifier == model]
        assert sorted(len(values) for values, _ in batches) == [1, 2]
        assert sorted(value for values, _ in batches for value in values) == [0, 1, 2]
        for values, owners in batches:
            assert all(values[owner] != 1 for owner in owners)
    result = json.loads(run.stdout)
    report = json.loads((Path(result["report_dir"]) / "comparison.json").read_text())
    assert report["read_order"] == ["packed", "raw"]
    assert all(report[source]["runs"][0]["items"] == 3 for source in report["read_order"])
    requests = [json.loads(line) for line in log.read_text().splitlines()]
    for prefix in ("source/", "sample/fixture/demo/v1/chunk-"):
        assert any(request["key"].startswith(prefix) and (request["pid"] != trace["pid"]) == bool(workers)
                   for request in requests)
