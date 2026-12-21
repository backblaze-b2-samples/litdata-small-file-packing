"""Run the GPU workload through litpack and retain only selected evidence."""

import json
import math
import re
import signal
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

API_DIR = Path(__file__).resolve().parents[2] / "services/api"
STAGES = ("download", "upload", "pack")
STAGE_FIELDS = ("seconds", "bytes", "objects", "steps", "bytes_per_s", "objects_per_s", "steps_per_s")
SHARD_FIELDS = ("name", "sha256", "bytes", "episodes", "steps", "cache")


def run(command, *args):
    result = subprocess.run(
        [sys.executable, "scripts/litpack.py", command, *args],
        check=False, cwd=API_DIR, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
    )
    if command == "gpu-prepare" and result.returncode == -signal.SIGALRM:
        raise SystemExit("GPU preparation exceeded the 3,600-second deadline")
    if result.returncode:
        raise SystemExit(f"litpack {command} failed (exit {result.returncode})")
    return result.stdout


def run_report(command, dataset, *args):
    output = run(command, "--dataset", dataset, *args)
    # litpack emits an indented JSON document after any library output.
    start = output.rfind("\n{\n")
    report = json.loads(output[start + 1:])
    if report["status"]["state"] != "succeeded":
        raise SystemExit(f"litpack {command} did not complete successfully")
    return report


def probe(scratch, *, tier=None):
    if tier is None:
        path = scratch / "probe.json"
        run("gpu-probe", "--report", str(path))
    else:
        path = scratch / "preparation.json"
        run("gpu-prepare", "--tier", str(tier), "--report", str(path))
    return json.loads(path.read_text(encoding="utf-8"))


def preparation(report):
    steps = report["steps"]
    shards = [{field: row[field] for field in SHARD_FIELDS} for row in report["shards"]]
    if (
        steps <= 0 or steps != report["source_steps"] or steps != report["packed_steps"]
        or steps != sum(row["steps"] for row in shards)
        or report["episodes"] != sum(row["episodes"] for row in shards)
        or any(row["cache"] != "fresh" or not re.fullmatch("[0-9a-f]{64}", row["sha256"]) for row in shards)
    ):
        raise ValueError("Preparation counts differ from the verified shards")
    stages = []
    for name in STAGES:
        source = report[name]
        fields = STAGE_FIELDS + (("decode_seconds", "decode_steps_per_s") if name == "download" else ())
        stage = {field: source[field] for field in fields}
        if stage["steps"] != steps or any(not math.isfinite(value) or value <= 0 for value in stage.values()):
            raise ValueError(f"Invalid GPU preparation measurements for {name}")
        stages.append({"name": name, **stage})
    return {
        "steps": steps, "episodes": report["episodes"], "shards": shards, "stages": stages,
        "actual_create_seconds": report["actual_create_seconds"],
        "versions": {name: report["versions"][name] for name in ("python", "torch", "litdata")},
    }


def tier_evidence(tier):
    fields = ("tier", "available", "shards", "steps", "episodes", "total_seconds")
    return {
        **{field: tier[field] for field in fields},
        "stage_bytes": {stage: tier["stage_bytes"][stage] for stage in STAGES},
        "stage_seconds": (
            {stage: tier["stage_seconds"][stage] for stage in STAGES}
            if tier["available"] else None
        ),
    }


def benchmark_evidence(report, steps):
    packed, raw = report["packed"], report["per_object"]
    if (
        not report["exactly_once"]["passed"]
        or packed["items"] != steps or raw["items"] != steps
        or packed["sha256"] != raw["sha256"] or not re.fullmatch("[0-9a-f]{64}", packed["sha256"])
        or packed["checksum_mismatches"] != 0 or raw["checksum_mismatches"] != 0
    ):
        raise SystemExit("Packed and per-file benchmark reads did not match")
    fields = ("items", "bytes", "requests", "seconds", "items_per_second", "checksum_mismatches")
    return {
        "steps": steps,
        "packed": {field: packed[field] for field in fields},
        "per_object": {field: raw[field] for field in fields},
        "matching_sha256": packed["sha256"],
    }


def training_evidence(report):
    if report["device"] != "cuda" or report.get("checkpoint_verified") is not True:
        raise SystemExit("CUDA training did not produce a verified checkpoint")
    fields = (
        "device", "steps", "training_epoch_seconds", "items_per_second", "gpu_utilization", "checkpoint_verified",
        "loss_first", "loss_last", "task", "selected_epoch",
        "held_out_mse", "baseline_mse", "held_out_mse_by_dimension", "baseline_mse_by_dimension",
        "held_out_gripper_accuracy", "baseline_gripper_accuracy",
    )
    for field in ("held_out_mse_by_dimension", "baseline_mse_by_dimension"):
        if len(report[field]) != 7 or any(not math.isfinite(value) for value in report[field]):
            raise ValueError("Expected seven finite action metrics")
    return {
        **{field: report[field] for field in fields},
        "epoch_seconds": report["training_epoch_seconds"],
        "items_per_s": report["items_per_second"],
    }


def verify_checkpoint(report, scratch):
    from app.config import settings
    from app.repo import b2_bulk
    from app.service import model, records

    run_id = report["run_id"]
    key = report["checkpoint_key"]
    if not records.valid_id(run_id) or key != records.report_prefix(run_id) + "checkpoint.pt":
        raise ValueError("Unexpected training checkpoint key")
    body = b2_bulk.get_bytes(key, max_bytes=settings.max_file_size)
    if not body or len(body) > settings.max_file_size:
        raise ValueError("Training checkpoint is missing or exceeds the read limit")
    path = scratch / "checkpoint.pt"
    path.write_bytes(body)
    _, config = model.load_checkpoint(str(path))
    if any(config.get(field) != report[field] for field in ("dataset_id", "version", "selected_epoch", "steps")):
        raise ValueError("Stored checkpoint does not match the selected training epoch")
    return True


def write_report(path, evidence):
    path.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def verify(report_dir):
    sys.path.insert(0, str(API_DIR))
    from app.config.cache import configure_torch_cache
    from app.service.gpu_preparation import PREPARATION_SECONDS

    configure_torch_cache()

    with TemporaryDirectory(prefix="litdata-gpu-") as working:
        scratch = Path(working)
        initial = probe(scratch)
        measured = preparation(initial)
        if len(measured["shards"]) != 1:
            raise SystemExit("GPU probing requires one verified whole shard")
        tiers = [tier_evidence(tier) for tier in initial["tiers"]]
        selected = initial["selected_tier"]
        write_report(report_dir / "projection.json", {
            **measured, "tiers": tiers, "selected_tier": selected,
            "preparation_budget_seconds": PREPARATION_SECONDS,
        })
        if selected is None:
            raise SystemExit("No GPU tier fits the preparation budget")

        expected = next(tier for tier in tiers if tier["tier"] == selected)
        prepared = probe(scratch, tier=selected)
        measured = preparation(prepared)
        steps = measured["steps"]
        if (
            prepared["tier"] != selected or steps != expected["steps"]
            or measured["episodes"] != expected["episodes"]
            or [shard["name"] for shard in measured["shards"]] != expected["shards"]
            or measured["actual_create_seconds"] > PREPARATION_SECONDS
        ):
            raise SystemExit("Prepared workload differs from the selected GPU tier or exceeded the deadline")
        dataset = prepared["dataset_id"]
        write_report(report_dir / "workload-preparation.json", {
            "tier": selected, **measured,
        })
        benchmark = run_report("benchmark", dataset, "--items", "all")
        write_report(report_dir / "benchmark.json", benchmark_evidence(benchmark, steps))
        training = run_report("train", dataset, "--full-epoch")
        training["checkpoint_verified"] = verify_checkpoint(training, scratch)
        write_report(report_dir / "training.json", training_evidence(training))


if __name__ == "__main__":
    try:
        verify(Path(sys.argv[1]))
    except (KeyError, OSError, TypeError, ValueError):
        raise SystemExit("Could not read or write GPU evidence using the expected report fields") from None
