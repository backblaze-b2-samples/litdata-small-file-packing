"""Run the GPU workload through litpack and retain only selected evidence."""

import json
import math
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

API_DIR = Path(__file__).resolve().parents[2] / "services/api"
STAGES = ("download", "upload", "pack")
PREPARATION_SECONDS = 3600


def run(command, *args):
    result = subprocess.run(
        [sys.executable, "scripts/litpack.py", command, *args],
        check=False, cwd=API_DIR, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
    )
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


def probe(shards, scratch):
    path = scratch / "preparation.json"
    run("bridge-probe", "--shard-count", str(shards), "--report", str(path))
    return json.loads(path.read_text(encoding="utf-8"))


def preparation(report):
    steps = report["steps"]
    if steps <= 0:
        raise ValueError("missing probe steps")
    stages = []
    for name in STAGES:
        source = report[name]
        stage = {field: source[field] for field in ("seconds", "bytes", "objects")}
        if any(not math.isfinite(value) or value <= 0 for value in stage.values()):
            raise ValueError("invalid probe rates")
        stage.update(
            name=name, input_steps=steps, bytes_per_s=stage["bytes"] / stage["seconds"],
            steps_per_s=steps / stage["seconds"], objects_per_s=stage["objects"] / stage["seconds"],
        )
        stages.append(stage)
    return stages


def project(stages, catalog):
    tiers = []
    steps = size = 0
    for shard_count, shard in enumerate(catalog, start=1):
        steps += shard.steps
        size += shard.size_bytes
        seconds = {
            stage["name"]: max(steps / stage["steps_per_s"], size / stage["bytes_per_s"])
            for stage in stages
        }
        tiers.append({
            "shard_count": shard_count, "steps": steps, "bytes": size,
            "stage_seconds": seconds, "total_seconds": sum(seconds.values()),
        })
    return tiers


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
        "packed": {field: packed[field] for field in fields},
        "per_object": {field: raw[field] for field in fields},
        "matching_sha256": packed["sha256"],
    }


def training_evidence(report):
    if report["device"] != "cuda" or not report["checkpoint_key"]:
        raise SystemExit("CUDA training did not produce a checkpoint")
    fields = (
        "device", "steps", "training_epoch_seconds", "items_per_second", "gpu_utilization",
        "loss_first", "loss_last", "task", "selected_epoch",
        "held_out_mse", "baseline_mse", "held_out_mse_by_dimension", "baseline_mse_by_dimension",
        "held_out_gripper_accuracy", "baseline_gripper_accuracy",
    )
    return {field: report[field] for field in fields}


def write_report(path, evidence):
    path.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def verify(report_dir):
    sys.path.insert(0, str(API_DIR))
    from app.repo.bridge_shards import load_shard_catalog

    with TemporaryDirectory(prefix="litdata-gpu-") as working:
        scratch = Path(working)
        initial = probe(1, scratch)
        stages = preparation(initial)
        tiers = project(stages, load_shard_catalog())
        selected = max(
            (tier["shard_count"] for tier in tiers if tier["total_seconds"] <= PREPARATION_SECONDS), default=None,
        )
        write_report(report_dir / "projection.json", {
            "probe_steps": initial["steps"], "probe_episodes": initial["episodes"],
            "stages": stages, "tiers": tiers, "selected_tier": selected,
            "preparation_budget_seconds": PREPARATION_SECONDS,
        })
        if selected is None:
            raise SystemExit("No GPU tier fits the preparation budget")

        # The budgeted probe uses the same import and v1 pack job as the app.
        prepared = initial if selected == 1 else probe(selected, scratch)
        steps = prepared["steps"]
        if steps != prepared["source_steps"] or len(prepared["shards"]) != selected:
            raise SystemExit("Prepared steps differ from the selected shards")
        dataset = prepared["dataset_id"]
        write_report(report_dir / "workload-preparation.json", {
            "steps": steps, "episodes": prepared["episodes"], "stages": preparation(prepared),
            "versions": {key: prepared["versions"][key] for key in ("python", "torch", "litdata")},
        })
        benchmark = run_report("benchmark", dataset, "--items", "all")
        write_report(report_dir / "benchmark.json", benchmark_evidence(benchmark, steps))
        training = run_report("train", dataset, "--full-epoch")
        write_report(report_dir / "training.json", training_evidence(training))


if __name__ == "__main__":
    try:
        verify(Path(sys.argv[1]))
    except (KeyError, OSError, TypeError, ValueError):
        raise SystemExit("Could not read or write GPU evidence using the expected report fields") from None
