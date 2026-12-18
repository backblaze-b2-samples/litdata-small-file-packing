"""Run the GPU workload through litpack and retain only selected evidence."""

import json
import math
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

API_DIR = Path(__file__).resolve().parents[2] / "services/api"
STAGES = ("download", "upload", "pack")
TIERS = (25_000, 50_000, 100_000, 200_000)
PREPARATION_SECONDS = 3600


def run(command, *args):
    result = subprocess.run(
        [sys.executable, "scripts/litpack.py", command, *args],
        cwd=API_DIR, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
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


def probe(frames, scratch):
    path = scratch / "preparation.json"
    run("bridge-probe", "--frames", str(frames), "--report", str(path))
    return json.loads(path.read_text(encoding="utf-8"))


def preparation(report):
    frames = report["frames"]
    if frames <= 0:
        raise ValueError("missing probe frames")
    stages = []
    for name in STAGES:
        source = report[name]
        stage = {field: source[field] for field in ("seconds", "bytes", "objects")}
        if any(not math.isfinite(value) or value <= 0 for value in stage.values()):
            raise ValueError("invalid probe rates")
        stage.update(
            name=name, input_frames=frames, bytes_per_s=stage["bytes"] / stage["seconds"],
            frames_per_s=frames / stage["seconds"], objects_per_s=stage["objects"] / stage["seconds"],
        )
        stages.append(stage)
    return stages


def project(stages):
    tiers = []
    for frames in TIERS:
        # The probe supplies the observed size per source JPEG. Use that
        # estimate for the input budget and consider both rates at each stage.
        bytes_estimate = math.ceil(frames * stages[0]["bytes"] / stages[0]["input_frames"])
        seconds = {
            stage["name"]: max(frames / stage["frames_per_s"], bytes_estimate / stage["bytes_per_s"])
            for stage in stages
        }
        tiers.append({
            "tier": frames, "frames": frames, "bytes": bytes_estimate,
            "stage_seconds": seconds, "total_seconds": sum(seconds.values()),
        })
    return tiers


def benchmark_evidence(report, frames):
    packed, raw = report["packed"], report["per_object"]
    if (
        not report["exactly_once"]["passed"]
        or packed["items"] != frames or raw["items"] != frames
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
        "loss_first", "loss_last", "held_out_accuracy", "train_samples", "held_out_samples",
    )
    return {field: report[field] for field in fields}


def write_report(path, evidence):
    path.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def verify(report_dir):
    with TemporaryDirectory(prefix="litdata-gpu-") as working:
        scratch = Path(working)
        initial = probe(500, scratch)
        stages = preparation(initial)
        tiers = project(stages)
        selected = max((tier["tier"] for tier in tiers if tier["total_seconds"] <= PREPARATION_SECONDS), default=None)
        write_report(report_dir / "projection.json", {
            "probe_frames": initial["frames"], "probe_episodes": initial["episodes"],
            "stages": stages, "tiers": tiers, "selected_tier": selected,
            "preparation_budget_seconds": PREPARATION_SECONDS,
        })
        if selected is None:
            raise SystemExit("No GPU tier fits the preparation budget")

        # The budgeted probe uses the same import and v1 pack job as the app.
        prepared = probe(selected, scratch)
        frames = prepared["frames"]
        if not 0 < frames <= selected:
            raise SystemExit("Prepared frame count is outside the selected tier")
        # litpack stamps the dataset name and report date with the same start time.
        dataset = datetime.fromisoformat(prepared["date"]).strftime("bridge-probe-%Y%m%d-%H%M%S-%f")
        write_report(report_dir / "workload-preparation.json", {
            "frames": frames, "episodes": prepared["episodes"], "stages": preparation(prepared),
            "versions": {key: prepared["versions"][key] for key in ("python", "torch", "litdata")},
        })
        benchmark = run_report("benchmark", dataset, "--items", "all")
        write_report(report_dir / "benchmark.json", benchmark_evidence(benchmark, frames))
        training = run_report("train", dataset, "--full-epoch")
        write_report(report_dir / "training.json", training_evidence(training))


if __name__ == "__main__":
    try:
        verify(Path(sys.argv[1]))
    except (KeyError, OSError, TypeError, ValueError):
        raise SystemExit("Could not read or write GPU evidence using the expected report fields") from None
