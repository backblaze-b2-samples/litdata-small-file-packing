"""Run the budgeted BridgeData GPU workload and save local evidence."""

import argparse
import json
import sys
from pathlib import Path

from b2_dataset_chunks import read_run_file
from examples.bridgedata._cli import emit
from examples.bridgedata.bridge_probe import run_probe, write_report
from examples.bridgedata.gpu_preparation import PREPARATION_SECONDS, require_gpu_prefix, run_command


def run_gpu_training(dataset: str, version: str, prefix: str, report_dir: Path) -> dict:
    from examples.bridgedata.train import verify_checkpoint

    result = json.loads(run_command([
        sys.executable, "-m", "examples.bridgedata.train", dataset, version,
        "--full-epoch", "--device", "cuda", "--prefix", prefix, "--report-dir", str(report_dir), "--json",
    ]))
    if result["device"] != "cuda" or result["checkpoint_verified"] is not True:
        raise ValueError("CUDA training did not produce a verified checkpoint.")
    stored = json.loads(read_run_file(dataset, result["run"], prefix=prefix))
    if (
        (stored["dataset"], stored["version"]) != (dataset, version)
        or any(stored.get(key) != result[key] for key in ("run", "checkpoint", "checkpoint_sha256", "parameters", "files"))
    ):
        raise ValueError("The stored training receipt differs from the completed run.")
    config = verify_checkpoint(stored, prefix=prefix, directory=report_dir)
    local_dir = Path(result["report_dir"]).resolve()
    if not local_dir.is_relative_to(report_dir.resolve()):
        raise ValueError("The local training report is outside the report directory.")
    local = json.loads((local_dir / "training.json").read_text(encoding="utf-8"))
    if (
        local["device"] != "cuda" or any(config[key] != local[key] for key in ("selected_epoch", "steps"))
        or not local["epoch_seconds"] or not config["instruction_vocabulary"]
    ):
        raise ValueError("The CUDA epoch or checkpoint differs from the training report.")
    utilization = local.get("gpu_utilization")
    if type(utilization) not in (float, int) or not 0 <= utilization <= 100:
        raise ValueError("The CUDA fit epoch has no valid GPU utilization sample from nvidia-smi.")
    return {
        "checkpoint_verified": True, "checkpoint_sha256": stored["checkpoint_sha256"], "run": stored["run"],
        "device": local["device"], "steps": local["steps"], "selected_epoch": local["selected_epoch"],
        "epoch_seconds": local["epoch_seconds"], "items_per_second": local["items_per_second"],
        "gpu_utilization": utilization, "report_dir": str(local_dir),
    }


def verify(report_dir: Path) -> None:
    prefix = require_gpu_prefix()
    report_dir = report_dir.resolve()
    initial = run_probe(report_dir / "probe.json", prefix=prefix)
    selected = initial["selected_tier"]
    write_report(report_dir / "projection.json", {
        "tiers": initial["tiers"], "selected_tier": selected, "preparation_budget_seconds": PREPARATION_SECONDS,
    })
    if selected is None:
        raise ValueError("No catalog tier fits the preparation budget.")
    expected = next(tier for tier in initial["tiers"] if tier["tier"] == selected)
    prepared = run_probe(report_dir / "workload-preparation.json", prefix=prefix, tier=selected)
    steps = prepared["steps"]
    if (
        prepared["b2_prefix"] != prefix or prepared["tier"] != selected
        or steps != expected["steps"] or prepared["packed_steps"] != steps
        or prepared["episodes"] != expected["episodes"]
        or [shard["name"] for shard in prepared["shards"]] != expected["shards"]
        or not 0 < prepared["actual_create_seconds"] <= PREPARATION_SECONDS
    ):
        raise ValueError("The prepared workload differs from the selected GPU tier or exceeded the deadline.")
    dataset, version = prepared["dataset_id"], prepared["version"]
    command = str(Path(sys.executable).with_name("b2-dataset-chunks"))
    benchmark = json.loads(run_command([
        command, "benchmark", dataset, version, "--workers", "2", "--prefix", prefix,
        "--report-dir", str(report_dir), "--json",
    ]))
    mode = benchmark["verification"]["mode"]
    if (
        any(benchmark[side]["items"] != steps for side in ("packed", "raw"))
        or mode not in {"raw_digest_match", "independent"}
        or (mode == "raw_digest_match" and benchmark["packed"]["sha256"] != benchmark["raw"]["sha256"])
    ):
        raise ValueError("The read comparison did not verify the complete prepared workload.")
    write_report(report_dir / "benchmark.json", benchmark)
    write_report(report_dir / "training-evidence.json", run_gpu_training(dataset, version, prefix, report_dir))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report_dir", type=Path)
    args = parser.parse_args()
    try:
        verify(args.report_dir)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        emit(f"Error: {error}", progress=True)
        return 1
    except KeyboardInterrupt:
        emit("Interrupted.", progress=True)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
