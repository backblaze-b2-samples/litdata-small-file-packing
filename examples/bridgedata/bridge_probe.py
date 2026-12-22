"""Measure the BridgeData preparation phases on a local or GPU host."""

import argparse
import json
import os
import platform
import re
import subprocess
import sys
from contextlib import suppress
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from uuid import uuid4

from . import catalog
from ._cli import emit
from .gpu_preparation import (
    GPU_TIERS,
    PREPARATION_SECONDS,
    REPO_ROOT,
    project_gpu_tiers,
    require_gpu_prefix,
    run_command,
    tier_prefix,
)


def write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _measurement(start: float, size: int, objects: int, steps: int) -> dict:
    seconds = monotonic() - start
    return {
        "seconds": seconds, "bytes": size, "objects": objects, "steps": steps,
        "steps_per_s": steps / seconds, "bytes_per_s": size / seconds,
        "objects_per_s": objects / seconds,
    }


def _host() -> dict:
    system, machine = platform.system(), platform.machine()
    model = platform.processor() or machine
    if system == "Darwin":
        with suppress(OSError, subprocess.SubprocessError):
            model = subprocess.check_output(
                ["sysctl", "-n", "hw.model"], text=True, stderr=subprocess.DEVNULL, timeout=5,
            ).strip() or model
    return {"model": model, "os": system, "os_version": platform.mac_ver()[0] or platform.release(),
            "machine": machine, "cpu_count": os.cpu_count()}


def run_probe(report_path: Path, *, prefix: str, tier: int | None = None) -> dict:
    """Prepare one fresh shard, or the shortest catalog prefix for a selected tier."""
    if not re.fullmatch(r"(?:[A-Za-z0-9][A-Za-z0-9._-]*/)+", prefix):
        raise ValueError("Set an explicit slash-terminated B2_SAMPLE_ROOT for the probe.")
    if tier is not None and prefix != require_gpu_prefix():
        raise ValueError("Tier preparation requires the exact GPU root set in B2_SAMPLE_ROOT.")
    pins = catalog.load_shard_catalog()
    if tier is not None and tier not in GPU_TIERS:
        raise ValueError("Unknown GPU preparation tier.")
    shards = tier_prefix(pins, tier) if tier is not None else pins[:1]
    steps = sum(shard.steps for shard in shards)
    if not shards or (tier is not None and steps < tier):
        raise ValueError("The pinned shard catalog does not cover the requested workload.")
    source_bytes = sum(shard.size_bytes for shard in shards)
    dataset = f"bridge-probe-{uuid4().hex}"
    receipt = {
        "dataset_id": dataset, "b2_prefix": prefix, "tier": tier, "source_steps": steps,
        "episodes": sum(shard.episodes for shard in shards),
        "shards": [{"name": pin.name, "bytes": pin.size_bytes, "sha256": pin.sha256,
                    "episodes": pin.episodes, "steps": pin.steps} for pin in shards],
        "date": datetime.now(UTC).isoformat(),
        "host": _host(),
        "versions": {"python": platform.python_version(), "torch": version("torch"), "litdata": version("litdata")},
    }
    write_report(report_path, receipt)
    started = monotonic()
    deadline = started + PREPARATION_SECONDS
    cli = str(Path(sys.executable).with_name("b2-dataset-chunks"))
    try:
        with TemporaryDirectory(prefix="bridge-preparation-") as scratch:
            root = Path(scratch)
            prepared = root / "steps"
            selection = ["--shards", str(len(shards)), "--cache-dir", str(root / "shards")]
            stage = monotonic()
            run_command([sys.executable, "-m", "examples.bridgedata.fetch", *selection], deadline)
            receipt["download"] = _measurement(stage, source_bytes, len(shards), steps)
            for shard in receipt["shards"]:
                shard["cache"] = "fresh"
            write_report(report_path, receipt)
            stage = monotonic()
            run_command([sys.executable, "-m", "examples.bridgedata.prepare",
                         "--output-dir", str(prepared), *selection], deadline)
            receipt["decode"] = _measurement(stage, source_bytes, steps, steps)
            write_report(report_path, receipt)
            stage = monotonic()
            upload = json.loads(run_command([cli, "upload", dataset, str(prepared), "--prefix", prefix, "--json"], deadline))
            receipt["upload"] = _measurement(stage, upload["bytes"], upload["count"], steps)
            write_report(report_path, receipt)
            stage = monotonic()
            item_fn = REPO_ROOT / "examples/bridgedata/item.py"
            packed = json.loads(run_command([
                cli, "pack", dataset, "--prefix", prefix, "--group-by", "folder",
                "--item-fn", f"{item_fn}:build_item", "--json",
            ], deadline))
            receipt["pack"] = _measurement(stage, packed["packed_bytes"], packed["chunks"] + 1, steps)
            if packed["items"] != steps:
                raise RuntimeError("Packed item count differs from the pinned source steps.")
            if monotonic() > deadline:
                raise RuntimeError("GPU preparation exceeded its deadline.")
            receipt.update(steps=steps, packed_steps=packed["items"], version=packed["version"],
                           actual_create_seconds=monotonic() - started)
            if tier is None:
                receipt["tiers"], receipt["selected_tier"] = project_gpu_tiers(pins, receipt)
    except (Exception, KeyboardInterrupt) as error:
        receipt["error"] = str(error) or "Interrupted."
        raise
    finally:
        write_report(report_path, receipt)
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path, help="Write the JSON probe report to this file.")
    parser.add_argument("--tier", type=int, choices=GPU_TIERS, help="Measure the preparation workload for this GPU tier.")
    parser.add_argument("--prefix", default=os.getenv("B2_SAMPLE_ROOT", ""), help="B2 root prefix. Overrides B2_SAMPLE_ROOT.")
    args = parser.parse_args(argv)
    try:
        run_probe(args.report, prefix=args.prefix, tier=args.tier)
    except ValueError as error:
        emit(f"Error: {error}", progress=True)
        return 2
    except (OSError, RuntimeError) as error:
        emit(f"Error: {error}", progress=True)
        return 1
    except KeyboardInterrupt:
        emit("Interrupted.", progress=True)
        return 130
    emit(f"Saved preparation evidence to {str(args.report)!r}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
