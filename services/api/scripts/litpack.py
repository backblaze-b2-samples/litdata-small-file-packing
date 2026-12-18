"""litpack: run the sample's workflow from a terminal on any host (laptop, GPU VM, CI).

A thin wrapper over the same service layer the API uses; it has no logic of its
own. Each command queues the job exactly as the UI would, waits for it, and
prints JSON. Results land in the same bucket, so a run started here shows up
in the web UI and vice versa.

    cd services/api
    .venv/bin/python scripts/litpack.py generate --dataset fleet-a --items 2000
    .venv/bin/python scripts/litpack.py inspect --dataset fleet-a --version 1 --position 42
    .venv/bin/python scripts/litpack.py train --dataset fleet-a --version 1 --max-steps 200
    .venv/bin/python scripts/litpack.py benchmark --dataset fleet-a --version 1 --items 2000
    .venv/bin/python scripts/litpack.py optimize --dataset fleet-a --chunk-bytes 64MB
"""

from __future__ import annotations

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

API_ROOT = Path(__file__).resolve().parents[1]
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))

from dotenv import load_dotenv  # noqa: E402


def emit(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload, indent=2, default=str) + "\n")


def _fail_if_failed(status) -> int:
    if status.state == "failed":
        sys.stderr.write(f"job failed: {status.message}\n")
        return 1
    return 0


def cmd_generate(a: argparse.Namespace) -> int:
    from app.service import datasets, jobs
    from app.types.datasets import DatasetCreate

    created = datasets.create_dataset(
        DatasetCreate(
            name=a.dataset, description=a.description, item_count=a.items or 2000, robots=a.robots,
            sessions_per_robot=a.sessions, seed=a.seed, chunk_bytes=a.chunk_bytes, optimize_workers=a.num_workers or 2,
        )
    )
    jobs.drain()
    final = datasets.get_dataset(created.dataset_id)
    emit(final.model_dump(mode="json"))
    return _fail_if_failed(final.status)


def cmd_optimize(a: argparse.Namespace) -> int:
    from app.service import datasets, jobs
    from app.types.datasets import VersionCreate

    ver = datasets.create_version(a.dataset, VersionCreate(chunk_bytes=a.chunk_bytes, optimize_workers=a.num_workers or 2))
    jobs.drain()
    final = datasets.get_dataset(a.dataset)
    emit(next(v.model_dump(mode="json") for v in final.versions if v.version == ver.version))
    return _fail_if_failed(final.status)


def cmd_inspect(a: argparse.Namespace) -> int:
    from app.service import explorer

    item = explorer.get_item(a.dataset, a.version, a.position).model_dump(mode="json")
    # Chunks store items in packing order, so the position can hold another item index.
    sys.stderr.write(f"position {item['position']} -> item {item['index']}\n")
    item["frame_png_base64"] = f"<{len(item['frame_png_base64'])} base64 chars>"
    item["lidar_xy"] = f"<{len(item['lidar_xy'])} points>"
    emit(item)
    return 0 if item["checksum_ok"] else 1


def _run(a: argparse.Namespace, kind: str) -> int:
    from app.repo import b2_bulk
    from app.service import jobs, records, runs
    from app.types.runs import RunCreate

    body = {"dataset_id": a.dataset, "version": a.version, "kind": kind, "full_epoch": a.full_epoch}
    for field, value in (
        ("batch_size", a.batch_size), ("num_workers", a.num_workers), ("max_steps", a.max_steps),
        ("per_object_concurrency", a.concurrency),
    ):
        if value is not None:
            body[field] = value
    if a.items is not None:
        body["benchmark_items"] = str(a.items)
    summary = runs.create_run(RunCreate(**body))
    jobs.drain()
    report = runs.get_run(summary.run_id).model_dump(mode="json")
    report["loss"] = f"<{len(report['loss'])} points>"
    emit(report)
    if not a.report:
        b2_bulk.delete_prefix(records.report_prefix(summary.run_id))
    return 1 if report["status"]["state"] == "failed" else 0


def _stage_report(stage) -> dict:
    return {
        "seconds": stage.seconds,
        "bytes": stage.bytes,
        "objects": stage.objects,
        "mb_per_s": stage.bytes / stage.seconds / 1_000_000,
        "objects_per_s": stage.objects / stage.seconds,
    }


def _host() -> dict:
    system = platform.system()
    model = platform.machine()
    os_version = platform.release()
    if system == "Darwin":
        os_version = platform.mac_ver()[0] or os_version
        with suppress(OSError, subprocess.SubprocessError):
            model = subprocess.check_output(["sysctl", "-n", "hw.model"], text=True, timeout=5).strip()
    return {"os": system, "model": model, "os_version": os_version, "python": platform.python_version()}


def cmd_bridge_probe(a: argparse.Namespace) -> int:
    scope = os.environ.get("SAMPLE_ROOT_PREFIX", "")
    if scope != os.environ.get("ALLOWED_KEY_PREFIX") or not re.fullmatch(r"(?:[A-Za-z0-9][A-Za-z0-9._-]*/)+", scope):
        sys.stderr.write("bridge-probe requires equal, nonempty, slash-terminated SAMPLE_ROOT_PREFIX and ALLOWED_KEY_PREFIX\n")
        return 1

    from app.config import settings
    from app.service import datasets
    from app.service.bridge_import import BridgeImport
    from app.types.bridgedata import DEFAULT_SELECTION, MAX_FRAMES
    from app.types.datasets import DatasetCreate

    if scope != settings.sample_root or scope != settings.allowed_key_prefix:
        sys.stderr.write("bridge-probe prefix does not match the active B2 configuration\n")
        return 1
    if not 1 <= a.frames <= MAX_FRAMES:
        sys.stderr.write("bridge-probe requires a frame budget between 1 and 200,000\n")
        return 1
    started = datetime.now(UTC)
    try:
        record, job = datasets.queue_bridge_dataset(
            DatasetCreate(name=started.strftime("bridge-probe-%Y%m%d-%H%M%S-%f"), source="bridgedata"),
            BridgeImport(frame_budget=a.frames),
        )
        result = job.result()
        if result is None:
            return _fail_if_failed(datasets.get_dataset(record.dataset_id).status) or 1
    except (datasets.DatasetError, RuntimeError) as error:
        sys.stderr.write(f"bridge-probe failed: {error}\n")
        return 1
    payload = {
        "host": _host(),
        "date": started.isoformat(),
        "versions": {"litdata": version("litdata"), "torch": version("torch"), "python": platform.python_version()},
        "default_subset": str(DEFAULT_SELECTION),
        "frames": result.inventory.frame_count,
        "episodes": len(result.inventory.episodes),
        "download": _stage_report(result.download),
        "upload": _stage_report(result.upload),
        "pack": {**_stage_report(result.pack), "input_frames": result.inventory.frame_count},
        "b2_prefix": scope,
    }
    a.report.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="litpack", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--dataset", required=True, help="dataset name (generate) or ID")
    common.add_argument("--version", type=int, default=1)
    common.add_argument("--items", type=int, choices=[500, 2000, 10000, 50000], help="generate: item count; benchmark: items to read")
    common.add_argument("--chunk-bytes", choices=["4MB", "16MB", "64MB"], default="16MB")
    common.add_argument("--num-workers", type=int, choices=[0, 1, 2, 4], help="optimize workers or DataLoader workers")
    common.add_argument("--batch-size", type=int, choices=[32, 64, 128])
    common.add_argument("--max-steps", type=int, choices=[50, 200, 1000])
    common.add_argument("--concurrency", type=int, choices=[8, 32, 64], help="benchmark: parallel per-object GETs")
    common.add_argument("--full-epoch", action="store_true", help="train exactly one epoch (exactly-once check)")
    common.add_argument("--report", action=argparse.BooleanOptionalAction, default=True,
                        help="keep the run report in B2 (--no-report deletes it after printing)")
    gen = sub.add_parser("generate", parents=[common], help="generate synthetic raw files and pack v1")
    gen.add_argument("--description", default="")
    gen.add_argument("--robots", type=int, choices=[1, 2, 4, 8], default=2)
    gen.add_argument("--sessions", type=int, choices=[1, 2, 4], default=2)
    gen.add_argument("--seed", type=int, default=7)
    sub.add_parser("optimize", parents=[common], help="pack a new version from the raw files in B2")
    ins = sub.add_parser("inspect", parents=[common], help="read the item at one position through StreamingDataset")
    ins.add_argument("--position", "--index", dest="position", type=int, required=True,
                     help="LitData position in packing order (0 to items - 1); the output reports the stored item index too")
    sub.add_parser("train", parents=[common], help="stream batches into the model (CUDA, MPS or CPU)")
    sub.add_parser("benchmark", parents=[common], help="packed epoch vs one GET per raw file")
    probe = sub.add_parser("bridge-probe", help="download whole BridgeData episodes, upload and pack them")
    probe.add_argument("--frames", type=int, required=True, help="maximum number of frames")
    probe.add_argument("--report", type=Path, required=True, help="local JSON report path")
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    if a.command != "bridge-probe":
        load_dotenv(API_ROOT.parents[1] / ".env")
    handlers = {
        "bridge-probe": cmd_bridge_probe,
        "generate": cmd_generate,
        "optimize": cmd_optimize,
        "inspect": cmd_inspect,
        "train": lambda ns: _run(ns, "train"),
        "benchmark": lambda ns: _run(ns, "benchmark"),
    }
    return handlers[a.command](a)


if __name__ == "__main__":
    raise SystemExit(main())
