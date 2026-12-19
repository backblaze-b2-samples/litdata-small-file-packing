"""litpack: run the sample's workflow from a terminal on any host (laptop, GPU VM, CI).

A thin wrapper over the same service layer the API uses; it has no logic of its
own for B2 jobs. Results land in the same bucket and appear in the web UI.
The shard example commands work without B2.

    cd services/api
    .venv/bin/python scripts/litpack.py import-bridge --dataset bridge-demo
    .venv/bin/python scripts/litpack.py inspect --dataset bridge-demo --version 1 --position 42
    .venv/bin/python scripts/litpack.py train --dataset bridge-demo --version 1 --max-steps 200
    .venv/bin/python scripts/litpack.py benchmark --dataset bridge-demo --version 1 --items 2000
    .venv/bin/python scripts/litpack.py optimize --dataset bridge-demo --chunk-bytes 64MB
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
from pathlib import Path

API_ROOT = Path(__file__).resolve().parents[1]
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))

from dotenv import load_dotenv  # noqa: E402

from app.types.bridgedata import GPU_TIERS  # noqa: E402


def emit(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload, indent=2, default=str) + "\n")


def _fail_if_failed(status) -> int:
    if status.state == "failed":
        sys.stderr.write(f"job failed: {status.message}\n")
        return 1
    return 0


def cmd_shard(a: argparse.Namespace) -> int:
    from app.repo import bridgedata
    from app.repo.bridge_shards import verify_shard
    from app.repo.rlds import RldsFormatError, iter_shard
    from app.types.bridgedata import CAMERA_SLOTS

    try:
        catalog = bridgedata.load_shard_catalog()
        path = getattr(a, "path", None)
        if path is None:
            row = a.row if a.row is not None else 1
            if not 1 <= row <= len(catalog):
                raise bridgedata.BridgeDataError("Shard row must identify a row in the catalog")
            pin = catalog[row - 1]
            path = bridgedata.CACHE_DIR / f"{pin.sha256}.tfrecord"
        else:
            pin = next((entry for entry in catalog if path.name in (entry.name, f"{entry.sha256}.tfrecord")), None)
            if pin is None:
                raise bridgedata.BridgeDataError("Shard filename does not match a catalog entry")
        if a.command == "fetch-shard":
            sys.stdout.write(f"{bridgedata.download_shard(pin)}\n")
            return 0

        verify_shard(path, pin)
        episodes = steps = 0
        instructions: dict[str, None] = {}
        views = dict.fromkeys(CAMERA_SLOTS, 0)
        sample = None
        for episode in iter_shard(path, include_file_path=False):
            episodes += 1
            for step in episode.steps:
                steps += 1
                for slot in bridgedata.source_cameras(step):
                    views[slot] += 1
                if step.instruction and len(instructions) < 5:
                    instructions[step.instruction] = None
                if sample is None:
                    sample = {"record": episode.record_ordinal, "step": step.index, "state": step.state, "action": step.action}
        if (episodes, steps) != (pin.episodes, pin.steps):
            raise bridgedata.BridgeDataError("Shard episode or step count differs from the catalog")
        emit({
            "shard": pin.name, "episodes": episodes, "steps": steps,
            "instructions": list(instructions), "camera_views": views,
            "placeholder_views_omitted": steps * len(views) - sum(views.values()), "sample_step": sample,
        })
    except (bridgedata.BridgeDataError, RldsFormatError, OSError) as error:
        sys.stderr.write(f"{a.command} failed: {error}\n")
        return 1
    return 0


def cmd_import_bridge(a: argparse.Namespace) -> int:
    from app.service import datasets, jobs
    from app.types.datasets import DatasetCreate

    created = datasets.create_dataset(
        DatasetCreate(
            name=a.dataset, description=a.description, source="bridgedata",
            chunk_bytes=a.chunk_bytes, optimize_workers=a.num_workers or 2,
            **({} if a.shard_count is None else {"shard_count": a.shard_count}),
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
    for camera in item["cameras"]:
        camera["frame_png_base64"] = f"<{len(camera['frame_png_base64'])} base64 chars>"
    emit(item)
    return 0 if item["checksum_ok"] else 1


def _run(a: argparse.Namespace, kind: str) -> int:
    from app.repo import b2_bulk
    from app.service import jobs, records, runs
    from app.types.runs import RunCreate

    body = {"dataset_id": a.dataset, "version": a.version, "kind": kind}
    options = {"batch_size": a.batch_size}
    if kind == "train":
        options.update(full_epoch=a.full_epoch, max_steps=a.max_steps)
    else:
        options.update(num_workers=a.num_workers, per_object_concurrency=a.concurrency, benchmark_items=a.items)
    for field, value in options.items():
        if value is not None:
            body[field] = value
    summary = runs.create_run(RunCreate(**body))
    jobs.drain()
    report = runs.get_run(summary.run_id).model_dump(mode="json")
    # Keep the complete per-epoch curves and summarize the per-step loss series.
    report["loss"] = f"<{len(report['loss'])} points>"
    emit(report)
    if not a.report:
        b2_bulk.delete_prefix(records.report_prefix(summary.run_id))
    return 1 if report["status"]["state"] == "failed" else 0


def cmd_bridge_probe(a: argparse.Namespace) -> int:
    from app.service.bridge_probe import run_probe

    try:
        options = {} if a.shard_count is None else {"shard_count": a.shard_count}
        run_probe(a.report, **options)
    except Exception as error:
        sys.stderr.write(f"bridge-probe failed: {error}\n")
        return 1
    return 0


def cmd_gpu_preparation(a: argparse.Namespace) -> int:
    from app.service.gpu_preparation import PREPARATION_SECONDS

    tier = getattr(a, "tier", None)
    handler = None
    if tier is not None:
        # A CLI worker can be blocked on storage or serialization. A process
        # alarm enforces the deadline even when its threads cannot unwind.
        handler = signal.signal(signal.SIGALRM, signal.SIG_DFL)
        signal.setitimer(signal.ITIMER_REAL, PREPARATION_SECONDS)
    try:
        from app.service.bridge_probe import run_gpu_probe

        run_gpu_probe(a.report, tier=tier)
    except Exception as error:
        sys.stderr.write(f"{a.command} failed: {error}\n")
        return 1
    finally:
        if handler is not None:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, handler)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="litpack", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    fetch = sub.add_parser("fetch-shard", help="cache and verify one pinned BridgeData V2 RLDS train shard")
    fetch.add_argument("--row", type=int, default=1, help="one-based catalog row (default: 1)")
    local = sub.add_parser("inspect-shard", help="inspect one verified local RLDS shard without B2")
    target = local.add_mutually_exclusive_group()
    target.add_argument("path", nargs="?", type=Path, help="local shard with its release or cache filename")
    target.add_argument("--row", type=int, help="one-based cached catalog row (default: 1)")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--dataset", required=True, help="dataset name or ID")
    versioned = argparse.ArgumentParser(add_help=False, parents=[common])
    versioned.add_argument("--version", type=int, default=1)
    pack = argparse.ArgumentParser(add_help=False, parents=[common])
    pack.add_argument("--chunk-bytes", choices=["4MB", "16MB", "64MB"], default="16MB")
    pack.add_argument("--num-workers", type=int, choices=[1, 2, 4], help="packing workers")
    run = argparse.ArgumentParser(add_help=False, parents=[versioned])
    run.add_argument("--batch-size", type=int, choices=[32, 64, 128])
    run.add_argument("--report", action=argparse.BooleanOptionalAction, default=True,
                     help="keep the run report in B2 (--no-report deletes it after printing)")
    importer = sub.add_parser("import-bridge", parents=[pack], help="import the default BridgeData V2 RLDS shards and pack v1")
    importer.add_argument("--description", default="")
    importer.add_argument("--shard-count", type=int, help="number of leading shards (default: three)")
    sub.add_parser("optimize", parents=[pack], help="pack a new version from the raw RLDS step objects in B2")
    ins = sub.add_parser("inspect", parents=[versioned], help="read the item at one position through StreamingDataset")
    ins.add_argument("--position", "--index", dest="position", type=int, required=True,
                     help="LitData position in packing order (0 to items - 1); the output reports the stored item index too")
    train = sub.add_parser("train", parents=[run], help="learn robot actions and compare with baselines on held-out episodes")
    train.add_argument("--max-steps", type=int, choices=[50, 200, 1000])
    train.add_argument("--full-epoch", action="store_true", help="train for one complete pass over eligible fit steps")
    bench = sub.add_parser("benchmark", parents=[run], help="packed epoch vs one GET per raw JPEG and step JSON")
    bench.add_argument("--items", choices=["500", "2000", "all"], help="items to read")
    bench.add_argument("--num-workers", type=int, choices=[0, 2, 4], help="DataLoader workers")
    bench.add_argument("--concurrency", type=int, choices=[8, 32, 64], help="parallel per-object GETs")
    probe = sub.add_parser("bridge-probe", help="verify the queued BridgeData V2 RLDS import")
    probe.add_argument("--shard-count", type=int, help="number of leading shards (default: three)")
    probe.add_argument("--report", type=Path, required=True, help="local JSON report path")
    gpu_report = argparse.ArgumentParser(add_help=False)
    gpu_report.add_argument("--report", type=Path, required=True, help="local JSON report path")
    sub.add_parser("gpu-probe", parents=[gpu_report], help="measure one fresh RLDS shard and project GPU step tiers")
    prepare = sub.add_parser("gpu-prepare", parents=[gpu_report], help="prepare a GPU step tier within 3,600 seconds")
    prepare.add_argument("--tier", type=int, choices=GPU_TIERS, required=True)
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    if a.command in ("fetch-shard", "inspect-shard"):
        return cmd_shard(a)
    if a.command not in ("bridge-probe", "gpu-probe", "gpu-prepare"):
        load_dotenv(API_ROOT.parents[1] / ".env")

    from app.config.cache import configure_torch_cache

    configure_torch_cache()
    handlers = {
        "bridge-probe": cmd_bridge_probe,
        "gpu-probe": cmd_gpu_preparation,
        "gpu-prepare": cmd_gpu_preparation,
        "import-bridge": cmd_import_bridge,
        "optimize": cmd_optimize,
        "inspect": cmd_inspect,
        "train": lambda ns: _run(ns, "train"),
        "benchmark": lambda ns: _run(ns, "benchmark"),
    }
    return handlers[a.command](a)


if __name__ == "__main__":
    raise SystemExit(main())
