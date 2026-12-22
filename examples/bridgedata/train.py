"""Train on a packed BridgeData version and publish its verified checkpoint."""

import argparse
import json
import re
from functools import partial
from hashlib import sha256
from pathlib import Path
from pickle import UnpicklingError
from tempfile import NamedTemporaryFile, mkdtemp

from b2_dataset_chunks import check_item, open_dataset, read_run_file, save_run

from . import training
from ._cli import emit
from .item import ITEM_TYPES
from .model import load_checkpoint

CHECKPOINT = "checkpoint.pt"
_FIELDS = {**ITEM_TYPES, "index": int, "checksum": str}
_PACK = "--group-by folder --item-fn examples/bridgedata/item.py:build_item"


def verify_checkpoint(receipt: dict, *, prefix: str | None, directory: Path) -> dict:
    """Safely load the verified checkpoint and check its training metadata."""
    name = receipt["checkpoint"]
    if name != CHECKPOINT:
        raise ValueError("The training receipt has an invalid checkpoint name.")
    body = read_run_file(receipt["dataset"], receipt["run"], name, prefix=prefix)
    with NamedTemporaryFile(dir=directory, suffix=".pt") as copy:
        copy.write(body)
        copy.flush()
        _, config = load_checkpoint(copy.name)
    if (config["dataset_id"], config["version"]) != (receipt["dataset"], receipt["version"]):
        raise ValueError("The stored checkpoint belongs to a different dataset or version.")
    if (config["batch_size"], config["split_seed"]) != (
        receipt["parameters"]["batch_size"], receipt["parameters"]["seed"],
    ):
        raise ValueError("The stored checkpoint parameters differ from the training receipt.")
    return config


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Use a positive integer.")
    return number


def _device(value: str) -> str:
    if not re.fullmatch(r"cpu|mps|cuda(?::[0-9]+)?", value):
        raise argparse.ArgumentTypeError("Use cpu, mps, cuda, or cuda:N.")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("dataset", help="Packed BridgeData dataset name.")
    parser.add_argument("version", nargs="?", help="Packed version (default: newest ready version).")
    parser.add_argument("--prefix", help="B2 root prefix. Overrides B2_SAMPLE_ROOT.")
    parser.add_argument("--report-dir", type=Path, default=Path("reports"), help="Local report and checkpoint directory (default: reports).")
    parser.add_argument("--batch-size", type=_positive, default=64, help="Training batch size (default: 64).")
    parser.add_argument("--seed", type=int, default=0, help="Random seed (default: 0).")
    parser.add_argument("--device", type=_device, help="Training device: cpu, mps, cuda, or cuda:N.")
    parser.add_argument("--json", action="store_true", help="Write the successful result as JSON.")
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument("--max-steps", type=_positive, default=200, help="Maximum optimizer steps (default: 200).")
    duration.add_argument("--full-epoch", action="store_true", help="Train for one full epoch.")
    return parser


def render_report(result: dict) -> str:
    """Render local training results as Markdown."""
    parameters = result["parameters"]
    mode = "One full fit epoch" if parameters["full_epoch"] else f"Step limit {parameters['max_steps']}"
    lines = [
        "# BridgeData behavior cloning", "",
        f"Dataset `{result['dataset_id']}`, version `{result['version']}`, contains {result['dataset_len']:,} packed steps.",
        f"{result['excluded_no_primary_view']:,} steps lacked camera 0 and were excluded from training and evaluation.",
        "", result["device_reason"], "",
        "## Episode splits", "", "| Split | Episodes | Eligible steps |", "| --- | ---: | ---: |",
    ]
    for split, label in zip(training.SPLITS, ("Fit", "Validation", "Held-out"), strict=True):
        counts = result["split_counts"][split]
        lines.append(f"| {label} | {counts['episodes']:,} | {counts['eligible_steps']:,} |")
    lines.extend([
        "", "## Training parameters", "",
        f"Batch size {parameters['batch_size']}, seed {parameters['seed']}, learning rate {parameters['lr']:g}.",
        f"{mode}. Completed {result['steps']} optimizer steps. Selected epoch {result['selected_epoch']} by validation loss.",
        "", "## Loss by optimizer step", "", "| Step | Standardized action MSE |", "| ---: | ---: |",
    ])
    lines.extend(f"| {step} | {loss:.6f} |" for step, loss in result["losses"])
    lines.extend([
        "", "## Held-out evaluation", "",
        "The baselines use the mean action and the majority gripper state from the fit split.",
        "These metrics describe this short demo run and are unsuitable for model benchmarking.", "",
        "| Metric | Model | Baseline |", "| --- | ---: | ---: |",
        f"| Action MSE | {result['held_out_mse']:.6f} | {result['baseline_mse']:.6f} |",
        f"| Gripper accuracy | {result['held_out_gripper_accuracy']:.6f} | {result['baseline_gripper_accuracy']:.6f} |",
    ])
    dimensions = zip(result["held_out_mse_by_dimension"], result["baseline_mse_by_dimension"], strict=True)
    lines.extend(f"| Action {i} MSE | {model:.6f} | {baseline:.6f} |"
                 for i, (model, baseline) in enumerate(dimensions, 1))
    return "\n".join(lines) + "\n"


def _train(args: argparse.Namespace, dataset) -> dict:
    emit(f"Training on version {dataset.packed_version} under prefix {dataset.packed_prefix!r}.", progress=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix="training-", dir=args.report_dir)).absolute()
    result = training.train(
        dataset, dataset_id=args.dataset, version=dataset.packed_version, workdir=directory,
        verify_item=partial(check_item, dataset),
        batch_size=args.batch_size, seed=args.seed, device=args.device, max_steps=args.max_steps,
        full_epoch=args.full_epoch, on_progress=partial(emit, progress=True),
    )
    checkpoint = result["checkpoint_path"]
    local = {**result, "checkpoint_path": checkpoint.name}
    (directory / "training.md").write_text(render_report(result), encoding="utf-8")
    (directory / "training.json").write_text(json.dumps(local, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    emit(f"Saved local training reports to {str(directory)!r}.", progress=True)
    record = {
        "kind": "training", "version": result["version"], "device": result["device"],
        "parameters": result["parameters"], "checkpoint": checkpoint.name,
        "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
    }
    receipt = save_run(args.dataset, record, {CHECKPOINT: checkpoint}, prefix=args.prefix)
    emit(f"Verifying the stored checkpoint under prefix {receipt['prefix']!r}.", progress=True)
    verify_checkpoint(receipt, prefix=args.prefix, directory=directory)
    return {
        **receipt, "report_dir": str(directory), "checkpoint_verified": True,
        "steps": result["steps"], "file_count": len(receipt["files"]), "file_bytes": checkpoint.stat().st_size,
    }


def main(argv: list[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
        if not -(2**63) <= args.seed < 2**64:
            raise ValueError("The seed is outside PyTorch's supported integer range.")
        dataset = open_dataset(args.dataset, args.version, prefix=args.prefix, shuffle=False, max_cache_size="512MB")
        # Inspect one item before starting the ordered training passes.
        first = dataset[0] if len(dataset) else {}
        if any(type(first.get(field)) is not kind for field, kind in _FIELDS.items()):
            raise ValueError(f"This version lacks BridgeData fields. Pack it with b2-dataset-chunks pack DATASET {_PACK}.")
        try:
            receipt = _train(args, dataset)
        except ValueError as error:
            emit(f"Error: {error}", progress=True)
            return 1
    except SystemExit as error:
        return int(error.code)
    except ValueError as error:
        emit(f"Error: {error}", progress=True)
        return 2
    except (RuntimeError, OSError, UnpicklingError, EOFError) as error:
        emit("Error: " + (" ".join(str(error).splitlines()) or "Training failed."), progress=True)
        return 1
    except KeyboardInterrupt:
        emit("Interrupted.", progress=True)
        return 130
    steps, count = receipt["steps"], receipt["file_count"]
    emit(json.dumps(receipt) if args.json else (
        f"Completed {steps:,} optimizer step{'s' if steps != 1 else ''}. "
        f"Stored {count:,} file{'s' if count != 1 else ''} ({receipt['file_bytes']:,} bytes) "
        f"under prefix {receipt['prefix']!r} and verified the checkpoint. Reports are in {receipt['report_dir']!r}."
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
