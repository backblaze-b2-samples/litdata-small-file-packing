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
from .catalog import BridgeDataError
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


def _nonnegative(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("Use zero or a positive integer.")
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
    parser.add_argument(
        "--workers", type=_nonnegative, default=training.DEFAULT_WORKERS,
        help="Maximum loader workers (default: %(default)s). Use 0 to decode in the training process.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed (default: 0).")
    parser.add_argument("--device", type=_device, help="Training device: cpu, mps, cuda, or cuda:N.")
    parser.add_argument("--json", action="store_true", help="Write the successful result as JSON.")
    parser.add_argument("--epochs", type=_positive, default=training.DEFAULT_EPOCHS, help="Maximum fit epochs (default: %(default)s).")
    parser.add_argument("--max-steps", type=_positive, help="Optional cap on total optimizer steps.")
    return parser


def render_report(result: dict) -> str:
    """Render local training results as Markdown."""
    parameters = result["parameters"]
    mode = f"Epoch limit {parameters['epochs']:,}"
    if parameters["max_steps"] is not None:
        mode += f", step limit {parameters['max_steps']:,}"
    selected = result["selected_epoch"]
    height, width = result["image_size"]
    model_mse, baseline_mse = result["held_out_mse"], result["baseline_mse"]
    comparison = "the same as" if model_mse == baseline_mse else "below" if model_mse < baseline_mse else "above"
    lines = [
        "# BridgeData V2 behavior cloning", "",
        f"ResNet-18 (`{result['architecture']}`) predicts robot actions from all available camera images, "
        "the arm state, and a text instruction. "
        f"It streamed {result['dataset_len']:,} packed steps from Backblaze B2 using LitData "
        f"(dataset `{result['dataset_id']}`, version `{result['version']}`).",
        "", "## Result summary", "",
        f"{mode}. Completed {result['steps']:,} optimizer steps. Selected epoch {selected} by lowest validation loss.",
        f"The overall held-out action MSE (mean squared error) was {comparison} the mean-action baseline.",
        f"Image size {width} x {height} px, training precision {result['precision']}.",
        f"Batch size {parameters['batch_size']}, seed {parameters['seed']}, learning rate {parameters['lr']:g}. "
        f"Loader workers {parameters['workers']}. "
        f"{result['device_reason']}",
        "", "## Loss by epoch", "",
        "Training and validation losses measure mean squared error (MSE) on standardized actions.", "",
        "| Epoch | Mean training loss | Validation loss |", "| --- | ---: | ---: |",
    ]
    for fit, validation in zip(result["train_loss_curve"], result["validation_loss_curve"], strict=True):
        epoch = fit["epoch"]
        mark = " (selected)" if epoch == selected else ""
        lines.append(f"| {epoch}{mark} | {fit['loss']:.6f} | {validation['loss']:.6f} |")
    lines += [
        "",
        "## Episode splits", "", "| Split | Episodes | Eligible steps |", "| --- | ---: | ---: |",
    ]
    for split, label in zip(training.SPLITS, ("Fit", "Validation", "Held-out"), strict=True):
        counts = result["split_counts"][split]
        lines.append(f"| {label} | {counts['episodes']:,} | {counts['eligible_steps']:,} |")
    lines.extend([
        "", f"{result['excluded_no_camera']:,} steps lacked camera images and were excluded from training and evaluation.",
        "", "## Held-out evaluation", "",
        "The selected checkpoint was evaluated on separate episodes in the original action units. "
        "The baselines use the mean action and the majority gripper state from the fit split.",
        "These metrics describe this demo run and are unsuitable for model benchmarking.", "",
        "| Metric | Model | Baseline |", "| --- | ---: | ---: |",
        f"| Overall action MSE | {result['held_out_mse']:.6f} | {result['baseline_mse']:.6f} |",
        f"| Gripper accuracy | {result['held_out_gripper_accuracy']:.6f} | {result['baseline_gripper_accuracy']:.6f} |",
        "", "The motion channels encode translation x, y, z and rotation. "
        "They are numbered below in the order stored in the dataset. The final channel is the gripper.", "",
        "| Dimension | Model | Baseline | Comparison |", "| --- | ---: | ---: | --- |",
    ])
    names = [*(f"Action {i}" for i in range(1, 7)), "Gripper"]
    model_errors, baseline_errors = result["held_out_mse_by_dimension"], result["baseline_mse_by_dimension"]
    for name, model, baseline in zip(names, model_errors, baseline_errors, strict=True):
        comparison = "Beats the baseline" if model < baseline else "Model does not beat the baseline"
        lines.append(f"| {name} MSE | {model:.6f} | {baseline:.6f} | {comparison} |")
    for label, errors in (("model", model_errors), ("baseline", baseline_errors)):
        largest = max(range(len(errors)), key=errors.__getitem__)
        total = sum(errors)
        if errors[largest] > total / 2:
            share = errors[largest] / total
            lines.extend(["", f"{names[largest]} accounts for {share:.1%} of the {label}'s overall action MSE, "
                          "so this dimension dominates the average."])
    losses = result["losses"]
    shown = min(len(losses), 20)
    lines.extend([
        "", "## Loss by optimizer step", "",
        f"`training.json` contains all {len(losses):,} optimizer step losses.", "",
        "| Step | Standardized action MSE |", "| ---: | ---: |",
    ])
    for i in range(shown):
        step, loss = losses[round(i * (len(losses) - 1) / max(1, shown - 1))]
        lines.append(f"| {step} | {loss:.6f} |")
    return "\n".join(lines) + "\n"


def _train(args: argparse.Namespace, dataset) -> dict:
    emit(f"Training on version {dataset.packed_version} under prefix {dataset.packed_prefix!r}.", progress=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix="training-", dir=args.report_dir)).absolute()

    def verify_item(item: dict) -> None:
        try:
            check_item(dataset, item)
        except RuntimeError:
            raise BridgeDataError("A step failed packed checksum verification. Check the dataset or repack it.") from None

    result = training.train(
        dataset, dataset_id=args.dataset, version=dataset.packed_version, workdir=directory,
        verify_item=verify_item,
        batch_size=args.batch_size, seed=args.seed, device=args.device, epochs=args.epochs,
        workers=args.workers, max_steps=args.max_steps, on_progress=partial(emit, progress=True),
    )
    checkpoint = result["checkpoint_path"]
    local = {**result, "checkpoint_path": checkpoint.name}
    (directory / "training.md").write_text(render_report(result), encoding="utf-8")
    (directory / "training.json").write_text(json.dumps(local, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    emit(f"Saved local training reports to {str(directory)!r}.", progress=True)
    record = {
        "kind": "training", "version": result["version"], "device": result["device"],
        "architecture": result["architecture"], "image_size": result["image_size"], "precision": result["precision"],
        "parameters": result["parameters"], "checkpoint": checkpoint.name,
        "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
    }
    try:
        receipt = save_run(args.dataset, record, {CHECKPOINT: checkpoint}, prefix=args.prefix)
        emit(f"Verifying the stored checkpoint under prefix {receipt['prefix']!r}.", progress=True)
        verify_checkpoint(receipt, prefix=args.prefix, directory=directory)
    except RuntimeError:
        raise BridgeDataError("Could not save or verify the checkpoint checksum. Check storage access and retry.") from None
    return {
        **receipt, "report_dir": str(directory), "checkpoint_verified": True,
        "steps": result["steps"], "file_count": len(receipt["files"]), "file_bytes": checkpoint.stat().st_size,
    }


def _main(argv: list[str] | None) -> int:
    try:
        args = _parser().parse_args(argv)
        if not -(2**63) <= args.seed < 2**64:
            raise ValueError("The seed is outside PyTorch's supported integer range.")
        emit(f"Checking stored objects for dataset {args.dataset!r}.", progress=True)
        # LitData uses NumPy's unsigned 32-bit shuffle seed.
        dataset = open_dataset(
            args.dataset, args.version, prefix=args.prefix, shuffle=False, seed=args.seed % 2**32,
            max_cache_size="4GB", max_pre_download=training.CHUNKS_AHEAD,
        )
        # Inspect one item before starting the training passes.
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
    except BridgeDataError as error:
        emit(f"Error: {error}", progress=True)
        return 1
    except (UnpicklingError, EOFError):
        emit("Error: The checkpoint could not be loaded. Train again to create a valid checkpoint.", progress=True)
        return 1
    except KeyboardInterrupt:
        emit("Interrupted.", progress=True)
        return 130
    except Exception:
        emit("Error: Training failed. Check the device, packed dataset, and report directory permissions.", progress=True)
        return 1
    steps, count = receipt["steps"], receipt["file_count"]
    emit(json.dumps(receipt) if args.json else (
        f"Completed {steps:,} optimizer step{'s' if steps != 1 else ''}. "
        f"Stored {count:,} file{'s' if count != 1 else ''} ({receipt['file_bytes']:,} bytes) "
        f"under prefix {receipt['prefix']!r} and verified the checkpoint. Reports are in {receipt['report_dir']!r}."
    ))
    return 0


def main(argv: list[str] | None = None) -> int:
    with training._safe_prefetch_errors():
        return _main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
