"""Train on a packed BridgeData version and publish its verified checkpoint."""

import argparse
import json
import re
from functools import partial
from hashlib import sha256
from pathlib import Path
from pickle import UnpicklingError
from tempfile import NamedTemporaryFile, mkdtemp

from b2_dataset_chunks import open_dataset, read_run_file, save_run

from . import training
from ._cli import emit
from .item import ITEM_TYPES
from .model import load_checkpoint

CHECKPOINT = "checkpoint.pt"
_FIELDS = {**ITEM_TYPES, "index": int, "checksum": str}
_PACK = "--group-by folder --item-fn examples/bridgedata/item.py:build_item"


def verify_checkpoint(receipt: dict, *, prefix: str | None, directory: Path) -> dict:
    """Verify and safely load the exact checkpoint declared by a completed run."""
    name = receipt["checkpoint"]
    if name != CHECKPOINT:
        raise ValueError("The training receipt has an invalid checkpoint name.")
    body = read_run_file(receipt["dataset"], receipt["run"], name, prefix=prefix)
    if sha256(body).hexdigest() != receipt["checkpoint_sha256"]:
        raise ValueError("The stored checkpoint failed SHA-256 verification.")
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
    parser.add_argument("dataset")
    parser.add_argument("version", nargs="?")
    parser.add_argument("--prefix", help="B2 root prefix. Overrides B2_SAMPLE_ROOT.")
    parser.add_argument("--report-dir", type=Path, default=Path("reports"))
    parser.add_argument("--batch-size", type=_positive, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=_device)
    parser.add_argument("--json", action="store_true", help="Write the successful result as JSON.")
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument("--max-steps", type=_positive, default=200)
    duration.add_argument("--full-epoch", action="store_true")
    return parser


def _train(args: argparse.Namespace, dataset) -> dict:
    emit(f"Training on version {dataset.packed_version} under prefix {dataset.packed_prefix!r}.", progress=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix="training-", dir=args.report_dir)).absolute()
    result = training.train(
        dataset, dataset_id=args.dataset, version=dataset.packed_version, workdir=directory,
        batch_size=args.batch_size, seed=args.seed, device=args.device, max_steps=args.max_steps,
        full_epoch=args.full_epoch, on_progress=partial(emit, progress=True),
    )
    checkpoint = result["checkpoint_path"]
    local = {**result, "checkpoint_path": checkpoint.name}
    (directory / "training.md").write_text(training.render_report(result), encoding="utf-8")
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
    return {**receipt, "report_dir": str(directory), "checkpoint_verified": True}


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
    emit(json.dumps(receipt) if args.json else
         f"Verified checkpoint under prefix {receipt['prefix']!r}. Reports are in {receipt['report_dir']!r}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
