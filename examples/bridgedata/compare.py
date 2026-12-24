"""Compare cold packed and raw BridgeData training epochs."""

import argparse
import json
import os
import platform
import re
import subprocess
from functools import partial
from importlib.metadata import version as package_version
from inspect import signature
from math import ceil
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory, mkdtemp

import torch

from b2_dataset_chunks import check_item, compare_sources, open_dataset, save_run

from . import model as cloning
from . import training
from ._cli import emit
from .batches import (
    Batch,
    collate,
    from_packed,
    from_raw,
    optimizer_step,
    synthetic_batch,
    training_precision,
)
from .catalog import BridgeDataError
from .train import _FIELDS, _PACK, _device


def _bounded_number(value: str, *, minimum: int, maximum: int, convert=int) -> int | float:
    number = convert(value)
    if not minimum <= number <= maximum:
        raise argparse.ArgumentTypeError(f"Use a number from {minimum} to {maximum}.")
    return number


def _cache_size(value: str) -> int:
    from litdata.utilities.format import _convert_bytes_to_int

    try:
        size = int(value) if value.isdecimal() else _convert_bytes_to_int(value)
        if size > 0:
            return size
    except (ValueError, OverflowError):
        pass
    raise argparse.ArgumentTypeError("Use a positive cache size in bytes or with a unit, such as 512MB.")


_OPTIONS = {
    "packed_workers": (partial(_bounded_number, minimum=0, maximum=256), "Packed loader workers"),
    "raw_workers": (partial(_bounded_number, minimum=0, maximum=256), "Raw loader workers"),
    "raw_threads": (partial(_bounded_number, minimum=1, maximum=256), "Download threads per raw worker"),
    "repeats": (partial(_bounded_number, minimum=1, maximum=100), "Epoch repetitions per source"),
    "cooldown": (partial(_bounded_number, minimum=0, maximum=3600, convert=float),
                 "Wait from 0 to 3600 seconds before the first read and after raw reads"),
    "batch_size": (partial(_bounded_number, minimum=1, maximum=65_536), "Training batch size"),
    "seed": (int, "Random seed"),
    "cache_limit": (_cache_size, "Packed cache limit in bytes or size units"),
}
_DEFAULTS = {name: signature(compare_sources).parameters[name].default for name in _OPTIONS}
_NOTES = (
    "Metadata preparation fits normalization and the instruction vocabulary in one verified packed pass. "
    "It and the synthetic device warm-up before each run are outside the timed epoch.",
    "Epoch time includes opening the reader, waiting for batches and training through the final optimizer step. "
    "The waiting column includes opening the reader. Training time includes device synchronization.",
    "Both sources start with empty data caches and train on every step. "
    "The sources shuffle independently, so batch order can differ.",
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("dataset", help="Packed BridgeData dataset name.")
    parser.add_argument("version", nargs="?", help="Packed version (default: newest ready version).")
    parser.add_argument("--prefix", help="B2 root prefix. Overrides B2_SAMPLE_ROOT.")
    parser.add_argument("--json", action="store_true", help="Write the successful result as JSON.")
    parser.add_argument("--report-dir", type=Path, default=Path("reports"), help="Local report directory (default: reports).")
    for name, (kind, help_text) in _OPTIONS.items():
        default = _DEFAULTS[name]
        default_help = "%(default)s" if default is not None else "512 MB or the worker minimum, whichever is larger"
        parser.add_argument(f"--{name.replace('_', '-')}", type=kind, default=default,
                            help=f"{help_text} (default: {default_help}).")
    parser.add_argument("--device", type=_device, help="Training device: cpu, mps, cuda, or cuda:N.")
    return parser


def _prepare(args: argparse.Namespace, shuffle_seed: int) -> tuple[str, int, float, dict, dict]:
    emit(f"Checking stored objects for dataset {args.dataset!r}.", progress=True)
    with TemporaryDirectory(prefix="bridge-metadata-") as cache:
        dataset = open_dataset(args.dataset, args.version, prefix=args.prefix, shuffle=False,
                               seed=shuffle_seed, cache_dir=cache, max_pre_download=training.CHUNKS_AHEAD)
        try:
            if args.cache_limit is not None and isinstance(dataset, training.StreamingDataset):
                packed_workers = min(args.packed_workers, len(dataset))
                minimum = max(1, packed_workers) * 3 * max(dataset.packed_chunks.values())
                if args.cache_limit < minimum:
                    raise ValueError(f"The packed cache limit must be at least {minimum:,} bytes for this dataset and worker count.")

            def verify(item: dict) -> None:
                if any(type(item.get(field)) is not kind for field, kind in _FIELDS.items()):
                    raise ValueError(f"This version lacks BridgeData fields. Pack it with b2-dataset-chunks pack DATASET {_PACK}.")
                check_item(dataset, item)

            with training._safe_prefetch_errors():
                workers = min(args.packed_workers, len(dataset) // 2) if isinstance(dataset, training.StreamingDataset) else 0
                steps = training._scan_metadata(
                    dataset, verify, partial(emit, progress=True), workers=workers, batch_size=args.batch_size,
                )
            version = dataset.packed_version
        finally:
            dataset.reset()
    if not steps:
        raise ValueError("The BridgeData dataset is empty. Prepare and pack a shard before comparing.")
    normalization, _ = training._fit_statistics(steps)
    vocabulary = training._instruction_vocab(step.instruction for step in steps)
    cameras = sum(step.camera_mask.bit_count() for step in steps) / len(steps)
    return version, len(steps), cameras, normalization, vocabulary


def _consumer_factory(count, batch_size, cameras, seed, device, normal, vocabulary, precision):
    sizes = tuple(dict.fromkeys(size for size in (min(count, batch_size), count % batch_size) if size))

    def start():
        torch.manual_seed(seed)
        model = cloning.BehaviorCloningNet(len(vocabulary) + cloning.FIRST_WORD_ID).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=training.DEFAULT_LR)

        def consume(batch: Batch) -> None:
            optimizer_step(model, optimizer, batch, normal, device, precision=precision)

        return consume

    def make_consumer():
        warm = start()
        for size in sizes:
            warm(synthetic_batch(size, device, normal, cameras=cameras))
        del warm
        return start()

    return make_consumer


def _environment(device: torch.device, precision: str, region: str) -> dict:
    git = ["git", "--no-optional-locks", "-C", str(Path(__file__).resolve().parent)]
    try:
        commit = subprocess.run(
            [*git, "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True, timeout=2,
        ).stdout.strip()
        modified = subprocess.run(
            [*git, "status", "--porcelain", "--untracked-files=no", "--ignore-submodules=untracked"],
            capture_output=True, text=True, check=True, timeout=2,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        commit = ""
    else:
        if not re.fullmatch(r"[0-9a-f]{40,64}", commit):
            commit = ""
        elif modified:
            commit += " (modified)"
    return {
        "cpu_count": os.cpu_count(),
        "operating_system": platform.system(),
        "architecture": platform.machine(),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else device.type,
        "torch": torch.__version__,
        "litdata": package_version("litdata"),
        "b2_dataset_chunks": package_version("b2-dataset-chunks"),
        "commit": commit or None,
        "precision": precision,
        "b2_region": region,
    }


def _waiting(run: dict) -> float:
    return run["seconds_open"] + run["seconds_wait"]


def _render_report(record: dict) -> str:
    options = record["configuration"]
    cache_limit_mb = options["cache_limit_bytes"] / 1_000_000
    lines = [
        "# BridgeData epoch comparison", "",
        "| Source | Median epoch time (s) | Range (s) | Median training (s) | Median waiting for data (s) | "
        "Peak disk (MB) | Cache limit (MB) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for source in ("packed", "raw"):
        result = record[source]
        runs = result["runs"]
        low, high = result["range_seconds"]
        peak_mb = max(run["peak_cache_bytes"] for run in runs) / 1_000_000
        budget = f"{cache_limit_mb:,.2f}" if source == "packed" else "n/a"
        lines.append(
            f"| {source.title()} | {result['median_seconds']:.3f} | {low:.3f} to {high:.3f} | "
            f"{median(run['seconds_consume'] for run in runs):.3f} | {median(map(_waiting, runs)):.3f} | "
            f"{peak_mb:,.2f} | {budget} |"
        )
    packed, raw = (record[source]["median_seconds"] for source in ("packed", "raw"))
    if packed < raw:
        ratio = f"{raw / packed:.2f}"
        speedup = "slightly" if ratio == "1.00" else f"{ratio} times"
        outcome = f"The packed epoch finished {speedup} sooner based on median epoch times."
    elif packed > raw:
        outcome = f"The packed epoch took longer by {packed - raw:.3f} seconds based on median epoch times."
    else:
        outcome = "The median epoch times were equal."
    packed_bytes = record["packed"]["runs"][0]["bytes"]
    fit = "exceeds" if packed_bytes > options["cache_limit_bytes"] else "fits within"
    lines.extend([
        "", outcome, "",
        f"The packed dataset is {packed_bytes / 1_000_000:g} MB and {fit} the {cache_limit_mb:g} MB cache limit. "
        "Peak disk is the sampled packed cache size. The raw reader holds its data in memory.",
        "", "## Runs in measurement order", "",
        "| Run | Source | Epoch (s) | Training (s) | Waiting for data (s) | Peak disk (bytes) | "
        "HTTP attempts | Extra attempts | Cooldown (s) |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    runs_by_source = {source: iter(record[source]["runs"]) for source in ("packed", "raw")}
    for position, source in enumerate(record["read_order"], 1):
        run = next(runs_by_source[source])
        requests = run["requests"]
        extra = requests["extra_attempts"]
        extra_text = "Unavailable" if extra is None else f"{extra:,}"
        lines.append(
            f"| {position} | {source.title()} | {run['seconds_total']:.3f} | {run['seconds_consume']:.3f} | "
            f"{_waiting(run):.3f} | {run['peak_cache_bytes']:,} | {requests['count']:,} ({requests['label']}) | "
            f"{extra_text} | {run['cooldown_seconds']:g} |"
        )
    lines.extend([
        "", "Extra attempts count measured HTTP attempts above the request estimate for a read without retries.",
        "", "## Configuration", "",
        f"Dataset {record['dataset']}, version {record['version']}.",
        f"Packed workers (effective/requested) {options['packed_workers']}/{options['requested_workers']['packed_workers']}. "
        f"Raw workers (effective/requested) {options['raw_workers']}/{options['requested_workers']['raw_workers']}. "
        f"Raw download threads per worker {options['raw_threads']}.",
        f"Batch size {options['packed_batch_size']}, seed {options['seed']}, learning rate {options['lr']:g}. "
        f"Repetitions per source {options['repeats']}.",
        f"Model {options['architecture']}, image size {' x '.join(map(str, options['image_size']))} px.",
        "", "## Environment", "", "| Setting | Value |", "| --- | --- |",
    ])
    labels = {
        "cpu_count": "Logical CPUs", "operating_system": "Operating system", "architecture": "Machine architecture",
        "device": "Training device", "torch": "torch", "litdata": "LitData", "b2_dataset_chunks": "Sample package",
        "commit": "Commit", "precision": "Precision", "b2_region": "B2 region",
    }
    lines.extend(f"| {labels[key]} | {value} |" for key, value in record["environment"].items() if value is not None)
    lines.extend([
        "", "## Timing", "", *_NOTES,
        f"Cooldown waits of {options['cooldown']:g} seconds before the first run and after raw runs "
        f"are outside the measurement. {options['cooldown_reason']}", "",
    ])
    return "\n".join(lines)


def _compare(args: argparse.Namespace) -> dict:
    if not -(2**63) <= args.seed < 2**64:
        raise ValueError("The seed is outside PyTorch's supported integer range.")
    device, reason = cloning.pick_device(args.device)
    emit(reason, progress=True)
    precision = training_precision(device)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix="comparison-", dir=args.report_dir)).absolute()
    shuffle_seed = args.seed % 2**32
    version, count, cameras, normalization, vocabulary = _prepare(args, shuffle_seed)
    normal = {key: torch.tensor(values, dtype=torch.float32, device=device) for key, values in normalization.items()}
    make_consumer = _consumer_factory(count, args.batch_size, cameras, args.seed, device, normal, vocabulary, precision)
    options = {name: getattr(args, name) for name in _OPTIONS} | {"seed": shuffle_seed}
    last_reported = 0

    def progress(label: str, completed: int, total: int, _bytes: int, _total_bytes: int | None) -> None:
        nonlocal last_reported
        if completed in (0, total) or completed - last_reported >= max(32, ceil(total / 100)):
            emit(f"{label} {completed:,} of {total:,} steps.", progress=True)
            last_reported = completed

    result = compare_sources(
        args.dataset, version, prefix=args.prefix, shuffle=True, from_packed=from_packed, from_raw=from_raw,
        collate=partial(collate, vocabulary=vocabulary), make_consumer=make_consumer,
        note=partial(emit, progress=True), report=progress, **options,
    )
    configuration = result["configuration"] | {
        "seed": args.seed, "lr": training.DEFAULT_LR, "architecture": cloning.ARCHITECTURE, "image_size": list(cloning.IMAGE_SIZE),
    }
    record = {
        "kind": "comparison", "dataset": args.dataset, "version": result["version"], "configuration": configuration,
        "environment": _environment(device, precision, result["region"]), "read_order": result["read_order"],
        "packed": result["packed"], "raw": result["raw"], "timing_notes": _NOTES,
    }
    reports = {
        "comparison.md": _render_report(record).encode("utf-8"),
        "comparison.json": (json.dumps(record, indent=2, allow_nan=False) + "\n").encode("utf-8"),
    }
    for name, body in reports.items():
        (directory / name).write_bytes(body)
    emit(f"Saved local comparison reports to {str(directory)!r}.", progress=True)
    receipt = save_run(args.dataset, record, reports, prefix=args.prefix)
    return {**receipt, "report_dir": str(directory),
            "file_count": len(reports), "file_bytes": sum(map(len, reports.values()))}


def _expected_error_status(error: Exception) -> int | None:
    # The core exception types are not exported. Recognize their lineage without private imports.
    core_types = {base.__name__ for base in type(error).__mro__ if base.__module__.startswith("b2_dataset_chunks.")}
    if "StorageError" in core_types:
        return 1
    if "InputError" in core_types:
        return 2
    if isinstance(error, BridgeDataError):
        return 1
    if isinstance(error, ValueError):
        # LitData ValueErrors can quote a local cache setting or dataset location.
        origin = error.__traceback__
        while origin.tb_next is not None:
            origin = origin.tb_next
        origin_module = origin.tb_frame.f_globals["__name__"]
        if origin_module == training.__name__:
            return 1
        if origin_module == __name__:
            return 2
    return None


def main(argv: list[str] | None = None) -> int:
    """Run the BridgeData epoch comparison and return its exit code."""
    try:
        args = _parser().parse_args(argv)
        result = _compare(args)
    except SystemExit as error:
        return int(error.code)
    except KeyboardInterrupt:
        emit("Interrupted.", progress=True)
        return 130
    except Exception as error:
        status = _expected_error_status(error)
        if status is not None:
            emit(f"Error: {error}", progress=True)
            return status
        emit("Error: Comparison failed. Check the B2 source, device, and report directory permissions.", progress=True)
        return 1
    count = result["file_count"]
    emit(json.dumps(result) if args.json else (
        f"Published {result['run']}. Stored {count:,} files ({result['file_bytes']:,} bytes) "
        f"under prefix {result['prefix']!r}. Reports are in {result['report_dir']!r}."
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
