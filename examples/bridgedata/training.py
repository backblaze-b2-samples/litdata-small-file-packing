"""Train and evaluate behavior cloning on a stream of packed steps."""

import os
import subprocess
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from itertools import batched, islice
from math import ceil, isfinite
from pathlib import Path
from random import Random
from time import perf_counter
from typing import Protocol

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
from litdata import StreamingDataLoader, StreamingDataset
from torch import nn

from . import model as cloning
from ._cli import emit
from .batches import Batch, Sample, collate, from_packed, optimizer_step, training_precision
from .catalog import BridgeDataError

STD_FLOOR = 1e-6
GRIPPER_THRESHOLD = 0.5
DEFAULT_EPOCHS = 4
# Chunks each loader worker downloads ahead. More at once would share the same link and arrive later.
CHUNKS_AHEAD = 2
DEFAULT_WORKERS = 8
DEFAULT_LR = 1e-3
PATIENCE = 3
SPLITS = ("fit", "validation", "held_out")


class PackedDataset(Protocol):
    def __len__(self) -> int: ...

    def __iter__(self) -> Iterator[dict]: ...

    def set_shuffle(self, shuffle: bool) -> None: ...

    def set_epoch(self, current_epoch: int) -> None: ...


@dataclass(frozen=True, slots=True)
class _Step:
    episode: str
    number: int
    checksum: str
    camera_mask: int
    instruction: str
    state: tuple[float, ...]
    action: tuple[float, ...]


def split_episodes(episode_ids: Iterable[str], *, seed: int) -> tuple[set[str], set[str], set[str]]:
    episodes = sorted(set(episode_ids))
    if len(episodes) < 3:
        raise ValueError("Behavior cloning requires at least three episodes for fit, validation and held-out")
    Random(seed).shuffle(episodes)
    reserved = max(2, (3 * len(episodes) + 5) // 10)
    validation = reserved // 2
    return set(episodes[reserved:]), set(episodes[:validation]), set(episodes[validation:reserved])


def _report_prefetch_failure(_thread, _error) -> None:
    emit("A packed chunk could not be prefetched. Check the dataset and connection.", progress=True)


@contextmanager
def _safe_prefetch_errors():
    from litdata.streaming.reader import PrepareChunksThread

    report_crash = PrepareChunksThread._report_crash
    PrepareChunksThread._report_crash = _report_prefetch_failure
    try:
        yield
    finally:
        PrepareChunksThread._report_crash = report_crash


def _worker_init(_worker: int) -> None:
    from litdata.streaming.reader import PrepareChunksThread

    # LitData's prefetch thread otherwise prints transport details and a traceback directly.
    PrepareChunksThread._report_crash = _report_prefetch_failure


def _read_batch(items: list[dict], *, episodes: set[str] | None) -> list[tuple[dict, Sample | None]] | None:
    if episodes is None:
        return [(item, None) for item in items]
    try:
        return [
            ({key: item[key] for key in ("index", "checksum", "episode", "step", "instruction", "camera_mask")},
             from_packed(item) if item["camera_mask"] and item["episode"] in episodes else None)
            for item in items
        ]
    except (RuntimeError, ValueError, KeyError, TypeError):
        return None


def _read_rows(
    dataset: PackedDataset, workers: int, batch_size: int, *,
    episodes: set[str] | None = None, epoch: int | None = None,
) -> Iterator[tuple[dict, Sample | None]]:
    dataset.set_shuffle(epoch is not None)
    if not workers:
        if epoch is not None:
            dataset.set_epoch(epoch)
        for item in dataset:
            yield item, None
        return

    # LitData assigns batches to workers. Keep read batches small enough to divide tiny datasets.
    read_size = min(batch_size, 8, max(1, len(dataset) // workers))
    try:
        loader = StreamingDataLoader(
            dataset, batch_size=read_size, num_workers=workers, multiprocessing_context="spawn",
            collate_fn=partial(_read_batch, episodes=episodes), worker_init_fn=_worker_init,
            prefetch_factor=1, drop_last=False,
        )
        loader.current_epoch = (epoch or 1) - 1  # LitData advances the epoch in __iter__.
        for rows in loader:
            if rows is None:
                break
            yield from rows
        else:
            return
    except Exception:
        # Loader exceptions can contain worker tracebacks, paths, and transport details.
        raise BridgeDataError(
            "Could not read packed steps with loader workers. Check the dataset and the connection to B2, then try again."
        ) from None
    raise BridgeDataError("Could not decode a packed BridgeData step. Prepare the shard again and repack it.")


def _checked_items(
    rows: Iterable[tuple[dict, Sample | None]], count: int, reference: list[_Step] | None = None, *,
    ordered: bool = True,
) -> Iterator[tuple[dict, Sample | None]]:
    seen: set[int] = set()
    for offset, (item, sample) in enumerate(rows):
        position = item.get("index")
        if type(position) is not int or not 0 <= position < count:
            raise ValueError(f"Step at stream position {offset} has a packed index out of range")
        if position in seen:
            raise ValueError(f"Step at stream position {offset} has a repeated packed index {position}")
        if ordered and position != offset:
            raise ValueError(f"Step at stream position {offset} differs from the packed index")
        seen.add(position)
        checksum = item.get("checksum")
        if not isinstance(checksum, str) or not checksum or (reference is not None and checksum != reference[position].checksum):
            raise ValueError(f"Packed step at position {position} has a missing or mismatched checksum")
        if reference is not None:
            step = reference[position]
            if (item["episode"], item["step"]) != (step.episode, step.number):
                raise ValueError(f"Packed step at position {position} has a mismatched step identity")
            if item["instruction"] != step.instruction:
                raise ValueError(f"Packed step at position {position} has a mismatched instruction")
            if item["camera_mask"] != step.camera_mask:
                raise ValueError(f"Packed step at position {position} has mismatched camera presence")
        yield item, sample
    if len(seen) != count:
        raise ValueError(f"Read {len(seen):,} of {count:,} expected packed steps")


def _scan_metadata(
    dataset: PackedDataset, verify_item: Callable[[dict], None], report: Callable[[str], None], *,
    workers: int = 0, batch_size: int = 64,
) -> list[_Step]:
    """Read each packed position once and retain only the scalars needed for training."""
    steps = {}
    count = len(dataset)
    interval = max(32, ceil(count / 100))
    report(f"Reading metadata for {count:,} packed steps.")
    rows = _read_rows(dataset, workers, batch_size)
    for seen, (item, _) in enumerate(_checked_items(rows, count, ordered=not workers), 1):
        verify_item(item)
        steps[item["index"]] = _Step(
            item["episode"], item["step"], item["checksum"], item["camera_mask"], item["instruction"],
            tuple(item[f"state_{i}"] for i in range(cloning.VECTOR_SIZE)),
            tuple(item[f"action_{i}"] for i in range(cloning.VECTOR_SIZE)),
        )
        if seen % interval == 0 or seen == count:
            report(f"Read metadata for {seen:,} of {count:,} packed steps.")
    return [steps[index] for index in range(count)]


def _eligible_by_split(steps: list[_Step], groups: dict[str, set[str]]) -> dict[str, list[_Step]]:
    split_by_episode = {episode: split for split, episodes in groups.items() for episode in episodes}
    eligible: dict[str, list[_Step]] = {split: [] for split in groups}
    for step in steps:
        if step.camera_mask:
            eligible[split_by_episode[step.episode]].append(step)
    for split, group_steps in eligible.items():
        if not group_steps:
            raise ValueError(f"The {split.replace('_', '-')} split has no steps with a camera image")
    return eligible


def _fit_statistics(steps: list[_Step]) -> tuple[dict[str, list[float]], bool]:
    """Compute population variance in packed order using only eligible fit steps."""
    open_grippers = 0
    mean = np.zeros((2, cloning.VECTOR_SIZE))
    m2 = np.zeros_like(mean)
    for count, step in enumerate(steps, 1):
        values = np.asarray([step.state, step.action], dtype=np.float64)
        delta = values - mean
        mean += delta / count
        m2 += delta * (values - mean)
        open_grippers += step.action[6] >= GRIPPER_THRESHOLD
    std = np.maximum(np.sqrt(m2 / len(steps)), STD_FLOOR)
    normalization = {
        "state_mean": mean[0].tolist(), "state_std": std[0].tolist(),
        "action_mean": mean[1].tolist(), "action_std": std[1].tolist(),
    }
    return normalization, open_grippers * 2 >= len(steps)


def _instruction_vocab(instructions: Iterable[str]) -> dict[str, int]:
    words: set[str] = set()
    for word in (word for instruction in instructions for word in cloning.instruction_words(instruction)):
        words.add(word)
        if len(words) == cloning.MAX_VOCAB_WORDS:
            break
    return {word: index for index, word in enumerate(sorted(words), cloning.FIRST_WORD_ID)}


def _batches(
    rows: Iterable[tuple[dict, Sample | None]], steps: list[_Step], episodes: set[str], batch_size: int,
    vocabulary: dict[str, int], max_batches: int | None, *, ordered: bool,
) -> Iterator[Batch]:
    checked = _checked_items(rows, len(steps), steps, ordered=ordered)
    eligible = (
        (item, sample) for item, sample in checked
        if item["camera_mask"] and item["episode"] in episodes
    )
    if max_batches is not None:
        eligible = islice(eligible, max_batches * batch_size)
    for batch in batched(eligible, batch_size):
        yield collate([sample if sample is not None else from_packed(item) for item, sample in batch], vocabulary)
    # A fit step limit bounds optimization, but the rest of the pass still needs verification.
    for _ in checked:
        pass


@torch.inference_mode()
def _validation_loss(
    model: cloning.BehaviorCloningNet, batches: Iterable[Batch], normal: dict[str, torch.Tensor], device: torch.device,
) -> float:
    model.eval()
    total = count = 0
    for batch in batches:
        images, owners, state, action, instruction_ids = batch.to(device)
        prediction = model(images, owners, (state - normal["state_mean"]) / normal["state_std"], instruction_ids)
        target = (action - normal["action_mean"]) / normal["action_std"]
        total += nn.functional.mse_loss(prediction, target, reduction="sum").item()
        count += target.numel()
    return total / count


@torch.inference_mode()
def _evaluate(
    model: cloning.BehaviorCloningNet, batches: Iterable[Batch], normal: dict[str, torch.Tensor],
    action_mean: list[float], majority_open: bool, device: torch.device,
) -> dict:
    model.eval()
    errors = torch.zeros((2, cloning.VECTOR_SIZE), dtype=torch.float64)
    baseline = torch.tensor(action_mean, dtype=torch.float64)
    count = correct = baseline_correct = 0
    for batch in batches:
        images, owners, state, action, instruction_ids = batch.to(device)
        standardized = model(images, owners, (state - normal["state_mean"]) / normal["state_std"], instruction_ids)
        prediction = (standardized * normal["action_std"] + normal["action_mean"]).cpu().double()
        target = action.cpu().double()
        errors[0] += (prediction - target).square().sum(dim=0)
        errors[1] += (baseline - target).square().sum(dim=0)
        gripper = target[:, 6] >= GRIPPER_THRESHOLD
        correct += ((prediction[:, 6] >= GRIPPER_THRESHOLD) == gripper).sum().item()
        baseline_correct += (majority_open == gripper).sum().item()
        count += len(target)
    model_mse, baseline_mse = errors / count
    if not torch.isfinite(errors).all():
        raise ValueError("Held-out action errors are not finite")
    return {
        "held_out_mse": model_mse.mean().item(),
        "held_out_mse_by_dimension": model_mse.tolist(),
        "baseline_mse": baseline_mse.mean().item(),
        "baseline_mse_by_dimension": baseline_mse.tolist(),
        "held_out_gripper_accuracy": correct / count,
        "baseline_gripper_accuracy": baseline_correct / count,
    }


def _gpu_utilization(device: torch.device) -> float | None:
    if device.type != "cuda":
        return None
    try:
        # CUDA and nvidia-smi can number visible devices differently.
        uuid = str(torch.cuda.get_device_properties(device).uuid)
        output = subprocess.check_output(
            ["nvidia-smi", "--id", uuid, "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL, timeout=2,
        )
        value = float(output.strip())
        return value if 0 <= value <= 100 else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def train(
    dataset: PackedDataset,
    *,
    dataset_id: str,
    version: str | int,
    workdir: Path,
    verify_item: Callable[[dict], None],
    batch_size: int = 64,
    workers: int = DEFAULT_WORKERS,
    epochs: int = DEFAULT_EPOCHS,
    max_steps: int | None = None,
    lr: float = DEFAULT_LR,
    seed: int = 0,
    device: str | torch.device | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> dict:
    """Shuffle each fit pass and save the checkpoint with the lowest validation loss."""
    if batch_size < 1 or epochs < 1 or (max_steps is not None and max_steps < 1):
        raise ValueError("Batch size, epochs, and any optimizer step limit must be positive")
    if workers < 0:
        raise ValueError("Loader workers must be zero or positive")
    workers = min(workers, len(dataset) // 2) if isinstance(dataset, StreamingDataset) else 0
    report = on_progress if on_progress is not None else (lambda _: None)
    chosen_device, device_reason = cloning.pick_device(device)
    report(device_reason)
    torch.manual_seed(seed)
    precision = training_precision(chosen_device)
    steps = _scan_metadata(dataset, verify_item, report, workers=workers, batch_size=batch_size)
    groups = dict(zip(SPLITS, split_episodes((step.episode for step in steps), seed=seed), strict=True))
    eligible = _eligible_by_split(steps, groups)
    sizes = {
        split: {"episodes": len(episodes), "eligible_steps": len(eligible[split])}
        for split, episodes in groups.items()
    }
    fit_steps = eligible["fit"]
    normalization, majority_open = _fit_statistics(fit_steps)
    normal = {
        key: torch.tensor(values, dtype=torch.float32, device=chosen_device) for key, values in normalization.items()
    }
    vocabulary = _instruction_vocab(step.instruction for step in fit_steps)

    def batches(split: str, max_batches: int | None = None, *, epoch: int | None = None) -> Iterator[Batch]:
        rows = _read_rows(dataset, workers, batch_size, episodes=groups[split], epoch=epoch)
        return _batches(rows, steps, groups[split], batch_size, vocabulary, max_batches,
                        ordered=not workers and epoch is None)

    model = cloning.BehaviorCloningNet(len(vocabulary) + cloning.FIRST_WORD_ID).to(chosen_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    losses: list[tuple[int, float]] = []
    train_curve, validation_curve = [], []
    fit_items = 0
    fit_seconds = 0.0
    epoch_seconds = None
    gpu_samples = []
    next_gpu_sample = 0.0
    best_loss, best_epoch, best_weights = float("inf"), 0, None
    steps_per_epoch = ceil(len(fit_steps) / batch_size)
    total = epochs * steps_per_epoch
    if max_steps is not None:
        total = min(total, max_steps)

    for epoch in range(1, epochs + 1):
        report(f"Starting training epoch {epoch}.")
        model.train()
        epoch_started = perf_counter()
        epoch_items, epoch_loss = 0, 0.0
        epoch_end = min(total, len(losses) + steps_per_epoch)
        for batch in batches("fit", total - len(losses), epoch=epoch):
            value = optimizer_step(model, optimizer, batch, normal, chosen_device, precision=precision)
            step = len(losses) + 1
            losses.append((step, value))
            epoch_items += len(batch.action)
            epoch_loss += value * len(batch.action)
            now = perf_counter()
            if now >= next_gpu_sample:
                sample = _gpu_utilization(chosen_device)
                if sample is not None:
                    gpu_samples.append(sample)
                next_gpu_sample = now + 10
            if step == 1 or step % 10 == 0 or step == epoch_end:
                report(f"Step {step:,} of {total:,} has training loss {value:.6f}.")
        duration = perf_counter() - epoch_started
        fit_seconds += duration
        fit_items += epoch_items
        if epoch_seconds is None and epoch_items == len(fit_steps):
            epoch_seconds = duration
        train_curve.append({"epoch": epoch, "loss": epoch_loss / epoch_items})
        report(f"Validating epoch {epoch} on separate episodes.")
        validation_loss = _validation_loss(model, batches("validation"), normal, chosen_device)
        if not isfinite(validation_loss):
            raise ValueError("Validation loss is not finite")
        validation_curve.append({"epoch": epoch, "loss": validation_loss})
        if validation_loss < best_loss:
            best_loss, best_epoch = validation_loss, epoch
            best_weights = deepcopy(model.state_dict())
        if len(losses) == total or epoch - best_epoch >= PATIENCE:
            break

    assert best_weights is not None
    model.load_state_dict(best_weights)
    report("Evaluating the selected checkpoint on held-out episodes.")
    evaluation = _evaluate(
        model, batches("held_out"), normal, normalization["action_mean"], majority_open, chosen_device,
    )
    report("Saving the selected checkpoint.")
    workdir.mkdir(parents=True, exist_ok=True)
    checkpoint = workdir / "checkpoint.pt"
    config = {
        "task": cloning.BEHAVIOR_CLONING, "architecture": cloning.ARCHITECTURE, "dataset_id": dataset_id, "version": version,
        "steps": len(losses), "batch_size": batch_size, "image_size": list(cloning.IMAGE_SIZE),
        "split_seed": seed, "selected_epoch": best_epoch, "normalization": normalization,
        "instruction_vocabulary": vocabulary,
    }
    cloning.save_checkpoint(model.to("cpu"), checkpoint, config)
    result = {
        "task": cloning.BEHAVIOR_CLONING, "inputs": ["camera_images", "state", "instruction"], "target": "action",
        "dataset_id": dataset_id, "version": version, "dataset_len": len(steps), "split_counts": sizes,
        "selected_epoch": best_epoch, "excluded_no_camera": len(steps) - sum(map(len, eligible.values())),
        "train_loss_curve": train_curve, "validation_loss_curve": validation_curve, **evaluation,
        "architecture": cloning.ARCHITECTURE, "image_size": list(cloning.IMAGE_SIZE), "precision": precision,
        "device": chosen_device.type, "device_reason": device_reason, "steps": len(losses),
        "parameters": {
            "batch_size": batch_size, "epochs": epochs, "max_steps": max_steps, "lr": lr, "seed": seed, "workers": workers,
        },
        "items_per_second": fit_items / fit_seconds, "epoch_seconds": epoch_seconds,
        "losses": losses, "checkpoint_path": checkpoint,
    }
    if gpu_samples:
        result["gpu_utilization"] = sum(gpu_samples) / len(gpu_samples)
    return result
