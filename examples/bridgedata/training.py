"""Train and evaluate behavior cloning on an ordered stream of packed steps."""

import os
from collections.abc import Callable, Iterable, Iterator
from copy import deepcopy
from dataclasses import dataclass
from io import BytesIO
from itertools import batched, islice
from math import ceil, isfinite
from pathlib import Path
from random import Random
from time import perf_counter
from typing import Protocol

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
from PIL import Image
from torch import nn

from . import model as cloning
from .rlds import MAX_JPEG_BYTES

STD_FLOOR = 1e-6
GRIPPER_THRESHOLD = 0.5
MAX_EPOCHS = 20
PATIENCE = 3
SPLITS = ("fit", "validation", "held_out")
MAX_FRAME_DIMENSION = 2048


class PackedDataset(Protocol):
    def __len__(self) -> int: ...

    def __iter__(self) -> Iterator[dict]: ...


@dataclass(frozen=True, slots=True)
class _Step:
    episode: str
    checksum: str
    primary_view: bool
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


def _checked_items(dataset: PackedDataset, count: int, reference: list[_Step] | None = None) -> Iterator[dict]:
    seen = 0
    for seen, item in enumerate(dataset, 1):
        position = seen - 1
        if seen > count:
            raise ValueError(f"Found an extra packed step at position {position}")
        if type(item.get("index")) is not int or item["index"] != position:
            raise ValueError(f"Step at position {position} differs from the packed index")
        checksum = item.get("checksum")
        if not isinstance(checksum, str) or not checksum or (
            reference is not None and checksum != reference[position].checksum
        ):
            raise ValueError(f"Packed step at position {position} has a missing or mismatched checksum")
        yield item
    if seen != count:
        raise ValueError(f"Read {seen:,} of {count:,} expected packed steps")


def _scan_metadata(dataset: PackedDataset, report: Callable[[str], None]) -> list[_Step]:
    """Read each packed position once and retain only the scalars needed for training."""
    steps = []
    count = len(dataset)
    interval = max(32, ceil(count / 100))
    report(f"Reading metadata for {count:,} packed steps.")
    for seen, item in enumerate(_checked_items(dataset, count), 1):
        steps.append(_Step(
            item["episode"], item["checksum"], bool(item["camera_mask"] & 1), item["instruction"],
            tuple(item[f"state_{i}"] for i in range(cloning.VECTOR_SIZE)),
            tuple(item[f"action_{i}"] for i in range(cloning.VECTOR_SIZE)),
        ))
        if seen % interval == 0 or seen == count:
            report(f"Read metadata for {seen:,} of {count:,} packed steps.")
    return steps


def _eligible_by_split(steps: list[_Step], groups: dict[str, set[str]]) -> dict[str, list[_Step]]:
    split_by_episode = {episode: split for split, episodes in groups.items() for episode in episodes}
    eligible: dict[str, list[_Step]] = {split: [] for split in groups}
    for step in steps:
        if step.primary_view:
            eligible[split_by_episode[step.episode]].append(step)
    for split, group_steps in eligible.items():
        if not group_steps:
            raise ValueError(f"The {split.replace('_', '-')} split has no steps with a real image_0 view")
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


def _decode_frame(body: bytes) -> Image.Image:
    if len(body) > MAX_JPEG_BYTES:
        raise RuntimeError("Packed JPEG exceeds the frame byte limit")
    try:
        with Image.open(BytesIO(body), formats=["JPEG"]) as image:
            if not 0 < min(image.size) <= max(image.size) <= MAX_FRAME_DIMENSION:
                raise RuntimeError("Packed JPEG exceeds the frame dimensions")
            return image.convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError):
        raise RuntimeError("Packed JPEG cannot be decoded within the frame dimensions") from None


type Batch = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


def _batches(
    dataset: PackedDataset, steps: list[_Step], episodes: set[str], batch_size: int,
    device: torch.device, vocabulary: dict[str, int], max_batches: int | None,
) -> Iterator[Batch]:
    ordered = _checked_items(dataset, len(steps), steps)
    eligible: Iterator[tuple[bytes, _Step]] = (
        (item["image_0"], step) for item, step in zip(ordered, steps, strict=True)
        if step.primary_view and step.episode in episodes
    )
    if max_batches is not None:
        eligible = islice(eligible, max_batches * batch_size)
    for batch in batched(eligible, batch_size):
        pixels = np.stack([
            np.asarray(_decode_frame(jpeg).resize(cloning.IMAGE_SIZE, Image.Resampling.BILINEAR))
            for jpeg, _ in batch
        ])
        ids = nn.utils.rnn.pad_sequence(
            [torch.tensor(cloning.encode_instruction(step.instruction, vocabulary), dtype=torch.long) for _, step in batch],
            batch_first=True, padding_value=cloning.PADDING_TOKEN_ID,
        ).to(device)
        yield (
            torch.from_numpy(pixels).to(device=device, dtype=torch.float32).permute(0, 3, 1, 2).div_(255),
            torch.tensor([step.state for _, step in batch], dtype=torch.float32, device=device),
            torch.tensor([step.action for _, step in batch], dtype=torch.float32, device=device),
            ids,
        )
    # A fit step limit bounds optimization, but the rest of the pass still needs verification.
    for _ in ordered:
        pass


@torch.inference_mode()
def _validation_loss(model: cloning.BehaviorCloningNet, batches: Iterable[Batch], normal: dict[str, torch.Tensor]) -> float:
    model.eval()
    total = count = 0
    for images, state, action, instruction_ids in batches:
        prediction = model(images, (state - normal["state_mean"]) / normal["state_std"], instruction_ids)
        target = (action - normal["action_mean"]) / normal["action_std"]
        total += nn.functional.mse_loss(prediction, target, reduction="sum").item()
        count += target.numel()
    return total / count


@torch.inference_mode()
def _evaluate(
    model: cloning.BehaviorCloningNet, batches: Iterable[Batch], normal: dict[str, torch.Tensor],
    action_mean: list[float], majority_open: bool,
) -> dict:
    model.eval()
    errors = torch.zeros((2, cloning.VECTOR_SIZE), dtype=torch.float64)
    baseline = torch.tensor(action_mean, dtype=torch.float64)
    count = correct = baseline_correct = 0
    for images, state, action, instruction_ids in batches:
        standardized = model(images, (state - normal["state_mean"]) / normal["state_std"], instruction_ids)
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
        return float(torch.cuda.utilization(device))
    except Exception:
        # The driver or the optional NVML library may not expose this measurement.
        return None


def train(
    dataset: PackedDataset,
    *,
    dataset_id: str,
    version: str | int,
    workdir: Path,
    batch_size: int = 64,
    max_steps: int = 200,
    full_epoch: bool = False,
    lr: float = 3e-3,
    seed: int = 0,
    device: str | torch.device | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> dict:
    """Train in packed order and save the checkpoint with the lowest validation loss."""
    if batch_size < 1 or (not full_epoch and max_steps < 1):
        raise ValueError("Batch size and optimizer step limit must be positive")
    report = on_progress if on_progress is not None else (lambda _: None)
    chosen_device, device_reason = cloning.pick_device(device)
    report(device_reason)
    torch.manual_seed(seed)
    steps = _scan_metadata(dataset, report)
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

    def batches(split: str, max_batches: int | None = None) -> Iterator[Batch]:
        return _batches(dataset, steps, groups[split], batch_size, chosen_device, vocabulary, max_batches)

    model = cloning.BehaviorCloningNet(len(vocabulary) + cloning.FIRST_WORD_ID).to(chosen_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    losses: list[tuple[int, float]] = []
    train_curve, validation_curve = [], []
    fit_items = 0
    fit_seconds = 0.0
    epoch_seconds = None
    best_loss, best_epoch, best_weights = float("inf"), 0, None
    steps_per_epoch = ceil(len(fit_steps) / batch_size)
    total = steps_per_epoch if full_epoch else min(max_steps, MAX_EPOCHS * steps_per_epoch)

    for epoch in range(1, (1 if full_epoch else MAX_EPOCHS) + 1):
        report(f"Starting training epoch {epoch}.")
        model.train()
        epoch_started = perf_counter()
        epoch_items, epoch_loss = 0, 0.0
        epoch_end = min(total, len(losses) + steps_per_epoch)
        for images, state, action, instruction_ids in batches("fit", total - len(losses)):
            optimizer.zero_grad()
            prediction = model(images, (state - normal["state_mean"]) / normal["state_std"], instruction_ids)
            target = (action - normal["action_mean"]) / normal["action_std"]
            loss = loss_fn(prediction, target)
            value = loss.item()
            if not isfinite(value):
                raise ValueError("Training loss is not finite")
            loss.backward()
            optimizer.step()
            step = len(losses) + 1
            losses.append((step, value))
            epoch_items += len(action)
            epoch_loss += value * len(action)
            if step == 1 or step % 10 == 0 or step == epoch_end:
                report(f"Step {step:,} of {total:,} has training loss {value:.6f}.")
        duration = perf_counter() - epoch_started
        fit_seconds += duration
        fit_items += epoch_items
        if epoch_seconds is None and epoch_items == len(fit_steps):
            epoch_seconds = duration
        train_curve.append({"epoch": epoch, "loss": epoch_loss / epoch_items})
        report(f"Validating epoch {epoch} on separate episodes.")
        validation_loss = _validation_loss(model, batches("validation"), normal)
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
    evaluation = _evaluate(model, batches("held_out"), normal, normalization["action_mean"], majority_open)
    report("Saving the selected checkpoint.")
    workdir.mkdir(parents=True, exist_ok=True)
    checkpoint = workdir / "checkpoint.pt"
    config = {
        "task": cloning.BEHAVIOR_CLONING, "dataset_id": dataset_id, "version": version,
        "steps": len(losses), "batch_size": batch_size, "image_size": list(cloning.IMAGE_SIZE),
        "split_seed": seed, "selected_epoch": best_epoch, "normalization": normalization,
        "instruction_vocabulary": vocabulary,
    }
    cloning.save_checkpoint(model.to("cpu"), checkpoint, config)
    return {
        "task": cloning.BEHAVIOR_CLONING, "inputs": ["image_0", "state", "instruction"], "target": "action",
        "dataset_id": dataset_id, "version": version, "dataset_len": len(steps), "split_counts": sizes,
        "selected_epoch": best_epoch, "excluded_no_primary_view": len(steps) - sum(map(len, eligible.values())),
        "train_loss_curve": train_curve, "validation_loss_curve": validation_curve, **evaluation,
        "device": chosen_device.type, "device_reason": device_reason, "steps": len(losses),
        "parameters": {"batch_size": batch_size, "max_steps": max_steps, "full_epoch": full_epoch, "lr": lr, "seed": seed},
        "items_per_second": fit_items / fit_seconds, "epoch_seconds": epoch_seconds,
        "gpu_utilization": _gpu_utilization(chosen_device), "losses": losses, "checkpoint_path": checkpoint,
    }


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
    for split, label in zip(SPLITS, ("Fit", "Validation", "Held-out"), strict=True):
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
