"""Train on ordered, verified RLDS steps and evaluate the selected checkpoint."""

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from copy import deepcopy
from itertools import batched, islice
from math import ceil, isfinite
from pathlib import Path
from random import Random

import numpy as np
import torch
from PIL import Image
from torch import nn

from app.service import model as cloning
from app.service.model import BehaviorCloningNet, pick_device, save_checkpoint
from app.service.streaming import clear_cache, decode_frame, open_dataset
from app.types.runs import BEHAVIOR_CLONING, TRAINING_INPUTS, TRAINING_TARGET, ExactlyOnce

IMAGE_SIZE = (64, 64)
STD_FLOOR = 1e-6
GRIPPER_THRESHOLD = 0.5
MAX_EPOCHS = 20
PATIENCE = 3
SPLITS = ("fit", "validation", "held_out")
CHECK_TICK = 32  # report the fit-set statistics pass every this many packed steps


def split_episodes(manifest: Sequence[dict], *, seed: int) -> tuple[set[str], set[str], set[str]]:
    episodes = sorted({step["episode"] for step in manifest})
    if len(episodes) < 3:
        raise ValueError("Behavior cloning requires at least three episodes for fit, validation and held-out")
    Random(seed).shuffle(episodes)
    reserved = max(2, (3 * len(episodes) + 5) // 10)
    validation = reserved // 2
    return set(episodes[reserved:]), set(episodes[:validation]), set(episodes[validation:reserved])


def _validated_steps(dataset: Iterable[dict], manifest: Sequence[dict]) -> Iterator[dict]:
    for index, (step, expected) in enumerate(zip(dataset, manifest, strict=True)):
        if step["index"] != index or not step["checksum_ok"] or step["sha256"] != expected["checksum"] or any(
            step[key] != expected[key] for key in ("index", "episode", "step", "instruction")
        ):
            raise ValueError("Ordered LitData step does not match the BridgeData manifest")
        yield step


def _fit_statistics(steps, groups, on_checked: Callable[[int], None] | None = None):
    """One integrity pass using online population variance for eligible fit steps only.

    `on_checked(n)` reports every CHECK_TICK packed steps read and verified, so the run
    page can show this full ordered read of the stream moving."""
    split_by_episode = {episode: split for split, episodes in groups.items() for episode in episodes}
    counts: Counter[str] = Counter()
    excluded = open_grippers = 0
    mean = np.zeros((2, 7))
    m2 = np.zeros_like(mean)
    for checked, step in enumerate(steps, 1):
        if on_checked and checked % CHECK_TICK == 0:
            on_checked(checked)
        if 0 not in step["camera_slots"]:
            excluded += 1
            continue
        split = split_by_episode[step["episode"]]
        counts[split] += 1
        if split == "fit":
            values = np.asarray([step["state"], step["action"]], dtype=np.float64)
            delta = values - mean
            mean += delta / counts["fit"]
            m2 += delta * (values - mean)
            open_grippers += step["action"][6] >= GRIPPER_THRESHOLD
    for split in groups:
        if not counts[split]:
            raise ValueError(f"The {split.replace('_', '-')} split has no steps with a real image_0 view")
    std = np.maximum(np.sqrt(m2 / counts["fit"]), STD_FLOOR)
    normalization = {
        "state_mean": mean[0].tolist(), "state_std": std[0].tolist(),
        "action_mean": mean[1].tolist(), "action_std": std[1].tolist(),
    }
    sizes = {split: {"episodes": len(episodes), "eligible_steps": counts[split]} for split, episodes in groups.items()}
    return normalization, sizes, excluded, open_grippers * 2 >= counts["fit"]


def _instruction_vocab(manifest: Sequence[dict], fit_episodes: set[str]) -> dict[str, int]:
    eligible = (
        step for step in manifest
        if step["episode"] in fit_episodes and any(camera["slot"] == 0 for camera in step["cameras"])
    )
    words: set[str] = set()
    for word in (word for step in eligible for word in cloning.instruction_words(step["instruction"])):
        words.add(word)
        if len(words) == cloning.MAX_VOCAB_WORDS:
            break
    return {word: index for index, word in enumerate(sorted(words), cloning.FIRST_WORD_ID)}


def _batches(steps, episodes, batch_size, device, vocabulary):
    eligible = (step for step in steps if step["episode"] in episodes and 0 in step["camera_slots"])
    for batch in batched(eligible, batch_size):
        pixels = np.stack([
            np.asarray(decode_frame(step["image_0"]).resize(IMAGE_SIZE, Image.Resampling.BILINEAR))
            for step in batch
        ])
        instruction_ids = nn.utils.rnn.pad_sequence(
            [torch.tensor(cloning.encode_instruction(step["instruction"], vocabulary), dtype=torch.long) for step in batch],
            batch_first=True, padding_value=cloning.PADDING_TOKEN_ID,
        ).to(device)
        yield (
            torch.from_numpy(pixels).to(device=device, dtype=torch.float32).permute(0, 3, 1, 2).div_(255),
            torch.tensor([step["state"] for step in batch], dtype=torch.float32, device=device),
            torch.tensor([step["action"] for step in batch], dtype=torch.float32, device=device),
            instruction_ids,
        )


@torch.inference_mode()
def _validation_loss(model, batches, normal):
    model.eval()
    total = count = 0
    for images, state, action, instruction_ids in batches:
        prediction = model(images, (state - normal["state_mean"]) / normal["state_std"], instruction_ids)
        target = (action - normal["action_mean"]) / normal["action_std"]
        total += nn.functional.mse_loss(prediction, target, reduction="sum").item()
        count += target.numel()
    return total / count


@torch.inference_mode()
def _evaluate(model, batches, normal, action_mean, majority_open):
    model.eval()
    errors = torch.zeros((2, 7), dtype=torch.float64)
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
        return float(torch.cuda.utilization())
    except Exception:  # pynvml missing or unsupported driver
        return None


def train(
    dataset_id: str,
    version_no: int,
    *,
    cache_dir: Path,
    workdir: Path,
    manifest: Sequence[dict],
    batch_size: int = 64,
    max_steps: int = 200,
    full_epoch: bool = False,
    lr: float = 3e-3,
    seed: int = 0,
    on_step: Callable[[dict], None] | None = None,
    on_stage: Callable[..., None] | None = None,
) -> dict:
    """`on_stage(text, device, setup=None)`: `setup` is the share of the fit-set statistics pass done."""
    if batch_size < 1 or (not full_epoch and max_steps < 1):
        raise ValueError("Batch size and optimizer step limit must be positive")
    stage = on_stage or (lambda *_args: None)
    count = len(manifest)
    torch.manual_seed(seed)
    device = pick_device()
    stage("opening the ordered BridgeData stream", device.type)
    clear_cache(cache_dir)
    dataset = open_dataset(dataset_id, version_no, cache_dir, max_cache_size="512MB")
    groups = dict(zip(SPLITS, split_episodes(manifest, seed=seed), strict=True))
    checking = "checking packed steps and computing fit-set statistics"
    stage(checking, device.type, 0.0)

    def checked(n: int) -> None:
        stage(f"{checking}: {n:,} of {count:,} steps", device.type, n / count)

    normalization, sizes, excluded, majority_open = _fit_statistics(
        _validated_steps(dataset, manifest), groups, on_checked=checked,
    )
    normal = {key: torch.tensor(values, dtype=torch.float32, device=device) for key, values in normalization.items()}

    vocabulary = _instruction_vocab(manifest, groups["fit"])

    def batches(split):
        return _batches(_validated_steps(dataset, manifest), groups[split], batch_size, device, vocabulary)

    model = BehaviorCloningNet(len(vocabulary) + cloning.FIRST_WORD_ID).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    losses: list[tuple[int, float]] = []
    train_curve, validation_curve = [], []
    fit_items = 0
    fit_seconds = 0.0
    epoch_seconds = None
    best_loss, best_epoch, best_weights = float("inf"), 0, None
    steps_per_epoch = ceil(sizes["fit"]["eligible_steps"] / batch_size)
    total = steps_per_epoch if full_epoch else min(max_steps, MAX_EPOCHS * steps_per_epoch)

    for epoch in range(1, (1 if full_epoch else MAX_EPOCHS) + 1):
        stage(f"fitting epoch {epoch} on BridgeData steps", device.type)
        model.train()
        epoch_started = time.perf_counter()
        epoch_items, epoch_loss = 0, 0.0
        remaining = total - len(losses)
        fit_batches = batches("fit")
        if remaining < steps_per_epoch:
            fit_batches = islice(fit_batches, remaining)
        for images, state, action, instruction_ids in fit_batches:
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
            if on_step and (step <= 10 or step % 10 == 0 or step == total):
                on_step({
                    "step": step, "total": total, "losses": losses, "device": device.type,
                    "items_per_second": (fit_items + epoch_items) / (fit_seconds + time.perf_counter() - epoch_started),
                })
        duration = time.perf_counter() - epoch_started
        fit_seconds += duration
        fit_items += epoch_items
        if epoch_seconds is None and epoch_items == sizes["fit"]["eligible_steps"]:
            epoch_seconds = duration
        train_curve.append({"epoch": epoch, "loss": epoch_loss / epoch_items})
        stage(f"validating epoch {epoch} on separate episodes", device.type)
        validation_loss = _validation_loss(model, batches("validation"), normal)
        if not isfinite(validation_loss):
            raise ValueError("Validation loss is not finite")
        validation_curve.append({"epoch": epoch, "loss": validation_loss})
        if validation_loss < best_loss:
            best_loss, best_epoch = validation_loss, epoch
            best_weights = deepcopy(model.state_dict())
        if len(losses) == total or epoch - best_epoch >= PATIENCE:
            break

    model.load_state_dict(best_weights)
    stage("evaluating the selected checkpoint on held-out episodes", device.type)
    evaluation = _evaluate(model, batches("held_out"), normal, normalization["action_mean"], majority_open)
    exactly_once = ExactlyOnce(
        checked=True, expected=count, yielded=count, unique=count, checksum_mismatches=0, passed=True,
    )
    workdir.mkdir(parents=True, exist_ok=True)
    checkpoint = workdir / "checkpoint.pt"
    stage("saving the selected checkpoint", device.type)
    config = {
        "task": BEHAVIOR_CLONING, "dataset_id": dataset_id, "version": version_no,
        "steps": len(losses), "batch_size": batch_size, "image_size": list(IMAGE_SIZE),
        "split_seed": seed, "selected_epoch": best_epoch, "normalization": normalization,
        "instruction_vocabulary": vocabulary,
    }
    save_checkpoint(model.to("cpu"), str(checkpoint), config)
    return {
        "task": BEHAVIOR_CLONING, "inputs": list(TRAINING_INPUTS), "target": TRAINING_TARGET,
        "split_counts": sizes, "selected_epoch": best_epoch, "excluded_no_primary_view": excluded,
        "train_loss_curve": train_curve, "validation_loss_curve": validation_curve, **evaluation,
        "device": device.type, "steps": len(losses), "items_per_second": fit_items / fit_seconds,
        "epoch_seconds": epoch_seconds, "gpu_utilization": _gpu_utilization(device), "losses": losses,
        "exactly_once": exactly_once, "checkpoint_path": checkpoint, "dataset_len": count,
    }
