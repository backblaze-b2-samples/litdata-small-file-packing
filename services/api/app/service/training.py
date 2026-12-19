"""Train a pixels-only frame-order model on an ordered, validated BridgeData stream."""

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from itertools import batched
from pathlib import Path
from random import Random

import numpy as np
import torch
from PIL import Image
from torch import nn

from app.service.model import FrameOrderNet, pick_device, save_checkpoint
from app.service.streaming import clear_cache, decode_frame, open_dataset
from app.types.runs import ExactlyOnce

MIN_FRAME_GAP = 5
IMAGE_SIZE = (48, 48)


def split_episodes(manifest: Sequence[dict], *, seed: int) -> tuple[set[str], set[str]]:
    bounds: dict[str, tuple[int, int]] = {}
    for frame in manifest:
        episode, step = frame["episode"], frame["step"]
        first, last = bounds.get(episode, (step, step))
        bounds[episode] = min(first, step), max(last, step)
    eligible = sorted(episode for episode, (first, last) in bounds.items() if last - first >= MIN_FRAME_GAP)
    if len(eligible) < 2:
        raise ValueError(f"Frame-order training requires at least two episodes with frames {MIN_FRAME_GAP} steps apart")
    Random(seed).shuffle(eligible)
    split = max(1, len(eligible) // 5)
    return set(eligible[split:]), set(eligible[:split])


def frame_pairs(stream: Iterable[dict], episodes: set[str]) -> Iterator[tuple[dict, dict, int]]:
    """Keep one pending frame and emit both orientations before advancing."""
    first = None
    for frame in stream:
        if frame["episode"] not in episodes:
            continue
        if first is None or first["episode"] != frame["episode"]:
            first = frame
        elif frame["step"] - first["step"] >= MIN_FRAME_GAP:
            yield first, frame, 1
            yield frame, first, 0
            first = None


def _validated_frames(dataset: Iterable[dict], manifest: Sequence[dict]) -> Iterator[dict]:
    for index, (frame, expected) in enumerate(zip(dataset, manifest, strict=True)):
        if frame["index"] != index or not frame["checksum_ok"] or frame["sha256"] != expected["checksum"] or any(
            frame[key] != expected[key] for key in ("index", "episode", "step")
        ):
            raise ValueError("Ordered LitData frame does not match the BridgeData manifest")
        yield frame


def _pixels(frame: dict) -> torch.Tensor:
    image = decode_frame(frame[f"image_{frame['camera_slots'][0]}"]).resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    return torch.from_numpy(np.array(image)).permute(2, 0, 1).float().div_(255)


def _batches(dataset, manifest, episodes, batch_size, device):
    pairs = frame_pairs(_validated_frames(dataset, manifest), episodes)
    for batch in batched(pairs, batch_size):
        left, right, labels = zip(*batch, strict=True)
        # Both orientations reuse the decoded tensors within this batch.
        pixels = {frame["index"]: frame for frame in (*left, *right)}
        images = {idx: _pixels(frame) for idx, frame in pixels.items()}
        yield (
            torch.stack([images[frame["index"]] for frame in left]).to(device),
            torch.stack([images[frame["index"]] for frame in right]).to(device),
            torch.tensor(labels, dtype=torch.float32, device=device),
        )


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
    on_stage: Callable[[str, str], None] | None = None,
) -> dict:
    stage = on_stage or (lambda _text, _device: None)
    torch.manual_seed(seed)
    device = pick_device()
    stage("opening the ordered BridgeData stream", device.type)
    clear_cache(cache_dir)
    ds = open_dataset(dataset_id, version_no, cache_dir, max_cache_size="512MB")
    train_episodes, held_out_episodes = split_episodes(manifest, seed=seed)
    stage("training on frame pairs from the training episodes", device.type)

    model = FrameOrderNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    losses: list[tuple[int, float]] = []
    train_samples = 0
    epoch_seconds = None
    started = time.perf_counter()
    # Full-epoch mode counts the pairs from manifest metadata without decoding pixels.
    total = (
        (sum(1 for _ in frame_pairs(manifest, train_episodes)) + batch_size - 1) // batch_size
        if full_epoch else max_steps
    )
    while len(losses) < total:
        epoch_started = time.perf_counter()
        before = len(losses)
        for left, right, labels in _batches(ds, manifest, train_episodes, batch_size, device):
            optimizer.zero_grad()
            loss = loss_fn(model(left, right), labels)
            loss.backward()
            optimizer.step()
            step = len(losses) + 1
            train_samples += labels.numel()
            losses.append((step, loss.detach().item()))
            if on_step and (step <= 10 or step % 10 == 0 or step == total):
                on_step({
                    "step": step, "total": total, "losses": losses, "device": device.type,
                    "items_per_second": train_samples / (time.perf_counter() - started),
                })
            if step == total and not full_epoch:
                break
        else:
            if epoch_seconds is None:
                epoch_seconds = time.perf_counter() - epoch_started
        if len(losses) == before:
            raise ValueError("The ordered BridgeData stream did not yield any training pairs")
    elapsed = time.perf_counter() - started

    stage("evaluating frame pairs on held-out episodes", device.type)
    model.eval()
    correct = held_out_samples = 0
    with torch.inference_mode():
        for left, right, labels in _batches(ds, manifest, held_out_episodes, batch_size, device):
            correct += ((model(left, right) > 0) == labels).sum().item()
            held_out_samples += labels.numel()
    if not held_out_samples:
        raise ValueError("The ordered BridgeData stream did not yield any held-out pairs")

    count = len(manifest)
    exactly_once = ExactlyOnce(
        checked=True, expected=count, yielded=count, unique=count, checksum_mismatches=0, passed=True,
    )
    workdir.mkdir(parents=True, exist_ok=True)
    checkpoint = workdir / "checkpoint.pt"
    stage("saving the checkpoint", device.type)
    config = {"dataset_id": dataset_id, "version": version_no, "steps": len(losses), "batch_size": batch_size}
    save_checkpoint(model.to("cpu"), str(checkpoint), config)
    return {
        "device": device.type,
        "steps": len(losses),
        "train_samples": train_samples,
        "held_out_samples": held_out_samples,
        "held_out_accuracy": correct / held_out_samples,
        "items_per_second": train_samples / elapsed,
        "epoch_seconds": epoch_seconds,
        "gpu_utilization": _gpu_utilization(device),
        "losses": losses,
        "exactly_once": exactly_once,
        "checkpoint_path": checkpoint,
        "dataset_len": len(ds),
    }
