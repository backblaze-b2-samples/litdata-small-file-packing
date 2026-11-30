"""Bounded training loop fed by `StreamingDataLoader` straight from B2.

Not a convergence recipe: it proves the packed dataset streams shuffled batches
into a model on whichever device the host has, and records loss, throughput,
device and (on CUDA) GPU utilization.
"""

import os

# Ops without an MPS kernel fall back to CPU instead of raising on Apple silicon.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import time
from collections.abc import Callable
from pathlib import Path

import torch
from torch import nn

from app.service.model import FusedSensorNet, pick_device, save_checkpoint
from app.service.streaming import (
    check_exactly_once,
    clear_cache,
    make_loader,
    not_checked,
    open_dataset,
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
    manifest: tuple[dict, ...] | list[dict],
    batch_size: int = 64,
    num_workers: int = 2,
    max_steps: int = 200,
    full_epoch: bool = False,
    lr: float = 3e-3,
    seed: int = 0,
    on_step: Callable[[dict], None] | None = None,
    on_stage: Callable[[str, str], None] | None = None,
) -> dict:
    """Train for `max_steps` steps (or exactly one epoch) and save `checkpoint.pt`.

    Each of the first 10 steps, then every 10, `on_step` gets a snapshot (step, total, losses so far,
    items_per_second, device) so the run page can draw the run while it trains.
    `on_stage(text, device)` names each step that prints no loss (the warm-up
    before step 1, and the worker shutdown, exactly-once check and checkpoint
    save after the last step), so the run page's stage line keeps moving.
    """
    stage = on_stage or (lambda _text, _device: None)
    torch.manual_seed(seed)
    device = pick_device()
    stage(f"opening StreamingDataset on B2 (device {device.type})", device.type)
    clear_cache(cache_dir)
    ds = open_dataset(dataset_id, version_no, cache_dir, shuffle=True)
    loader = make_loader(ds, batch_size, num_workers)
    stage(f"starting {num_workers} DataLoader workers, waiting for the first batch", device.type)
    target = float("inf") if full_epoch else max_steps

    model = FusedSensorNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    losses: list[tuple[int, float]] = []
    epoch_pairs: list[tuple[int, str, bool]] = []
    epoch_seconds: float | None = None
    items = 0
    step = 0
    epoch = 0
    started = time.perf_counter()
    while step < target:
        epoch_started = time.perf_counter()
        for batch in loader:
            if step == 0:
                stage("first batch received, running the first steps", device.type)
            if epoch == 0:
                epoch_pairs += list(zip(batch["index"].tolist(), batch["sha256"], batch["checksum_ok"].tolist(), strict=True))
            logits = model(batch["frame"].to(device), batch["lidar"].to(device), batch["telemetry"].to(device))
            loss = loss_fn(logits, batch["label"].to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            step += 1
            items += int(batch["label"].shape[0])
            losses.append((step, float(loss.detach().cpu())))
            if on_step and (step < 10 or step % 10 == 0):  # every early step: they are the slow ones
                running = time.perf_counter() - started
                on_step({
                    "step": step,
                    "total": max_steps if not full_epoch else len(loader),
                    "losses": losses,
                    "items_per_second": items / running if running > 0 else 0.0,
                    "device": device.type,
                })
            if step >= target:
                # Leaving the loop shuts the DataLoader workers down, which takes seconds.
                stage(f"all {step} steps done, stopping the DataLoader workers", device.type)
                break
        if epoch == 0 and len(epoch_pairs) >= len(ds):
            epoch_seconds = time.perf_counter() - epoch_started
        epoch += 1
        if full_epoch or step == 0:
            break
    elapsed = time.perf_counter() - started

    if epoch_seconds is not None:
        stage("verifying exactly-once over the first epoch", device.type)
    exactly_once = (
        check_exactly_once(epoch_pairs, manifest)
        if epoch_seconds is not None
        else not_checked("run stopped before one full epoch; enable full_epoch to check")
    )
    workdir.mkdir(parents=True, exist_ok=True)
    checkpoint = workdir / "checkpoint.pt"
    stage("saving the checkpoint", device.type)
    config = {"dataset_id": dataset_id, "version": version_no, "steps": step, "batch_size": batch_size}
    save_checkpoint(model.to("cpu"), str(checkpoint), config)
    return {
        "device": device.type,
        "steps": step,
        "items": items,
        "seconds": elapsed,
        "items_per_second": items / elapsed if elapsed > 0 else 0.0,
        "epoch_seconds": epoch_seconds,
        "gpu_utilization": _gpu_utilization(device),
        "losses": losses,
        "exactly_once": exactly_once,
        "checkpoint_path": checkpoint,
        "dataset_len": len(ds),
    }
