"""Project whole-shard workloads and supervise bounded preparation commands."""

import os
import re
import signal
import subprocess
from contextlib import suppress
from math import isfinite
from pathlib import Path
from sys import float_info
from time import monotonic
from typing import TypedDict

from .catalog import BridgeShard

PREPARATION_SECONDS = 3600
GPU_TIERS = (25_000, 50_000, 100_000, 200_000)
STAGES = ("download", "decode", "upload", "pack")
REPO_ROOT = Path(__file__).resolve().parents[2]
_GPU_SCOPE = r"litdata/litdata-small-file-packing/run-[A-Za-z0-9][A-Za-z0-9._-]*/gpu/"


class PreparationTimeout(RuntimeError):
    """Preparation exceeded its shared deadline."""


class TierReceipt(TypedDict):
    tier: int
    available: bool
    shards: list[str]
    steps: int
    episodes: int
    stage_bytes: dict[str, int | float]
    stage_seconds: dict[str, float] | None
    total_seconds: float | None


def require_gpu_prefix() -> str:
    prefix = os.getenv("B2_SAMPLE_ROOT", "")
    if not re.fullmatch(_GPU_SCOPE, prefix):
        raise ValueError(f"B2_SAMPLE_ROOT must match ^{_GPU_SCOPE}$")
    return prefix


def tier_prefix(catalog: tuple[BridgeShard, ...], tier: int) -> tuple[BridgeShard, ...]:
    """Take the shortest qualifying prefix, or the full catalog if it falls short."""
    steps = 0
    for end, shard in enumerate(catalog, start=1):
        steps += shard.steps
        if steps >= tier:
            return catalog[:end]
    return catalog


def _positive_metric(probe: dict, stage: str, field: str) -> int | float:
    value = probe.get(stage, {}).get(field)
    if type(value) not in (int, float) or not 0 < value <= float_info.max:
        raise ValueError(f"GPU probe {stage} requires a finite, positive {field}")
    return value


def project_gpu_tiers(catalog: tuple[BridgeShard, ...], probe: dict) -> tuple[list[TierReceipt], int | None]:
    steps_per_s = {stage: _positive_metric(probe, stage, "steps_per_s") for stage in STAGES}
    bytes_per_s = {stage: _positive_metric(probe, stage, "bytes_per_s") for stage in STAGES}
    bytes_per_step = {
        stage: _positive_metric(probe, stage, "bytes") / _positive_metric(probe, stage, "steps")
        for stage in ("upload", "pack")
    }
    receipts: list[TierReceipt] = []
    selected = None
    for tier in GPU_TIERS:
        shards = tier_prefix(catalog, tier)
        steps = sum(shard.steps for shard in shards)
        available = steps >= tier
        source_bytes = sum(shard.size_bytes for shard in shards)
        stage_bytes = {
            "download": source_bytes, "decode": source_bytes,
            **{stage: steps * rate for stage, rate in bytes_per_step.items()},
        }
        stage_seconds = total_seconds = None
        if available:
            stage_seconds = {
                stage: max(steps / steps_per_s[stage], stage_bytes[stage] / bytes_per_s[stage])
                for stage in STAGES
            }
            total_seconds = sum(stage_seconds.values())
            if not isfinite(total_seconds):
                raise ValueError(f"GPU tier {tier} projection exceeds the numeric range")
            if total_seconds <= PREPARATION_SECONDS:
                selected = tier
        receipts.append(TierReceipt(
            tier=tier, available=available, shards=[shard.name for shard in shards], steps=steps,
            episodes=sum(shard.episodes for shard in shards), stage_bytes=stage_bytes,
            stage_seconds=stage_seconds, total_seconds=total_seconds,
        ))
    return receipts, selected


def _stop(child: subprocess.Popen) -> None:
    # The packing CLI handles SIGTERM and reaps its optimizer in the separate session.
    child.poll()
    with suppress(ProcessLookupError, PermissionError):
        os.killpg(child.pid, signal.SIGTERM)
    try:
        child.communicate(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    finally:
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(child.pid, signal.SIGKILL)
        child.wait()


def run_command(command: list[str], deadline: float | None = None) -> str:
    """Capture the result while keeping phase progress on stderr."""
    if deadline is not None and monotonic() >= deadline:
        raise PreparationTimeout("GPU preparation exceeded its deadline.")
    env = {**os.environ, "PYTHON_DOTENV_DISABLED": "1"}
    with subprocess.Popen(
        command, cwd=REPO_ROOT, env=env, stdout=subprocess.PIPE, text=True, start_new_session=True,
    ) as child:
        try:
            output, _ = child.communicate(timeout=None if deadline is None else max(0, deadline - monotonic()))
        except subprocess.TimeoutExpired:
            _stop(child)
            raise PreparationTimeout("GPU preparation exceeded its deadline.") from None
        except KeyboardInterrupt:
            _stop(child)
            raise
        if deadline is not None and monotonic() > deadline:
            raise PreparationTimeout("GPU preparation exceeded its deadline.")
        if child.returncode:
            raise RuntimeError(f"{Path(command[0]).name} exited with status {child.returncode}.")
    return output
