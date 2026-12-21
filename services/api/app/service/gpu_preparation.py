"""Project budgeted GPU preparation from a measured whole-shard probe."""

from math import isfinite
from sys import float_info
from typing import TypedDict

from app.types.bridgedata import GPU_TIERS, BridgeShard

PREPARATION_SECONDS = 3600
STAGES = ("download", "upload", "pack")


class TierReceipt(TypedDict):
    tier: int
    available: bool
    shards: list[str]
    steps: int
    episodes: int
    stage_bytes: dict[str, int | float]
    stage_seconds: dict[str, float] | None
    total_seconds: float | None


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


def project_gpu_tiers(
    catalog: tuple[BridgeShard, ...], probe: dict,
) -> tuple[list[TierReceipt], int | None]:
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
        stage_bytes = {
            "download": sum(shard.size_bytes for shard in shards),
            **{stage: steps * rate for stage, rate in bytes_per_step.items()},
        }
        total_seconds = None
        stage_seconds = None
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
