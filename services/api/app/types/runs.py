"""Wire models for training and benchmark runs and their reports in B2."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from app.types.base import ResponseModel
from app.types.datasets import JobStatus

RunKind = Literal["train", "benchmark"]
BEHAVIOR_CLONING = "behavior_cloning"
TRAINING_INPUTS = ("image_0", "state", "instruction")
TRAINING_TARGET = "action"


class RunCreate(BaseModel):
    """Start a training or benchmark run against one dataset version."""

    dataset_id: str
    version: int = Field(ge=1)
    kind: RunKind = "train"
    batch_size: Literal[32, 64, 128] = 64
    num_workers: Literal[0, 2, 4] = 2
    max_steps: Literal[50, 200, 1000] = 200
    full_epoch: bool = False
    per_object_concurrency: Literal[8, 32, 64] = 32
    benchmark_items: Literal["500", "2000", "all"] = "2000"


class DeviceInfo(ResponseModel):
    """The torch device a run started now would use on the API host (CUDA, then MPS, then CPU)."""

    device: Literal["cuda", "mps", "cpu"]


class LossPoint(ResponseModel):
    step: int
    loss: float


class EpochLoss(ResponseModel):
    epoch: int = Field(ge=1)
    loss: float = Field(ge=0, allow_inf_nan=False)


class SplitSize(ResponseModel):
    episodes: int = Field(ge=1)
    eligible_steps: int = Field(ge=1)


class TrainingSplits(ResponseModel):
    fit: SplitSize
    validation: SplitSize
    held_out: SplitSize


class ReadSide(ResponseModel):
    """One side of the read comparison, measured on this run."""

    method: str
    items: int
    bytes: int
    requests: int
    request_count_method: str
    seconds: float
    items_per_second: float
    sha256: str | None = Field(
        default=None, description="SHA-256 of the binary item digests in stored item-index order."
    )
    checksum_mismatches: int | None = None


class BenchmarkSummary(ResponseModel):
    run_id: str
    dataset_id: str
    version: int
    items: int
    packed_seconds: float
    per_object_seconds: float
    speedup: float


class ExactlyOnce(ResponseModel):
    """Result of hashing every streamed item over one full epoch."""

    checked: bool
    expected: int
    yielded: int
    unique: int
    checksum_mismatches: int
    passed: bool
    note: str | None = None


class RunSummary(ResponseModel):
    run_id: str
    dataset_id: str
    version: int
    kind: RunKind
    host: str
    device: str | None = None
    created_at: datetime
    status: JobStatus
    items_per_second: float | None = None
    final_loss: float | None = None


class RunList(ResponseModel):
    items: list[RunSummary]


class BehaviorCloningReport(ResponseModel):
    task: Literal["behavior_cloning"] | None = None
    inputs: list[str] | None = None
    target: str | None = None
    split_counts: TrainingSplits | None = None
    selected_epoch: int | None = Field(default=None, ge=1)
    held_out_mse: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    held_out_mse_by_dimension: list[float] | None = Field(default=None, min_length=7, max_length=7)
    baseline_mse: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    baseline_mse_by_dimension: list[float] | None = Field(default=None, min_length=7, max_length=7)
    held_out_gripper_accuracy: float | None = Field(default=None, ge=0, le=1)
    baseline_gripper_accuracy: float | None = Field(default=None, ge=0, le=1)
    excluded_no_primary_view: int | None = Field(default=None, ge=0)
    train_loss_curve: list[EpochLoss] = Field(default_factory=list)
    validation_loss_curve: list[EpochLoss] = Field(default_factory=list)


class RunReport(BehaviorCloningReport):
    """`reports/<run-id>/report.json` plus live status and the loss curve."""

    run_id: str
    dataset_id: str
    version: int
    kind: RunKind
    host: str
    device: str | None = None
    created_at: datetime
    status: JobStatus
    config: dict[str, int | bool | str]
    litdata_version: str | None = None
    torch_version: str | None = None
    item_count: int | None = None
    chunk_count: int | None = None
    epoch_read_seconds: float | None = None
    training_epoch_seconds: float | None = None
    items_per_second: float | None = None
    steps: int | None = None
    gpu_utilization: float | None = None
    loss_first: float | None = None
    loss_last: float | None = None
    packed: ReadSide | None = None
    per_object: ReadSide | None = None
    exactly_once: ExactlyOnce | None = None
    checkpoint_key: str | None = None
    report_key: str
    loss: list[LossPoint]


class PresignedUrl(ResponseModel):
    url: str
    expires_in: int


class DatasetStats(ResponseModel):
    """Totals behind the dashboard cards, scoped to the sample root prefix."""

    datasets: int
    items: int
    chunks: int
    # None until the first full listing of the bucket finishes (it never blocks this read).
    bytes: int | None = None
    latest_run: RunSummary | None = None
    latest_benchmark: BenchmarkSummary | None = None
