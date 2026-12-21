"""Training and benchmark runs: queue, execute in the job worker, report to `reports/<run-id>/`."""

import logging
import shutil
import time
from concurrent.futures import Future, ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path

from app.repo import b2_bulk
from app.repo.b2_client import get_presigned_url
from app.repo.litdata_storage import cache_root, litdata_version
from app.service import jobs, records, reports
from app.service.datasets import (
    DatasetConflictError,
    DatasetError,
    DatasetNotFoundError,
    require_bridge_record,
)
from app.types import runs as run_types
from app.types.datasets import DeleteResult, JobRef
from app.types.runs import PresignedUrl, RunCreate, RunList, RunReport, RunSummary

logger = logging.getLogger(__name__)

CHECKPOINT_URL_SECONDS = 600


def _ready_version(record: dict, version_no: int) -> dict:
    for v in record["versions"]:
        if v["version"] == version_no and v["status"] == "succeeded":
            return v
    raise DatasetError(f"Version v{version_no} of '{record['dataset_id']}' is not ready")


def create_run(req: RunCreate) -> RunSummary:
    record = require_bridge_record(req.dataset_id)
    ver = _ready_version(record, req.version)
    run_id = reports.new_run_id()
    report = {
        "run_id": run_id,
        "dataset_id": req.dataset_id,
        "version": req.version,
        "kind": req.kind,
        "host": reports.host_label(),
        "device": None,
        "created_at": records.now().isoformat(),
        "config": req.model_dump(
            include={"batch_size", "max_steps", "full_epoch"} if req.kind == "train" else
            {"batch_size", "num_workers", "per_object_concurrency", "benchmark_items"},
        ),
        "item_count": ver.get("item_count"),
        "chunk_count": ver.get("chunk_count"),
    }
    if req.kind == "train":
        report.update(task=run_types.BEHAVIOR_CLONING, inputs=list(run_types.TRAINING_INPUTS), target=run_types.TRAINING_TARGET)
    reports.write_report(run_id, report)
    prefix = records.report_prefix(run_id)
    records.set_status(prefix, "queued", "waiting for the job worker", 0.0)
    ref = JobRef(kind="run", id=run_id, label=f"{req.kind} run on {req.dataset_id} v{req.version}")
    jobs.submit(run_job, report, prefix=prefix, ref=ref)
    return reports.to_summary(report)


def run_job(report: dict) -> None:
    """Execute one run and write its report, metrics and checkpoint to B2."""
    run_id = report["run_id"]
    prefix = records.report_prefix(run_id)
    did, ver = report["dataset_id"], report["version"]
    dataset_item_count = report.get("item_count") or 0
    try:
        manifest = records.read_manifest(did)
        dataset_item_count = len(manifest)
        records.set_status(prefix, "running", f"{report['kind']} on {did} v{ver}", 0.05)
        report.update(litdata_version=litdata_version(), torch_version=version("torch"))
        reports.write_report(run_id, report)  # the run page shows versions while it runs
        if report["kind"] == "train":
            _train(report, manifest, prefix)
        else:
            _benchmark(report, manifest, prefix)
        _finishing(prefix, "writing the run report to B2", 0.98)
        reports.write_report(run_id, report)
        # Drop the live snapshot BEFORE the terminal status: the run page stops
        # polling on "succeeded", so that poll must already read the final report.
        reports.clear_live(run_id)
        records.set_status(prefix, "succeeded", "report written", 1.0)
        logger.info("Run %s finished (%s)", run_id, report["kind"])
    except Exception as e:
        try:
            reports.write_report(run_id, report)
        finally:
            reports.clear_live(run_id)
            limit = _benchmark_item_limit(report) if report["kind"] == "benchmark" else None
            selected_count = min(limit, dataset_item_count) if limit is not None else dataset_item_count
            jobs.record_failure(prefix, "run failed", e, selected_count)
        raise
    finally:
        reports.clear_live(run_id)  # idempotent safety net
        b2_bulk.invalidate_listing()


def _train(report: dict, manifest, prefix: str) -> None:
    live = _LiveTrainWriter(report, prefix)
    live.stage("loading PyTorch")
    from app.service.training import train  # torch loads only when a training run starts

    cfg = report["config"]
    workdir = cache_root() / "runs" / report["run_id"]
    try:
        result = train(
            report["dataset_id"], report["version"],
            cache_dir=cache_root() / "train" / report["dataset_id"] / f"v{report['version']}",
            workdir=workdir, manifest=manifest,
            batch_size=cfg["batch_size"],
            max_steps=cfg["max_steps"], full_epoch=cfg["full_epoch"],
            on_step=live, on_stage=live.stage,
        )
    finally:
        live.close()
    losses = result["losses"]
    report.update(run_types.BehaviorCloningReport.model_validate(result).model_dump())
    report.update(
        device=result["device"], steps=result["steps"],
        items_per_second=round(result["items_per_second"], 2),
        training_epoch_seconds=round(result["epoch_seconds"], 3) if result["epoch_seconds"] else None,
        gpu_utilization=result["gpu_utilization"],
        loss_first=losses[0][1] if losses else None, final_loss=losses[-1][1] if losses else None,
        loss_last=losses[-1][1] if losses else None,
        exactly_once=result["exactly_once"].model_dump(),
        item_count=result["dataset_len"],
    )
    _finishing(prefix, "writing the loss metrics to B2", 0.96)
    reports.write_metrics(report["run_id"], losses)
    size_mb = Path(result["checkpoint_path"]).stat().st_size / 1e6
    _finishing(prefix, f"uploading the checkpoint to B2 ({size_mb:.1f} MB)", 0.97)
    report["checkpoint_key"] = reports.upload_checkpoint(report["run_id"], str(result["checkpoint_path"]))
    shutil.rmtree(workdir, ignore_errors=True)


def _finishing(prefix: str, text: str, value: float) -> None:
    """A follow-up step after the last progress tick (metrics, checkpoint, report
    uploads): memory only, so the stage line moves while the B2 write runs, and
    never moving the bar backwards."""
    value = max(records.get_status(prefix).progress, value)
    records.set_status(prefix, "running", text, value, persist=False)


LIVE_WRITE_SECONDS = 1.0
# Status bands (start, width[, label]): training's fit-set statistics pass and optimizer steps; each benchmark phase.
TRAIN_SETUP_BAND, TRAIN_STEPS_BAND = (0.05, 0.2), (0.25, 0.7)
BENCH_PHASES = {
    "packed": (0.2, 0.4, "cold packed epoch through LitData"),
    "per_object": (0.6, 0.35, "one GET per raw file"),
}


class _LiveTrainWriter:
    """on_step for training: the run page sees status, partial stats and the loss while it trains.

    The in-memory status, report fields and losses (`reports.set_live`) update
    on every call, so the Steps tile and loss chart match the status line. The B2 writes (report.json,
    metrics.jsonl, status.json) run on one background thread, at most once a
    second and only when the previous write finished, so B2 latency never
    lands inside the measured training loop. `close()` waits for the last
    write, so it can never overwrite the final report.
    """

    def __init__(self, report: dict, prefix: str):
        self.report, self.prefix = report, prefix
        self.label = f"{report['kind']} on {report['dataset_id']} v{report['version']}"
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="run-live")
        self.pending: Future | None = None
        self.last = 0.0
        self.progress = TRAIN_SETUP_BAND[0]

    def stage(self, text: str, device: str | None = None, setup: float | None = None) -> None:
        """A step that prints no loss (warm-up, wrap-up): memory only (the UI polls it), the device
        once known, and `setup` (share of the fit-set statistics pass done) moves the bar."""
        if setup is not None:
            self.progress = max(self.progress, TRAIN_SETUP_BAND[0] + TRAIN_SETUP_BAND[1] * min(setup, 1.0))
        records.set_status(self.prefix, "running", f"{self.label}: {text}", self.progress, persist=False)
        if device:
            self.report["device"] = device
            reports.set_live(self.report["run_id"], self.report)

    def __call__(self, snap: dict) -> None:
        losses, step, total = snap["losses"], snap["step"], snap["total"]
        value = TRAIN_STEPS_BAND[0] + TRAIN_STEPS_BAND[1] * min(step / max(total, 1), 1.0)
        args = (self.prefix, "running", f"step {step}/{total}, loss {losses[-1][1]:.3f}", max(self.progress, value))
        records.set_status(*args, persist=False)
        self.progress = args[3]
        self.report.update(
            device=snap["device"], steps=step, items_per_second=round(snap["items_per_second"], 2),
            loss_first=losses[0][1], loss_last=losses[-1][1],
        )
        reports.set_live(self.report["run_id"], self.report, losses)
        busy = self.pending is not None and not self.pending.done()
        if busy or time.monotonic() - self.last < LIVE_WRITE_SECONDS:
            return
        self.last = time.monotonic()
        self.pending = self.pool.submit(self._write, dict(self.report), list(losses), args)

    @staticmethod
    def _write(report: dict, losses: list[tuple[int, float]], status_args: tuple) -> None:
        try:
            reports.write_metrics(report["run_id"], losses)
            reports.write_report(report["run_id"], report)
            records.set_status(*status_args, mirror=False)
        except Exception:  # a missed live update is harmless; the final report still lands
            logger.warning("Live update for run %s failed", report["run_id"], exc_info=True)

    def close(self) -> None:
        self.pool.shutdown(wait=True)


def _bench_progress(prefix: str):
    """on_progress for the benchmark: map each phase onto its status band.

    These ticks fire inside the timed read loops, so they update only the
    in-memory status the run page polls; a B2 write there would add its own
    latency to the measured read time. A tick publishes when the phase starts
    or its whole percent changes, so a new phase shows "0%" at once instead of
    keeping the previous phase's "100%" until the bar moved 2 points (~6% of
    the per-file GETs).
    """
    last: list[tuple[str, int] | None] = [None]

    def write(phase: str, fraction: float) -> None:
        start, width, label = BENCH_PHASES[phase]
        percent = round(fraction * 100)
        if last[0] == (phase, percent):
            return
        last[0] = (phase, percent)
        text = f"{label}: {percent}%"
        if phase == "packed" and fraction >= 1.0:
            # Ending the epoch shuts the LitData DataLoader workers down, which takes seconds.
            text += ", stopping the DataLoader workers"
        records.set_status(prefix, "running", text, start + width * fraction, persist=False)

    return write


def _benchmark_item_limit(report: dict) -> int | None:
    selection = report["config"]["benchmark_items"]
    return None if selection == "all" else int(selection)


def _benchmark(report: dict, manifest, prefix: str) -> None:
    from app.service.benchmark import run_benchmark

    cfg = report["config"]
    records.set_status(prefix, "running", f"{BENCH_PHASES['packed'][2]}: 0%", 0.2)
    result = run_benchmark(
        report["dataset_id"], report["version"], manifest, items=_benchmark_item_limit(report),
        batch_size=cfg["batch_size"], num_workers=cfg["num_workers"],
        concurrency=cfg["per_object_concurrency"], on_progress=_bench_progress(prefix),
    )
    packed, per_object = result["packed"], result["per_object"]
    report.update(
        device="cpu",
        packed=packed.model_dump(), per_object=per_object.model_dump(),
        epoch_read_seconds=packed.seconds, items_per_second=packed.items_per_second,
        exactly_once=result["exactly_once"].model_dump(),
    )


def list_runs(dataset_id: str | None = None) -> RunList:
    found = reports.read_summaries(reports.list_run_ids())
    if dataset_id:
        found = [r for r in found if r.dataset_id == dataset_id]
    return RunList(items=found)


def _require_report(run_id: str) -> dict:
    report = reports.read_report(run_id) if records.valid_id(run_id) else None
    if report is None:
        raise DatasetNotFoundError(f"Run '{run_id}' not found")
    return report


def get_run(run_id: str) -> RunReport:
    return reports.to_report(_require_report(run_id))


def checkpoint_url(run_id: str) -> PresignedUrl:
    report = _require_report(run_id)
    if not report.get("checkpoint_key"):
        raise DatasetNotFoundError("This run has no checkpoint (benchmark runs and unfinished runs)")
    url = get_presigned_url(report["checkpoint_key"], filename=f"{run_id}-checkpoint.pt", expires_in=CHECKPOINT_URL_SECONDS)
    return PresignedUrl(url=url, expires_in=CHECKPOINT_URL_SECONDS)


def delete_run(run_id: str) -> DeleteResult:
    _require_report(run_id)
    prefix = records.report_prefix(run_id)
    if records.get_status(prefix).state in ("queued", "running"):
        raise DatasetConflictError("The run is still in progress")
    deleted = b2_bulk.delete_prefix(prefix)
    records.forget_status(prefix)
    return DeleteResult(deleted_objects=deleted)
