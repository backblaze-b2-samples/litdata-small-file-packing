"""Training and benchmark runs: queue, execute in the job worker, report to `reports/<run-id>/`."""

import logging
import shutil
from importlib.metadata import version

from app.repo import b2_bulk
from app.repo.b2_client import get_presigned_url
from app.repo.litdata_storage import cache_root, litdata_version
from app.service import jobs, records, reports
from app.service.datasets import (
    DatasetConflictError,
    DatasetError,
    DatasetNotFoundError,
    require_record,
)
from app.types.datasets import DeleteResult
from app.types.runs import PresignedUrl, RunCreate, RunList, RunReport, RunSummary

logger = logging.getLogger(__name__)

CHECKPOINT_URL_SECONDS = 600


def _ready_version(record: dict, version_no: int) -> dict:
    for v in record["versions"]:
        if v["version"] == version_no and v["status"] == "succeeded":
            return v
    raise DatasetError(f"Version v{version_no} of '{record['dataset_id']}' is not ready")


def create_run(req: RunCreate) -> RunSummary:
    record = require_record(req.dataset_id)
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
        "config": req.model_dump(exclude={"dataset_id", "version", "kind"}),
        "item_count": ver.get("item_count"),
        "chunk_count": ver.get("chunk_count"),
    }
    reports.write_report(run_id, report)
    records.set_status(records.report_prefix(run_id), "queued", "waiting for the job worker", 0.0)
    jobs.submit(run_job, report)
    return reports.to_summary(report)


def run_job(report: dict) -> None:
    """Execute one run and write its report, metrics and checkpoint to B2."""
    run_id = report["run_id"]
    prefix = records.report_prefix(run_id)
    did, ver = report["dataset_id"], report["version"]
    manifest = records.read_manifest(did)
    try:
        records.set_status(prefix, "running", f"{report['kind']} on {did} v{ver}", 0.05)
        report.update(litdata_version=litdata_version(), torch_version=version("torch"))
        if report["kind"] == "train":
            _train(report, manifest, prefix)
        else:
            _benchmark(report, manifest, prefix)
        reports.write_report(run_id, report)
        records.set_status(prefix, "succeeded", "report written", 1.0)
        logger.info("Run %s finished (%s)", run_id, report["kind"])
    except Exception as e:
        reports.write_report(run_id, report)
        records.set_status(prefix, "failed", "run failed", 1.0, str(e)[:500])
        raise
    finally:
        b2_bulk.invalidate_listing()


def _train(report: dict, manifest, prefix: str) -> None:
    from app.service.training import train  # torch loads only when a training run starts

    cfg = report["config"]
    workdir = cache_root() / "runs" / report["run_id"]
    result = train(
        report["dataset_id"], report["version"],
        cache_dir=cache_root() / "train" / report["dataset_id"] / f"v{report['version']}",
        workdir=workdir, manifest=manifest,
        batch_size=cfg["batch_size"], num_workers=cfg["num_workers"],
        max_steps=cfg["max_steps"], full_epoch=cfg["full_epoch"],
        on_step=lambda step, total, loss: records.set_status(
            prefix, "running", f"step {step}/{total}, loss {loss:.3f}", min(0.95, step / max(total, 1))
        ),
    )
    losses = result["losses"]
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
    reports.write_metrics(report["run_id"], losses)
    report["checkpoint_key"] = reports.upload_checkpoint(report["run_id"], str(result["checkpoint_path"]))
    shutil.rmtree(workdir, ignore_errors=True)


def _benchmark(report: dict, manifest, prefix: str) -> None:
    from app.service.benchmark import run_benchmark

    cfg = report["config"]
    records.set_status(prefix, "running", "cold packed epoch, then one GET per raw file", 0.2)
    items = None if cfg["benchmark_items"] == "all" else int(cfg["benchmark_items"])
    result = run_benchmark(
        report["dataset_id"], report["version"], manifest, items=items,
        batch_size=cfg["batch_size"], num_workers=cfg["num_workers"],
        concurrency=cfg["per_object_concurrency"],
    )
    packed, per_object = result["packed"], result["per_object"]
    report.update(
        device="cpu",
        packed=packed.model_dump(), per_object=per_object.model_dump(),
        epoch_read_seconds=packed.seconds, items_per_second=packed.items_per_second,
        exactly_once=result["exactly_once"].model_dump(),
    )


def list_runs(dataset_id: str | None = None) -> RunList:
    found = reports.read_reports(reports.list_run_ids())
    if dataset_id:
        found = [r for r in found if r.get("dataset_id") == dataset_id]
    return RunList(items=[reports.to_summary(r) for r in found])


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
