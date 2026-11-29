"""Run reports in B2: `reports/<run-id>/report.json`, `metrics.jsonl`, `checkpoint.pt`, `status.json`."""

import json
import os
import platform
import secrets
from concurrent.futures import ThreadPoolExecutor

from app.repo import b2_bulk
from app.service import records
from app.types.runs import LossPoint, RunReport, RunSummary

MAX_LOSS_POINTS = 500


def host_label() -> str:
    """Hardware description without the machine's hostname (reports are shared artifacts)."""
    return f"{platform.system()} {platform.machine()}, {os.cpu_count() or 1} CPUs"


def new_run_id() -> str:
    return f"run-{records.now():%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"


def report_key(run_id: str) -> str:
    return records.report_prefix(run_id) + "report.json"


def write_report(run_id: str, data: dict) -> None:
    b2_bulk.put_json(report_key(run_id), data)


def read_report(run_id: str) -> dict | None:
    data = b2_bulk.get_json(report_key(run_id))
    return data if isinstance(data, dict) else None


def write_metrics(run_id: str, losses: list[tuple[int, float]]) -> str:
    key = records.report_prefix(run_id) + "metrics.jsonl"
    body = "".join(json.dumps({"step": s, "loss": round(v, 6)}) + "\n" for s, v in losses)
    b2_bulk.put_bytes(key, body.encode(), "application/x-ndjson")
    return key


def read_loss(run_id: str) -> list[LossPoint]:
    body = b2_bulk.get_bytes(records.report_prefix(run_id) + "metrics.jsonl")
    if not body:
        return []
    points = [json.loads(line) for line in body.decode().splitlines() if line.strip()]
    stride = max(1, len(points) // MAX_LOSS_POINTS)
    sampled = points[::stride]
    if points and sampled[-1] is not points[-1]:
        sampled.append(points[-1])
    return [LossPoint(step=p["step"], loss=p["loss"]) for p in sampled]


def upload_checkpoint(run_id: str, path: str) -> str:
    key = records.report_prefix(run_id) + "checkpoint.pt"
    b2_bulk.put_file(key, path)
    return key


def list_run_ids() -> list[str]:
    return sorted(b2_bulk.list_child_prefixes(records.reports_root()), reverse=True)


def read_reports(run_ids: list[str]) -> list[dict]:
    with ThreadPoolExecutor(max_workers=16) as pool:
        return [r for r in pool.map(read_report, run_ids) if r]


def to_summary(report: dict) -> RunSummary:
    return RunSummary.model_validate(
        {**report, "status": records.get_status(records.report_prefix(report["run_id"]))}
    )


def to_report(report: dict) -> RunReport:
    run_id = report["run_id"]
    return RunReport.model_validate(
        {
            **report,
            "report_key": report_key(run_id),
            "status": records.get_status(records.report_prefix(run_id)),
            "loss": read_loss(run_id),
        }
    )
