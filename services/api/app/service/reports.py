"""Frame-order training and benchmark reports in B2: `reports/<run-id>/report.json`, `metrics.jsonl`, `checkpoint.pt`, `status.json`."""

import json
import os
import platform
import secrets
import threading
from concurrent.futures import ThreadPoolExecutor

from app.repo import b2_bulk
from app.service import records
from app.types.runs import LossPoint, RunReport, RunSummary

MAX_LOSS_POINTS = 500

# A training run's latest report fields and losses, mirrored in memory like the
# job status (records._live_status), so the run page's Steps tile and loss chart
# move with the status line instead of waiting for the background B2 write.
_live_lock = threading.Lock()
_live: dict[str, tuple[dict, list[tuple[int, float]]]] = {}


def set_live(run_id: str, report: dict, losses: list[tuple[int, float]] | None = None) -> None:
    """Update the live report and keep the last loss points during stage transitions."""
    with _live_lock:
        previous = _live.get(run_id)
        points = list(losses) if losses is not None else previous[1] if previous else []
        _live[run_id] = (dict(report), points)


def clear_live(run_id: str) -> None:
    with _live_lock:
        _live.pop(run_id, None)


def live_report(run_id: str) -> dict | None:
    with _live_lock:
        entry = _live.get(run_id)
    return dict(entry[0]) if entry else None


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
    live = live_report(run_id)
    if live is not None:
        return live
    data = b2_bulk.get_json(report_key(run_id))
    return data if isinstance(data, dict) else None


def write_metrics(run_id: str, losses: list[tuple[int, float]]) -> str:
    key = records.report_prefix(run_id) + "metrics.jsonl"
    body = "".join(json.dumps({"step": s, "loss": round(v, 6)}) + "\n" for s, v in losses)
    b2_bulk.put_bytes(key, body.encode(), "application/x-ndjson")
    return key


def read_loss(run_id: str) -> list[LossPoint]:
    with _live_lock:
        entry = _live.get(run_id)
    if entry is not None:
        points = [{"step": s, "loss": round(v, 6)} for s, v in entry[1]]
    else:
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


def read_summaries(run_ids: list[str]) -> list[RunSummary]:
    """Each run's report and status.json, read concurrently (newest first, missing ones skipped)."""

    def load(run_id: str) -> RunSummary | None:
        report = read_report(run_id)
        return to_summary(report) if report else None

    with ThreadPoolExecutor(max_workers=16) as pool:
        return [s for s in pool.map(load, run_ids) if s]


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
