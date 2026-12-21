"""Run routes: queue a training or benchmark run, read its report, fetch the checkpoint."""

from fastapi import APIRouter

from app.runtime.datasets import STORAGE_FORBIDDEN, _call
from app.service import runs
from app.types.datasets import DeleteResult
from app.types.runs import DeviceInfo, PresignedUrl, RunCreate, RunList, RunReport, RunSummary

router = APIRouter(responses=STORAGE_FORBIDDEN)


@router.get("/runs", response_model=RunList)
def list_runs_endpoint(dataset_id: str | None = None):
    return _call(runs.list_runs, dataset_id)


@router.post("/runs", response_model=RunSummary, status_code=202)
def create_run_endpoint(req: RunCreate):
    return _call(runs.create_run, req)


@router.get("/runs/device", response_model=DeviceInfo)
def device_endpoint():
    """Read-only: what `pick_device()` resolves to on this API host. Declared before `/runs/{run_id}`."""
    from app.service.model import detected_device  # lazy: keeps torch out of API startup

    return detected_device()


@router.get("/runs/{run_id}", response_model=RunReport)
def get_run_endpoint(run_id: str):
    return _call(runs.get_run, run_id)


@router.get("/runs/{run_id}/checkpoint", response_model=PresignedUrl)
def checkpoint_endpoint(run_id: str):
    return _call(runs.checkpoint_url, run_id)


@router.delete("/runs/{run_id}", response_model=DeleteResult)
def delete_run_endpoint(run_id: str):
    return _call(runs.delete_run, run_id)
