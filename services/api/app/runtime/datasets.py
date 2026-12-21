"""Dataset routes. Sync `def` handlers: everything below is blocking boto3 / LitData I/O
that Starlette runs in its threadpool (see runtime/files.py). Long work is queued
to the job worker and these return 202 immediately."""

from collections.abc import Callable

from fastapi import APIRouter, HTTPException

from app.service import datasets, explorer
from app.service.datasets import DatasetError
from app.types.datasets import (
    ChunkList,
    Dataset,
    DatasetCreate,
    DatasetList,
    DatasetUpdate,
    DatasetVersion,
    DeleteResult,
    ItemView,
    RawFileList,
    VersionCreate,
)
from app.types.errors import StorageAccessDenied, StorageAccessDeniedResponse
from app.types.runs import DatasetStats

STORAGE_FORBIDDEN = {403: {"model": StorageAccessDeniedResponse}}
router = APIRouter(responses=STORAGE_FORBIDDEN)


def _call[T](fn: Callable[..., T], *args, selected_count: int = 0) -> T:
    try:
        return fn(*args)
    except DatasetError as e:
        raise HTTPException(status_code=e.status_code, detail=e.detail) from None
    except StorageAccessDenied as e:
        raise HTTPException(status_code=403, detail=e.detail(selected_count).model_dump()) from None
    except RuntimeError as e:
        raise HTTPException(status_code=502, detail=f"Storage error: {e}") from None


@router.get("/datasets", response_model=DatasetList)
def list_datasets_endpoint(cursor: str | None = None, limit: int = 50):
    return _call(datasets.list_datasets, cursor, max(1, min(limit, 200)))


@router.post("/datasets", response_model=Dataset, status_code=202)
def create_dataset_endpoint(req: DatasetCreate):
    """Queue a BridgeData V2 RLDS import and pack its first version."""
    return _call(datasets.create_dataset, req)


@router.get("/datasets/stats", response_model=DatasetStats)
def dataset_stats_endpoint():
    return _call(explorer.get_stats)


@router.get("/datasets/{dataset_id}", response_model=Dataset)
def get_dataset_endpoint(dataset_id: str):
    return _call(datasets.get_dataset, dataset_id)


@router.patch("/datasets/{dataset_id}", response_model=Dataset)
def update_dataset_endpoint(dataset_id: str, req: DatasetUpdate):
    return _call(datasets.update_dataset, dataset_id, req)


@router.delete("/datasets/{dataset_id}", response_model=DeleteResult)
def delete_dataset_endpoint(dataset_id: str):
    return _call(datasets.delete_dataset, dataset_id)


@router.post("/datasets/{dataset_id}/versions", response_model=DatasetVersion, status_code=202)
def create_version_endpoint(dataset_id: str, req: VersionCreate):
    return _call(datasets.create_version, dataset_id, req)


@router.get("/datasets/{dataset_id}/versions/{version}/chunks", response_model=ChunkList)
def list_chunks_endpoint(dataset_id: str, version: int):
    return _call(explorer.list_chunks, dataset_id, version)


@router.get("/datasets/{dataset_id}/raw", response_model=RawFileList)
def list_raw_endpoint(dataset_id: str, cursor: str | None = None, limit: int = 60):
    return _call(explorer.list_raw, dataset_id, cursor, limit)


@router.get("/datasets/{dataset_id}/versions/{version}/items/{position}", response_model=ItemView)
def get_item_endpoint(dataset_id: str, version: int, position: int):
    """`ds[position]`: the position is in packing order; the response carries both it and the item's own index."""
    return _call(explorer.get_item, dataset_id, version, position)
