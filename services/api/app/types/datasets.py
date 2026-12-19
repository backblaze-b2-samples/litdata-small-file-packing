"""Wire models for the Dataset entity and its LitData versions.

A dataset is a raw small-file sensor corpus under `raw/` plus one or more
LitData-optimized versions under `optimized/<dataset_id>/v<n>/`. Every field
here is persisted in B2 (`dataset.json`, `version.json`, `status.json`), so the
API stays stateless.
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from app.types.base import ResponseModel
from app.types.bridgedata import DEFAULT_SHARD_COUNT
from app.types.errors import StorageAccessDeniedDetail

JobState = Literal["queued", "running", "succeeded", "failed"]


class JobRef(ResponseModel):
    """A job in the single worker's queue, named for the UI (links to /datasets/<id> or /runs/<id>)."""

    kind: Literal["dataset", "run"]
    id: str
    label: str = Field(description="e.g. 'train run on fleet v1' or 'pack fleet v2'.")


class JobStatus(ResponseModel):
    """Progress of the background job that last touched a dataset or run."""

    state: JobState
    step: str = Field(description="Human-readable current step, e.g. 'uploading raw files'.")
    progress: float = Field(ge=0.0, le=1.0, description="0..1 fraction of the current job.")
    message: str | None = None
    error: StorageAccessDeniedDetail | None = None
    updated_at: datetime
    queue_position: int | None = Field(
        default=None, description="Queued jobs only: jobs ahead of this one in the single worker (running one included)."
    )
    waiting_behind: JobRef | None = Field(default=None, description="Queued jobs only: the job the worker is running now.")


class DatasetCreate(BaseModel):
    """Import leading BridgeData V2 RLDS train shards and pack their steps into LitData chunks."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=2, max_length=50)
    description: str = Field(default="", max_length=500)
    source: Literal["bridgedata"]
    shard_count: int = Field(default=DEFAULT_SHARD_COUNT, ge=1, strict=True, description="Number of leading catalog shards.")
    chunk_bytes: Literal["4MB", "16MB", "64MB"] = "16MB"
    optimize_workers: Literal[1, 2, 4] = 2


class DatasetUpdate(BaseModel):
    """Editable dataset fields. Packed data is immutable; a new chunk size is a new version."""

    name: str | None = Field(default=None, min_length=2, max_length=50)
    description: str | None = Field(default=None, max_length=500)


class VersionCreate(BaseModel):
    """Re-pack the dataset's raw files into a new LitData version."""

    chunk_bytes: Literal["4MB", "16MB", "64MB"] = "16MB"
    optimize_workers: Literal[1, 2, 4] = 2


class DatasetVersion(ResponseModel):
    """One LitData-optimized version of a dataset."""

    version: int
    uri: str = Field(description="s3:// URI LitData reads, e.g. s3://bucket/litdata/optimized/<id>/v1")
    status: JobState
    chunk_bytes: str
    chunk_count: int | None = None
    item_count: int | None = None
    bytes: int | None = None
    litdata_version: str | None = None
    optimize_seconds: float | None = None
    created_at: datetime


class Dataset(ResponseModel):
    """The Dataset record (`optimized/<id>/dataset.json`) plus its current job status."""

    dataset_id: str
    name: str
    description: str
    source: Literal["synthetic", "b2", "bridgedata"]
    raw_prefix: str = Field(description="Key prefix holding this dataset's raw small files.")
    item_count: int
    created_at: datetime
    versions: list[DatasetVersion]
    status: JobStatus


class DatasetList(ResponseModel):
    items: list[Dataset]
    next_cursor: str | None = None


class DeleteResult(ResponseModel):
    deleted_objects: int


class ChunkInfo(ResponseModel):
    """One LitData chunk file and the global item range it holds (from index.json)."""

    key: str
    filename: str
    size_bytes: int
    item_count: int
    first_item: int
    last_item: int


class ChunkList(ResponseModel):
    version: int
    chunks: list[ChunkInfo]
    index_key: str
    version_key: str
    index_size_bytes: int


class RawFile(ResponseModel):
    key: str
    relative_path: str
    size_bytes: int
    last_modified: datetime


class RawFileList(ResponseModel):
    items: list[RawFile]
    next_cursor: str | None = None


class CameraView(ResponseModel):
    slot: int = Field(ge=0, le=3)
    frame_png_base64: str
    raw_uri: str | None = None


class ItemView(ResponseModel):
    """One RLDS step read by position through StreamingDataset random access."""

    position: int = Field(description="The requested LitData position (0 to item_count - 1), in packing order.")
    index: int = Field(description="The stored step manifest index, which can differ from packing position.")
    cameras: list[CameraView]
    episode: str
    step: int
    shard: str
    record: int
    instruction: str
    state: list[FiniteFloat] = Field(min_length=7, max_length=7)
    action: list[FiniteFloat] = Field(min_length=7, max_length=7)
    source_url: str
    license_url: str
    raw_uri: str | None = None
    packed_uri: str | None = None
    sha256: str = Field(description="Aggregate SHA-256 recomputed from packed metadata and camera bytes.")
    manifest_sha256: str
    checksum_ok: bool
    chunk_filename: str | None = None
