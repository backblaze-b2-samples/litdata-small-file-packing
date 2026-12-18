<!-- last_verified: 2026-11-28 -->
# Architecture

## Components

<!-- gen:begin arch-components -->
Pack millions of small robot camera, lidar and telemetry files into LitData chunks on Backblaze B2, then read any item by position and stream shuffled batches into a small PyTorch model on any host.

- **apps/web/** — Next.js 16, React 19, Tailwind v4, shadcn/ui, TanStack Query, Recharts
  - Datasets (`/datasets`) — generate labeled sensor files and pack them into versioned LitData chunks
  - Chunk Explorer (`/datasets/[id]`) — browse one dataset's chunks, index and raw files
  - Item Inspector (`/datasets/[id]`) — read the item at any position through StreamingDataset
  - Streaming Training (`/runs`) — stream batches into a small PyTorch model on CUDA, MPS or CPU
  - Read Comparison (`/runs`) — time packed reads against one request per file
  - Run Reports (`/runs/[id]`) — counts, timings, loss, checkpoint and exactly-once check per run
  - Dashboard (`/`) — dataset totals, latest throughput and loss
  - File Browser (`/files`) — browse, preview, download and delete any object in the bucket
  - Settings (`/settings`) — theme and run-form defaults
- **services/api/** — FastAPI, Python 3.12, LitData, PyTorch, NumPy, boto3, Pydantic v2, Pillow
  - REST API for every operation the frontend consumes, exported to `docs/api/openapi.json`
  - Backblaze B2 (S3-compatible API) access isolated in the `repo/` layer
  - Metadata Extraction — image dimensions and checksums in the file detail panel
  - Structured JSON logging with request tracing, plus `/health` and Prometheus `/metrics`
- **packages/shared/** — TypeScript types generated from the API contract by `pnpm gen:api`, consumed by `apps/web/` as a workspace dependency (pnpm workspaces)
<!-- gen:end arch-components -->

## Backend Layering

The API follows a strict layered architecture:

```
types/     Pydantic models — no logic, no imports from other layers
  |
config/    Settings (pydantic-settings) — depends only on types
  |
repo/      Data access (boto3 B2 client) — no business logic
  |
service/   Business logic — calls repo, returns types
  |
runtime/   FastAPI routes — calls service, never repo directly
```

### Layering Rules

1. Dependencies flow downward only: `types` -> `config` -> `repo` -> `service` -> `runtime`
2. No backward imports (e.g., service must not import from runtime)
3. `boto3` only allowed in `repo/`; `litdata` only in `repo/litdata_storage.py`, `service/packing.py` and `service/streaming.py`; `torch` only in `service/model.py`, `service/training.py` and `service/streaming.py` (all three asserted in `tests/test_structure.py`)
4. All boundary data uses Pydantic models (no raw dicts across layers)
5. Authored Python files under `services/api/app/` stay under 300 lines

### Service modules

| Module | Role |
| --- | --- |
| `service/sensors.py` | Deterministic synthetic generator: one item = PNG frame + NPY lidar sweep + JSON telemetry, seeded per (seed, index) |
| `service/records.py` | Key layout and the JSON records in B2 (`dataset.json`, `raw-manifest.jsonl`, `status.json`) |
| `service/packing.py` | `pack_item` (the LitData `fn`) and `optimize_version` (LitData `optimize` into `v<n>/`) |
| `service/streaming.py` | `SensorStreamingDataset`, `StreamingDataLoader` wiring, epoch digest and exactly-once check, random access |
| `service/model.py`, `service/training.py` | Small fused model, `pick_device()` (CUDA, MPS, CPU) and the bounded training loop |
| `service/benchmark.py` | Cold packed epoch vs one GET per raw file on the same items |
| `service/reports.py`, `service/runs.py` | Run lifecycle and `reports/<run-id>/` |
| `service/datasets.py`, `service/explorer.py` | Dataset CRUD and versions; chunk table, raw listing, item inspector, dashboard totals |
| `service/jobs.py` | One in-process worker thread for every long job |

### Directory Structure

<!-- gen:begin arch-directory -->
```
services/api/
  main.py                  App entrypoint, middleware, router registration
  app/
    types/                 Pydantic models, and the response-model base
    config/                Settings loaded from environment
    repo/                  B2 S3 client (data access layer)
    service/               Business logic
    runtime/               FastAPI route handlers
  scripts/                 Operational scripts (OpenAPI export, bucket CORS)
  tests/                   pytest tests (structural + integration)
```
<!-- gen:end arch-directory -->

## Boundary Invariants

- **No external SDK leakage**: `boto3` is only imported in `app/repo/`. LitData builds its own boto3 client, but only from `repo/litdata_storage.py::storage_options()`, so endpoint, credentials and user agent are declared once.
- **One user agent on both S3 clients**: the sample's client (`repo/b2_client.py`) and the boto3 client LitData builds both send `b2ai-litdata-small-file-packing`; LitData's obstore transport, which would drop it, is off in every process. See [LitData storage boundary](#litdata-storage-boundary) for what was verified on real requests.
- **No raw dicts at boundaries**: data crossing layer boundaries uses typed Pydantic models; B2 records are validated into them on read.
- **No cross-layer mutable state**: configuration is read-only after init. Intra-layer state is module-local and lock-guarded: the listing cache, connectivity cache and download counter in `repo/`, the job status mirror in `service/records.py`, the open `StreamingDataset` cache in `service/streaming.py`, rate-limit and metrics state in `runtime/`.
- **Background work**: the kit's listing cache refresh thread, plus the single job worker in `service/jobs.py`. LitData `optimize` and `StreamingDataLoader` start their own spawned processes from that worker.
- **Validated inputs**: every finite form field is a `Literal` on the request model (422 otherwise). File keys reject empty and path-traversal patterns; `SAMPLE_ROOT_PREFIX` must sit inside `ALLOWED_KEY_PREFIX` when that is set (checked at startup); an adopted raw prefix must sit inside `<root>raw/`.

## LitData storage boundary

The BridgeData importer writes chunks locally through LitData's binary writer
with the bytes, int and str serializers. The B2 repository adapter uploads
the chunk objects before the index. Repacking uses the same writer after
staging and verifying the original JPEG objects.

`repo/litdata_storage.py` is the only place LitData learns about B2. Findings
for the pinned `litdata==0.2.76`, confirmed by reading the installed source and
by the tests named below:

- `storage_options` (`endpoint_url`, `region_name`, the two key settings, and
  `config=botocore.config.Config(user_agent_extra="b2ai-litdata-small-file-packing")`)
  is passed straight into `boto3.Session().client("s3", **storage_options)` in
  `litdata/streaming/client.py::S3Client._create_client`. A `config` key
  replaces LitData's default config, so the user agent and retries are ours.
- The same `S3Client` serves both paths this sample uses: the `optimize`
  upload (`processing/data_processor.py::_put_files_remote` falls back to
  `streaming/fs_provider.py::S3FsProvider.upload_file`) and the
  `StreamingDataset` download (`streaming/downloader.py::S3Downloader`).
- `s5cmd` is no longer used by this LitData version (no code path remains).
  Its replacement is `obstore`, a Rust S3 client installed as a hard
  dependency. obstore copies endpoint and credentials from the boto3 client but
  not `user_agent_extra`, so `force_boto3_transport()` sets
  `litdata.streaming.downloader._OBSTORE_AVAILABLE = False`. That global gates
  every obstore path (`obstore_usable()`); there is no environment variable for
  it. The module applies it on import. Spawned children need it too, and not
  all of them import this sample's code: with `keep_data_ordered=True`,
  `DataProcessor._start_uploaders` runs `_upload_fn` in its own process whose
  only arguments are a `Dir` and `storage_options`. So `storage_options()`
  carries `config=B2Config(...)`, a `botocore.config.Config` subclass defined in
  `repo/litdata_storage.py`; pickle stores it by reference, so unpickling it in
  any child imports that module and turns obstore off before LitData builds a
  downloader. With the default `keep_data_ordered=False` (this sample's
  setting), uploads run on I/O threads in the calling process.
- Evidence, hermetic: `tests/test_litdata_storage.py` asserts the client
  LitData builds carries our endpoint and `user_agent_extra`, that async
  (obstore) upload is disabled, and that a spawn-mode child given only
  `storage_options()` and litdata sees obstore off, with a plain `Config`
  control that leaves it on. `tests/test_litdata_roundtrip.py::
  test_obstore_is_off_inside_spawned_dataloader_workers` iterates a real
  `StreamingDataLoader` (2 workers, spawn context) and every item reports
  obstore off from inside its worker.
- Evidence, live: `live_tests/test_litdata_b2.py` captures the `User-Agent`
  header on LitData random-access downloads, and records every boto3 request in
  every process (`live_tests/ua_probe.py`) to assert that each chunk and
  `index.json` upload from `optimize` went through boto3 with the user agent,
  in both upload modes (`test_optimize_uploads_carry_user_agent`, 200 items)
  and in the end-to-end run. When you run it, the upload check writes its per-mode
  counts and uploading pids locally to `.local/live-evidence-ua-upload.json`;
  that file is not committed.

## Deployment

- **Local dev**: `pnpm dev` runs both services via `concurrently`
  - Web: `localhost:3000`
  - API: `localhost:8000` (single process: the job worker, LitData processes and the PyTorch training all run here or in processes it spawns)
- **Railway**: two services from the same repository: `web` builds from the
  repository root because it consumes `packages/shared`; `api` builds from
  `services/api`. Each service's config sits at its own root (`railway.json`
  and `services/api/railway.json`). Run the API as one replica: jobs and their
  status mirror are in-process (see [docs/RELIABILITY.md](docs/RELIABILITY.md)).
  The human-approved delivery contract is in [infra/railway/README.md](infra/railway/README.md).
- **Vercel is not a deployment target for this sample.** The API imports
  PyTorch and LitData and runs multi-minute background jobs, which do not fit a
  serverless Function's size or duration limits. The kit's Vercel files
  (`vercel.json`, `services/api/vercel.json`, `services/api/index.py`,
  `infra/vercel/README.md`) remain only because the kit's doc generator and
  checks expect them; the README offers no Vercel deploy button.
- **Other hosts (GPU VMs, CI)**: `services/api/scripts/litpack.py` runs the same
  service code from a terminal; see README "Run on another host".

External provisioning and deployment remain explicit user-approved actions.

## Data Stores

<!-- gen:begin arch-data-stores -->
- **Backblaze B2 (S3-compatible API)** — the only data store; there is no application database
  - Every object this app writes lives under the `litdata/` key prefix of one bucket
  - Listing, per-key metadata and presigned URLs all come from the S3 surface below
  - The primary entity is `Dataset`; one dataset is one object
<!-- gen:end arch-data-stores -->

## External Services

<!-- gen:begin arch-external-services -->
- **Backblaze B2 (S3-compatible API)** — reached only through `services/api/app/repo/`, using:
  - `put_object` — store raw sensor files, dataset records, run reports and checkpoints
  - `LitData optimize upload` — LitData writes chunks and index.json through boto3 configured with the B2 endpoint and user agent
  - `LitData streaming download` — StreamingDataLoader epochs fetch whole chunks into the local cache, and random access fetches one item's bytes with ranged GETs, both through the same boto3 configuration
  - `get_object` — one-request-per-file comparison and reading an existing raw prefix
  - `list_objects_v2` — datasets, chunk explorer, raw files and the full-bucket listing
  - `head_object` — file metadata and the /health connectivity probe
  - `presigned GET` — frame previews, chunk and checkpoint downloads
  - `delete_objects` — prefix-scoped removal of one dataset or one run
<!-- gen:end arch-external-services -->

## Trust Boundaries

See [docs/SECURITY.md](docs/SECURITY.md) for full security documentation.

- **Frontend -> API**: CORS-restricted to configured origins. `CORSMiddleware` is registered LAST in `main.py` (outermost) so it wraps every response, including uncaught-exception 500s. See [docs/RELIABILITY.md](docs/RELIABILITY.md#error-handling). A per-IP rate-limit middleware sits inner to CORS; POST, PATCH and DELETE use the tighter tier. See [docs/SECURITY.md](docs/SECURITY.md#rate-limiting).
- **API (and LitData workers) -> B2**: application key, signature v4, the sample's user agent on every boto3 client (obstore, which would drop it, is off).
- **Client -> B2**: presigned GETs only (frame previews, chunk and checkpoint downloads, bucket explorer). No browser writes.

## Data Flows

- **Create dataset**: Browser -> `POST /datasets` (202) -> job: generate items to local staging -> 32 parallel `put_object` to `raw/` -> `raw-manifest.jsonl` -> LitData `optimize` (boto3 uploads) -> `v1/chunk-*.bin` + `index.json` -> `version.json` -> `status.json` succeeded
- **New version**: `POST /datasets/{id}/versions` -> job: LitData `optimize` whose `fn` reads each item's three raw files from B2 -> `v<n>/`
- **Inspect item**: `GET .../items/{position}` -> `StreamingDataset[position]` -> two ranged GETs on the chunk (the item's offset pair, then its bytes; nothing cached) -> re-hash against the manifest -> response carries the position and the stored item's own index
- **Train**: `POST /runs` -> job: `StreamingDataLoader` (shuffled, N workers) streams chunks -> model on CUDA/MPS/CPU -> `metrics.jsonl`, `checkpoint.pt`, `report.json`
- **Benchmark**: `POST /runs` -> job: cold packed epoch over N items, then one `get_object` per raw file of those items -> `report.json`
- **Bucket explorer**: unchanged from the kit (`GET /files`, presigned download/preview, delete by key)

## Observability

- Structured JSON logging on all requests with `request_id`
- Request timing middleware (logs duration per request; also the catch-all that converts uncaught exceptions to a typed JSON 500)
- `/metrics` endpoint (Prometheus format: request count and latency; the kit's upload counters stay at zero because this sample has no upload route)
- Job progress in `status.json` per dataset and per run, plus one structured log line per finished job
- `/health` endpoint (B2 connectivity check)

## API Contract

<!-- gen:begin arch-api-contract -->
- Checked-in OpenAPI artifact: `docs/api/openapi.json`
- Export / check: `pnpm contract:export` / `pnpm contract:check`
- Generate the client seam from it: `pnpm gen:api` (drift gate: `pnpm gen:check`)
- FastAPI freshness test: `services/api/tests/test_openapi_contract.py`
- Frontend route drift test: `apps/web/src/lib/api-contract.test.ts`

The FastAPI routers and Pydantic models are the single source of truth. The
frontend's `API_CLIENT_ROUTES` registry, the `qk` query-key factory and the
shared TypeScript types are **generated** from the exported artifact by
`pnpm gen:api`, so the client cannot drift from the backend — there is no
hand-written copy left to disagree. The two contract tests are kept as a
belt-and-braces check that the generated files and the committed artifact are
still in step.

| Route | Returns | Generated client route |
| --- | --- | --- |
| `DELETE /datasets/{dataset_id}` | `DeleteResult` | `datasetDelete` |
| `DELETE /files-by-key` | `DeleteFileResponse` | `fileByKeyDelete` |
| `DELETE /files/{key}` | `DeleteFileResponse` | `legacyFileDelete` |
| `DELETE /runs/{run_id}` | `DeleteResult` | `runDelete` |
| `GET /datasets` | `DatasetList` | `datasets` |
| `GET /datasets/{dataset_id}` | `Dataset` | `dataset` |
| `GET /datasets/{dataset_id}/raw` | `RawFileList` | `datasetRaw` |
| `GET /datasets/{dataset_id}/versions/{version}/chunks` | `ChunkList` | `versionChunks` |
| `GET /datasets/{dataset_id}/versions/{version}/items/{position}` | `ItemView` | `datasetItem` |
| `GET /datasets/stats` | `DatasetStats` | `datasetStats` |
| `GET /files` | `FileMetadata[]` | `files` |
| `GET /files-by-key/detail` | `FileMetadataDetail` | `fileByKeyDetail` |
| `GET /files-by-key/download` | `FileUrlResponse` | `fileByKeyDownload` |
| `GET /files-by-key/metadata` | `FileMetadata` | `fileByKeyMetadata` |
| `GET /files-by-key/preview` | `FileUrlResponse` | `fileByKeyPreview` |
| `GET /files/{key}` | `FileMetadata` | `legacyFileMetadata` |
| `GET /files/{key}/download` | `FileUrlResponse` | `legacyFileDownload` |
| `GET /files/{key}/preview` | `FileUrlResponse` | `legacyFilePreview` |
| `GET /files/stats` | `UploadStats` | `fileStats` |
| `GET /files/stats/activity` | `DailyUploadCount[]` | `uploadActivity` |
| `GET /folders` | `FolderList` | `folders` |
| `GET /health` | `HealthStatus` | `health` |
| `GET /metrics` | — | _server-only_ |
| `GET /runs` | `RunList` | `runs` |
| `GET /runs/{run_id}` | `RunReport` | `run` |
| `GET /runs/{run_id}/checkpoint` | `PresignedUrl` | `runCheckpoint` |
| `GET /runs/device` | `DeviceInfo` | `runDevice` |
| `PATCH /datasets/{dataset_id}` | `Dataset` | `datasetUpdate` |
| `POST /datasets` | — | `datasetCreate` |
| `POST /datasets/{dataset_id}/versions` | — | `versionCreate` |
| `POST /runs` | — | `runCreate` |
<!-- gen:end arch-api-contract -->

## Canonical Files

<!-- gen:begin arch-canonical-files -->
Hand-written — this is the file to edit:

- Layered API handler: `services/api/app/runtime/`
- Service orchestration: `services/api/app/service/`
- B2 data access (repo layer): `services/api/app/repo/b2_client.py`
- Pydantic models: `services/api/app/types/` (`base.py` carries the response-model config)
- Config (pydantic-settings): `services/api/app/config/settings.py`
- Structural tests: `services/api/tests/test_structure.py`
- OpenAPI exporter: `services/api/scripts/export_openapi.py`
- Frontend API client — error policy, transport, fallback: `apps/web/src/lib/api-client.ts`
- Frontend data layer — caching, invalidation, polling: `apps/web/src/lib/queries.ts`
- Shared type barrel: `packages/shared/src/types.ts`
- Generator policy: `scripts/gen/api-gen.config.json`
- Sample manifest behind the generated docs: `docs/exec-plans/sample.json`

Generated — **never hand-edit**; change the source and re-run the command:

- `docs/api/openapi.json` — `pnpm contract:export` (source: the routers and models)
- `packages/shared/src/generated/api-types.ts` — `pnpm gen:api`
- `apps/web/src/lib/generated/api-routes.ts` — `pnpm gen:api`
- `apps/web/src/lib/generated/query-keys.ts` — `pnpm gen:api`
- The marker-delimited regions of this file, `AGENTS.md`, `README.md` and the 1 `infra/` runbooks — `pnpm gen:docs`
<!-- gen:end arch-canonical-files -->

## Core Features

<!-- gen:begin arch-core-features -->
- [Datasets](docs/features/datasets.md) — generate labeled sensor files and pack them into versioned LitData chunks
- [Chunk Explorer](docs/features/chunk-explorer.md) — browse one dataset's chunks, index and raw files
- [Item Inspector](docs/features/item-inspector.md) — read the item at any position through StreamingDataset
- [Streaming Training](docs/features/streaming-training.md) — stream batches into a small PyTorch model on CUDA, MPS or CPU
- [Read Comparison](docs/features/read-comparison.md) — time packed reads against one request per file
- [Run Reports](docs/features/run-reports.md) — counts, timings, loss, checkpoint and exactly-once check per run
- [Dashboard](docs/features/dashboard.md) — dataset totals, latest throughput and loss
- [File Browser](docs/features/file-browser.md) — browse, preview, download and delete any object in the bucket
- [Metadata Extraction](docs/features/metadata-extraction.md) — image dimensions and checksums in the file detail panel
- [Settings](docs/features/settings.md) — theme and run-form defaults
<!-- gen:end arch-core-features -->

## References

<!-- gen:begin arch-references -->
- [docs/SECURITY.md](docs/SECURITY.md) — security principles and implementation
- [docs/RELIABILITY.md](docs/RELIABILITY.md) — reliability expectations
- [AGENTS.md](AGENTS.md) — architectural invariants and agent instructions
- [infra/railway/README.md](infra/railway/README.md) — Railway delivery contract
<!-- gen:end arch-references -->
