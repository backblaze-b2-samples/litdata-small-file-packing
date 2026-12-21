# Build plan: `litdata-small-file-packing`

Scaffolded from the `vibe-coding-starter-kit` repository
(`backblaze-b2-samples/vibe-coding-starter-kit`, commit `24e8214c0370606118a54dac0173c5a751af2ff3`).
Next.js (App Router) web app plus a FastAPI backend (`services/api`), boto3 over
the B2 S3-compatible API, stateless over B2 (no database), Python 3.12.

---

## 1. Purpose

**Problem:** Robot fleets produce millions of tiny camera, lidar and telemetry files. Training straight from one object per file spends most of each epoch on per-request overhead instead of moving data into the model.

**For:** ML and robotics data engineers who keep sensor data in object storage and train on whichever host has a free GPU.

**What it does:**
- Generates labeled synthetic camera frames, lidar sweeps and telemetry under `raw/<robot>/<session>/`
- Packs those small files into LitData chunks and an index with LitData `optimize`
- Reads any single item by index through `StreamingDataset`
- Streams shuffled batches through `StreamingDataLoader` into a small PyTorch model on CUDA, MPS or CPU
- Compares packed reads against one request per file and writes a run report

**Where B2 fits:** B2 holds the raw files, the optimized chunks and the run reports in one bucket, so any host with credentials streams the same dataset version without a copy step.

Out of scope: a custom packer or format, loaders other than LitData, training to
convergence, hyperparameter tuning, model-quality claims, multi-node or
distributed training, CUDA-only code, real customer data, migration from other
storage, and any claim about B2 service limits. The cloud GPU reference run and
the large-volume cross-host comparison are human validation steps that use this
sample's CLI; they are not automated here.

Audience note: a working reference for the "too many small files" problem, built
on LitData's own packing and streaming tools configured for B2. Everything runs
on local open source software (LitData, PyTorch, boto3); B2 credentials are the
only secret. No external AI provider.

---

## 2. Architecture delta from `vibe-coding-starter-kit`

The starter kit is the ceiling. Keep its spine (Next.js + shadcn/ui + TanStack
Query + FastAPI layered `types -> config -> repo -> service -> runtime`,
list cache, rate limit, health, presign, hermetic tests, agent-doc checks, the
`B2_*` settings contract in `app/config/b2_required_vars.json`). Reframe the
domain from "upload and browse files" to "generate, pack, inspect, stream, train,
compare".

### KEEP (as-is or near as-is)
- Whole `apps/web` chrome: `components/layout/**` (sidebar, header, health
  banner, theme provider, command palette), `components/ui/**` (generated, never
  edited), `components/design/**` and the `/design` page, `lib/**` plumbing
  (api-client, queries, query-client, refresh-context, theme preference, utils).
- **Bucket explorer (non-negotiable keep):** `/files` route,
  `apps/web/src/app/files/**`, `components/files/**`, and the whole `/files*`
  API (`runtime/files.py`, `service/files.py`, `repo/b2_client.py`,
  `repo/b2_object.py`, `repo/list_cache.py`). Full-bucket browse stays.
- `service/metadata.py` and its tests: it powers the bucket explorer's detail
  panel (PNG frames get dimensions; `.npy`/`.json`/`.bin` get size and checksum).
- FastAPI spine: `main.py`, `index.py`, `app/config/**`, `runtime/health.py`,
  `runtime/metrics.py`, `runtime/ratelimit.py`, `repo/counter.py`, `types/**`,
  the hermetic test harness (`tests/conftest.py`), `live_tests/` layout and the
  `pnpm test:live:b2` opt-in flag pattern.
- Settings page and `components/settings/**` (light rewrite: demo preferences
  become run-form defaults; theme stays). It is the in-repo exemplar for form UX.
- `scripts/**`, `.github/workflows/ci.yml`, `infra/railway/**`, agent shims
  (`AGENTS.md`, `CLAUDE.md`, `GEMINI.md`, `.github/copilot-instructions.md`):
  rename and regenerate only.

### TRIM (remove from starter)
- **Upload feature:** `/upload` route, `components/upload/**`,
  `lib/upload-*.ts` and their tests, `runtime/upload.py`, `service/upload.py`,
  `repo/b2_upload.py`, `types/upload.py`, upload tests, `e2e/upload.spec.ts`,
  `docs/features/file-upload.md`, the `/upload/*` routes in the OpenAPI
  contract and `API_CLIENT_ROUTES`. Sensor data arrives from the generator or an
  existing raw prefix, not from a browser drop zone, so the drop zone would be a
  dead end in this workflow. Replace the e2e spec with a datasets smoke spec.
- Dashboard widgets that assume generic uploads (`upload-chart.tsx`,
  `recent-uploads-table.tsx`, upload-centric `stats-cards.tsx` content): rewrite
  in place for dataset and run stats (below), do not keep upload copy.
- `infra/vercel/**`, `apps/web/vercel.json` and the Vercel deploy button: the
  API imports PyTorch and LitData and runs multi-minute background jobs, which
  do not fit a serverless Function size or duration limit. `deployment_targets`
  is `["railway"]` plus local. If a kit gate hard-requires the Vercel contract,
  the builder may keep the web-only Vercel contract and record the deviation.
- Starter history under `docs/exec-plans/completed/*` and `active/*` (only
  `.gitkeep` files survive); this plan lands at
  `docs/exec-plans/completed/initial-scaffold.md`.

### ADD (new for this sample)
- **Primary entity `Dataset`:** one synthetic (or existing) raw sensor corpus
  plus its LitData optimized versions. State lives in B2 objects only.
- **`app/repo/litdata_storage.py`** (the B2 <-> LitData boundary; the only
  module that imports `litdata` besides the training service):
  - `storage_options()` returns the dict passed to LitData `optimize`,
    `StreamingDataset` and `StreamingDataLoader`: `endpoint_url` derived from
    `settings.b2_endpoint` (itself derived from `B2_REGION`), the two key
    settings, `region_name`, and `config=botocore.config.Config(user_agent_extra="b2ai-litdata-small-file-packing", retries=...)`.
  - `dataset_uri(dataset_id, version)` returns
    `s3://<bucket>/<root>optimized/<dataset_id>/v<n>`.
  - `force_boto3_transport()`: LitData can shell out to `s5cmd` when that binary
    is present, which would bypass the user agent. The builder confirms the
    pinned version's switch (environment variable or option) and sets it so
    every LitData request goes through boto3 with the config above.
- **`app/repo/b2_bulk.py`:** concurrent `put_object` / `get_object` /
  paginated listing for raw files through the sample's one UA-tagged client
  (`repo/b2_client.py::get_s3_client`), with a botocore `before-send` counter so
  the per-object comparison reports an exact request count.
- **`app/service/sensors.py`:** deterministic, seeded synthetic generator. One
  item = one timestep = three files:
  - `frame.png` 32x32 RGB camera frame (a bright blob whose position encodes the label),
  - `lidar.npy` 256x4 float32 sweep (a point cluster at the label's bearing),
  - `telemetry.json` (speed, yaw rate, battery, 8 IMU values, label-correlated yaw).
  - Four labels: `clear`, `obstacle_left`, `obstacle_ahead`, `obstacle_right`.
  - Keys: `raw/<robot>/<session>/<item:07d>.{png,npy,json}` with
    `robot` = `<dataset_id>-r01`, `<dataset_id>-r02`, ... and `session` = `s001`, `s002`, ...
  - Writes the raw manifest to `optimized/<dataset_id>/raw-manifest.jsonl` (item index, three keys, label,
    sha256 over the three files' bytes in fixed order). Each file is a few KB
    (about 3 KB, 4 KB and 0.4 KB).
- **`app/service/packing.py`:** wraps LitData `optimize(fn=..., inputs=..., output_dir=dataset_uri, chunk_bytes=..., num_workers=..., storage_options=...)`.
  `fn` returns `{"index", "frame" (uint8 tensor or PIL image), "lidar" (np.ndarray), "telemetry" (np.ndarray float32), "label" (int), "sha256" (str)}`.
  Input source: `local` (default, the generator's staging directory on the same
  host) or `b2` (reads an existing raw prefix through `b2_bulk`, the real
  "convert a small-file bucket" case). Writes `optimized/<id>/v<n>/` chunks plus
  LitData's `index.json`, then `optimized/<id>/v<n>/version.json`
  (chunk_bytes, chunk count, item count, bytes, LitData version, created_at).
- **`app/service/streaming.py`:** `StreamingDataset(input_dir=dataset_uri, storage_options=..., cache_dir=..., shuffle=...)`
  for random access (`ds[i]`) and `StreamingDataLoader(ds, batch_size, num_workers, shuffle=True)`
  for epochs. `epoch_digest()` streams one full epoch and returns per-item
  `(index, sha256)` so callers prove each item is read exactly once (count equals
  item count, set size equals item count, every recomputed sha256 matches the raw
  manifest). Cache directory: `LITDATA_CACHE_DIR` (default a temp dir under the
  app's `.local/`), cleared before each benchmarked epoch so the read time is a
  cold read.
- **`app/service/model.py` + `app/service/training.py`:** a small fused model
  (tiny CNN over the frame, a PointNet-style shared MLP + max-pool over lidar, an
  MLP over telemetry, concatenated into a 4-way classifier, well under 1 M
  parameters). `pick_device()` returns the first available of CUDA, then MPS,
  then CPU (CPU default, never GPU-required). `train()` runs a bounded loop
  (`max_steps` or one short epoch), records per-step loss, items/s, epoch time,
  device and GPU utilization when CUDA exposes it (`torch.cuda.utilization()`,
  else `null`), saves `checkpoint.pt` (state dict + config).
- **`app/service/benchmark.py`:** read-only comparison on the same N items:
  (a) packed: one cold `StreamingDataLoader` epoch; (b) per object: one
  `get_object` per raw file through `b2_bulk` at a chosen concurrency. Records
  items, bytes, requests, epoch read time and items/s for each side. Packed
  request count: the builder instruments LitData's downloads (count of chunk and
  index fetches observed in the cache, plus ranged parts if the pinned version
  uses multipart downloads) and labels the number with its method in the
  report. No claims about B2 limits in copy: numbers are "measured on this run".
- **`app/service/reports.py`:** writes `reports/<run-id>/report.json`
  (dataset, version, kind, host, device, LitData/torch versions, item count,
  chunk count, epoch read time, training epoch time, items/s, request counts,
  loss curve summary, exactly-once result), `metrics.jsonl` (step, loss) and,
  for training runs, `checkpoint.pt`. Uploaded with the sample's UA-tagged client.
- **`app/service/datasets.py` + `app/service/jobs.py`:** dataset CRUD and job
  orchestration. Long work (generate + upload + optimize, new version, train,
  benchmark) runs in an in-process background worker (FastAPI `BackgroundTasks`
  or a small thread pool) and writes progress to
  `optimized/<id>/status.json` or `reports/<run-id>/status.json`; the UI polls
  with TanStack Query `refetchInterval`. Single-process deployment (local,
  Railway) is assumed and documented in `docs/RELIABILITY.md`.
- **`app/runtime/datasets.py`, `app/runtime/runs.py`** routers (section 3).
- **`services/api/scripts/litpack.py`** CLI (thin, calls the service layer, no
  logic of its own) for the human validation steps on other hosts:
  `generate`, `optimize`, `inspect --index N`, `train`, `benchmark`, each with
  `--dataset`, `--version`, `--items`, `--chunk-bytes`, `--num-workers`,
  `--batch-size`, `--max-steps`, and `--report` (upload a run report). The same
  training code runs on CPU, MPS or CUDA. Documented in README "Run on another host".
- Web:
  - `app/datasets/page.tsx` (list + create dialog),
  - `app/datasets/[id]/page.tsx` (detail: overview, versions, **chunk explorer**,
    **item inspector**, edit, delete, run panel, runs table),
  - `app/runs/page.tsx` (all runs) and `app/runs/[id]/page.tsx` (report: loss
    chart, metrics cards, packed vs per-object comparison bars, exactly-once
    badge, checkpoint download via presigned GET),
  - components under `components/datasets/**` and `components/runs/**`, queries
    in `lib/queries.ts`, routes in `lib/api-client.ts`.
- **Sample-specific asset explorer (mandatory ADD): the chunk explorer** on the
  dataset detail page. Scoped to this dataset's own folders only: per version,
  the `chunk-*.bin` files, `index.json` and `version.json` under
  `optimized/<id>/v<n>/` (size, item range per chunk from the index, download),
  plus a "Raw files" tab that pages through `raw/<robot>/<session>/` keys of
  this dataset (preview a frame PNG via presigned GET). The **item inspector**
  beside it reads any item by index through `StreamingDataset` (random access)
  and renders the frame, a top-down lidar scatter (Recharts), telemetry values,
  label and a checksum-match badge.

> Bucket-explorer tension note: none. The full-bucket explorer stays at `/files`;
> the chunk explorer is additive and scoped.

Sidebar nav: Dashboard, Datasets, Runs, Files, Settings, plus the Design System
utility link.

Dashboard (`/`): stat cards (datasets, items, chunks, stored bytes under the
sample root), last run items/s and device, packed vs per-object read time from
the latest benchmark, recent runs table, loss chart of the latest training run.

### Data layout in B2 (all under one configurable root, default `litdata/`)

```
<root>raw/<robot>/<session>/<item>.png|.npy|.json   # small raw files (one object per file)
<root>optimized/<dataset_id>/dataset.json           # Dataset record: name, description, robots,
                                                    #   sessions, item_count, seed, raw source, versions[]
<root>optimized/<dataset_id>/raw-manifest.jsonl     # index, keys, label, sha256 per item
<root>optimized/<dataset_id>/status.json            # current job progress
<root>optimized/<dataset_id>/v<n>/chunk-*.bin       # LitData chunks
<root>optimized/<dataset_id>/v<n>/index.json        # LitData index
<root>optimized/<dataset_id>/v<n>/version.json      # chunk_bytes, counts, LitData version
<root>reports/<run-id>/report.json|metrics.jsonl|checkpoint.pt|status.json
```

Each dataset owns distinct robot ids (`<dataset_id>-r01`, `<dataset_id>-r02`), keeping
`raw/<robot>/<session>/` as the workflow defines it and still prefix-deletable
per dataset (`<root>raw/<dataset_id>-r`). `SAMPLE_ROOT_PREFIX` (optional,
default `litdata/`) must sit inside `ALLOWED_KEY_PREFIX` when that is set; the
README documents a B2 application key restricted to the bucket with
`namePrefix=litdata/`, which covers all three sample prefixes.

---

## 3. B2 surface (S3-compatible API only, no b2-native)

| Operation | Where | Why |
|---|---|---|
| `put_object` | `b2_bulk` raw upload, dataset/status/report writes | store raw sensor files, records, reports, checkpoints |
| LitData upload (boto3 `upload_file` / `put_object` inside `optimize`) | `packing.py` via `storage_options` | write chunks and `index.json` |
| LitData download (boto3 `download_file` / `get_object` inside `StreamingDataset`) | `streaming.py` via `storage_options` | stream chunks into the local cache |
| `get_object` | per-object benchmark, raw-source optimize, record reads | one-request-per-file comparison, read records |
| `list_objects_v2` (paginated) | datasets list, chunk explorer, raw tab, bucket explorer, stats | enumerate the sample's prefixes and the whole bucket |
| `head_object` | file detail, `/health` probe | metadata, connectivity |
| presigned GET | frame preview, chunk and checkpoint download, bucket explorer | browser downloads without proxying bytes |
| `delete_objects` / `delete_object` | dataset delete, run delete, bucket explorer delete | prefix-scoped removal only |

No b2-native call anywhere. **User agent on every request:** the sample's own
clients use the kit's `get_s3_client()` with
`user_agent_extra="b2ai-litdata-small-file-packing"`; LitData's internal client
receives the same `Config` through `storage_options["config"]`. **Before
building, the builder confirms in the pinned LitData version** (read its
`litdata/streaming/client.py` and the `optimize` writer path) that
`endpoint_url` and `config` in `storage_options` reach the boto3 client for both
`optimize` and `StreamingDataset`, and that `s5cmd` is disabled. A unit test
asserts the constructed LitData client's `meta.config.user_agent_extra` and
`meta.endpoint_url`; the live test asserts the User-Agent header on a real
request. If the pinned version cannot carry the config on either path, the
README documents the limitation and the sample-owned report-upload client still
sets the token. Deletes are always scoped to one dataset's or one run's prefix.

### API endpoints (recorded once; routers and Pydantic models implement this, `pnpm gen:api` derives the web seam)

Kept unchanged from the kit: `GET /health`, `GET /metrics`, and every `/files*`
route (bucket explorer). Removed: `POST /upload/presign`, `POST /upload/verify`.

| Path | Method | Request model | Response model |
|---|---|---|---|
| `/datasets` | GET | query `cursor?`, `limit?` | `DatasetList` (`items: Dataset[]`, `next_cursor`) |
| `/datasets` | POST | `DatasetCreate` (`name`, `description?`, `source: "synthetic"\|"b2"`, `item_count`, `robots`, `sessions_per_robot`, `seed`, `raw_prefix?` (b2 source only), `chunk_bytes`, `optimize_workers`) | `Dataset` (status `queued`), 202 |
| `/datasets/stats` | GET | none | `DatasetStats` (`datasets`, `items`, `chunks`, `bytes`, `latest_run: RunSummary?`, `latest_benchmark: BenchmarkSummary?`) |
| `/datasets/{dataset_id}` | GET | none | `Dataset` (record + `versions: DatasetVersion[]` + `status: JobStatus`) |
| `/datasets/{dataset_id}` | PATCH | `DatasetUpdate` (`name?`, `description?`) | `Dataset` |
| `/datasets/{dataset_id}` | DELETE | none | `DeleteResult` (`deleted_objects`) |
| `/datasets/{dataset_id}/versions` | POST | `VersionCreate` (`chunk_bytes`, `optimize_workers`) | `DatasetVersion` (status `queued`), 202 |
| `/datasets/{dataset_id}/versions/{version}/chunks` | GET | none | `ChunkList` (`chunks: ChunkInfo[]` with key, size, first/last item, `index_key`, `version_key`) |
| `/datasets/{dataset_id}/raw` | GET | query `cursor?`, `limit?` | `RawFileList` (`items: RawFile[]`, `next_cursor`) |
| `/datasets/{dataset_id}/versions/{version}/items/{index}` | GET | none | `ItemView` (`index`, `label`, `frame_png_base64`, `lidar_xy: [number, number][]`, `telemetry: Record<string, number>`, `sha256`, `checksum_ok`) |
| `/runs` | GET | query `dataset_id?` | `RunList` (`items: RunSummary[]`) |
| `/runs` | POST | `RunCreate` (`dataset_id`, `version`, `kind: "train"\|"benchmark"`, `batch_size`, `num_workers`, `max_steps`, `full_epoch`, `per_object_concurrency`, `benchmark_items`) | `RunSummary` (status `queued`), 202 |
| `/runs/{run_id}` | GET | none | `RunReport` (report fields + `status: JobStatus` + `loss: LossPoint[]`) |
| `/runs/{run_id}/checkpoint` | GET | none | `PresignedUrl` |
| `/runs/{run_id}` | DELETE | none | `DeleteResult` |

---

## 4. Key features

- **Datasets:** generate a labeled synthetic sensor corpus (or point at an
  existing raw prefix) and pack it with LitData `optimize` into versioned chunks on B2.
- **Chunk explorer and item inspector:** browse one dataset's chunks, index and
  raw files, and read any item by index through `StreamingDataset`.
- **Streaming training:** stream shuffled batches with `StreamingDataLoader`
  into a small fused PyTorch model on CUDA, MPS or CPU, saving a checkpoint and loss metric.
- **Read comparison:** time one cold packed epoch against one request per raw
  file on the same items, with request counts.
- **Run reports:** every run writes `reports/<run-id>/` with counts, timings,
  device, versions and the exactly-once check; a CLI reproduces runs on other hosts.

### External API provider

None. Every feature is `deployment: local`:

| Feature | provider/model | deployment | est. cost per demo run | key env var |
|---|---|---|---|---|
| Synthetic generator | in-repo NumPy/Pillow | local | $0 (B2 storage and transactions only) | none |
| Packing | LitData `optimize` | local | $0 | none |
| Item inspector / streaming | LitData `StreamingDataset` / `StreamingDataLoader` | local | $0 | none |
| Training | PyTorch small fused model | local | $0 | none |
| Read comparison | LitData + boto3 | local | $0 | none |

Training follows the hard rule: CPU default, auto-detect CUDA, then Apple MPS,
then CPU at runtime. LitData itself is device-agnostic; the model and the loop
use `pick_device()`. If an op lacks MPS support in the pinned torch, set
`PYTORCH_ENABLE_MPS_FALLBACK=1` in the training entry point and note it.

### Primary-entity lifecycle: `Dataset`

| Verb | UI | API |
|---|---|---|
| create | "New dataset" dialog on `/datasets` | `POST /datasets` (+ `POST .../versions` to add a version) |
| read | list, detail, chunk explorer, raw tab, item inspector | `GET /datasets*`, `.../chunks`, `.../raw`, `.../items/{index}` |
| edit | edit form on the detail page (name, description) | `PATCH /datasets/{id}` |
| delete | danger-zone confirm on the detail page | `DELETE /datasets/{id}` (prefix-scoped: dataset record, versions, its raw robots, its runs) |
| run | run panel on the detail page (train or benchmark), results on `/runs/[id]` | `POST /runs` |

All five verbs are built: **`omitted_ui_verbs: []`**. Editing `item_count`,
`seed` or `chunk_bytes` in place is not offered because the data is immutable
once packed; a different chunk size is a new version (create), which keeps old
reports reproducible.

### Form UX conventions

**Create dataset** (selectors for finite sets; safe defaults surfaced as
placeholder / `FormDescription` guidance only, never an autofill button; model
on `components/settings/settings-form.tsx`):
- `name` (text, 2 to 50 chars, slugified to `dataset_id`; placeholder "warehouse-fleet-a"),
- `description` (optional textarea),
- `source`: `RadioGroup` `synthetic` | `b2` (guidance: "synthetic needs no data"),
- `item_count`: `Select` 500 | 2,000 | 10,000 | 50,000 (guidance: "2,000 items = 6,000 small files, a few minutes on a laptop"),
- `robots`: `Select` 1 | 2 | 4 | 8 (guidance 2),
- `sessions_per_robot`: `Select` 1 | 2 | 4 (guidance 2),
- `seed`: number input (guidance 7),
- `raw_prefix`: text, shown only for `source=b2`, validated to sit inside the sample root,
- `chunk_bytes`: `Select` 4MB | 16MB | 64MB (guidance 16MB),
- `optimize_workers`: `Select` 1 | 2 | 4 (guidance 2).

**Edit dataset** (pre-filled with the real record, no default hints): `name`,
`description`. No finite fields.

**New version** dialog: `chunk_bytes` and `optimize_workers` selectors as above.

**Run** form: `kind` segmented control `train` | `benchmark`; `batch_size`
`Select` 32 | 64 | 128 (guidance 64); `num_workers` `Select` 0 | 2 | 4
(guidance 2; note that 0 is the safe macOS fallback); `max_steps` `Select`
50 | 200 | 1,000 (guidance 200) with a `full_epoch` `Switch`;
`per_object_concurrency` `Select` 8 | 32 | 64 (benchmark only, guidance 32);
`benchmark_items` `Select` 500 | 2,000 | all (guidance 2,000). Detected device
shown read-only.

---

## 5. Doc transforms

- **Rewrite:** `README.md` (generated regions via `pnpm gen:docs` plus hand
  sections: Quick start, Run on another host (CLI), Correctness evidence table
  filled from the live test output, User-agent propagation finding, B2 key
  scoped to `litdata/`, Human validation checklist naming the cross-host and
  cloud GPU reference run measurements to record, License table), `PRODUCT.md`,
  `ARCHITECTURE.md`, `docs/app-workflows.md`, `docs/RELIABILITY.md`
  (background jobs, single process, cache directory, cold vs warm reads),
  `docs/SECURITY.md` (scoped key, prefix-scoped deletes, raw-prefix validation),
  `docs/features/dashboard.md`, `docs/features/settings.md` (light),
  `docs/features/file-browser.md` (bucket explorer, keep),
  `docs/features/metadata-extraction.md` (keep, mention sensor file types),
  `docs/verification.md`, `docs/dev-workflows.md` (live test command, torch
  install note).
- **Delete:** `docs/features/file-upload.md`.
- **New stubs** (from `docs/features/_template.md`): `datasets.md`,
  `chunk-explorer.md`, `item-inspector.md`, `streaming-training.md`,
  `read-comparison.md`, `run-reports.md`.
- **Regenerate:** `docs/api/openapi.json` (`pnpm contract:export`), the web seam
  (`pnpm gen:api`), and generated doc regions (`pnpm gen:docs`).
- **License:** README table: LitData Apache-2.0, boto3 Apache-2.0, PyTorch
  BSD-3-Clause, NumPy BSD-3-Clause; data is the sample's synthetic generator (no
  third-party dataset).
- **Related:** README links `webdataset-streaming-pytorch-training` (the
  WebDataset alternative) and LitData (https://github.com/Lightning-AI/litData).

### Declared identity: `docs/exec-plans/sample.json`

The sample tree does not exist until the builder copies the kit, so the builder
writes this file **verbatim as its first act after copying**, before any
`pnpm gen:docs` run (it replaces the kit's file):

```json
{
  "$schema": "../../scripts/gen/sample.schema.json",
  "schema_version": 1,
  "name": "LitData Small File Packing",
  "slug": "litdata-small-file-packing",
  "package_scope": "@litdata-small-file-packing",
  "purpose": "Pack millions of small robot camera, lidar and telemetry files into LitData chunks on Backblaze B2, then read items by index and stream shuffled batches into a small PyTorch model on any host.",
  "tagline": "Turn a small-file sensor bucket into streamable LitData chunks and train from it anywhere.",
  "primary_entity": { "schema": "Dataset", "singular": "dataset", "plural": "datasets" },
  "features": [
    { "title": "Datasets", "route": "/datasets", "doc": "docs/features/datasets.md", "summary": "generate labeled sensor files and pack them into versioned LitData chunks", "workflow_heading": "Create and Pack a Dataset" },
    { "title": "Chunk Explorer", "route": "/datasets/[id]", "doc": "docs/features/chunk-explorer.md", "summary": "browse one dataset's chunks, index and raw files" },
    { "title": "Item Inspector", "route": "/datasets/[id]", "doc": "docs/features/item-inspector.md", "summary": "read any item by index through StreamingDataset", "workflow_heading": "Inspect Items by Index" },
    { "title": "Streaming Training", "route": "/runs", "doc": "docs/features/streaming-training.md", "summary": "stream batches into a small PyTorch model on CUDA, MPS or CPU", "workflow_heading": "Train from Streamed Batches" },
    { "title": "Read Comparison", "route": "/runs", "doc": "docs/features/read-comparison.md", "summary": "time packed reads against one request per file", "workflow_heading": "Compare Packed and Per-File Reads" },
    { "title": "Run Reports", "route": "/runs/[id]", "doc": "docs/features/run-reports.md", "summary": "counts, timings, loss, checkpoint and exactly-once check per run" },
    { "title": "Dashboard", "route": "/", "doc": "docs/features/dashboard.md", "summary": "dataset totals, latest throughput and loss", "workflow_heading": "View Dashboard" },
    { "title": "File Browser", "route": "/files", "doc": "docs/features/file-browser.md", "summary": "browse, preview, download and delete any object in the bucket", "workflow_heading": "Browse the Bucket" },
    { "title": "Metadata Extraction", "route": null, "doc": "docs/features/metadata-extraction.md", "summary": "image dimensions and checksums in the file detail panel" },
    { "title": "Settings", "route": "/settings", "doc": "docs/features/settings.md", "summary": "theme and run-form defaults", "workflow_heading": "Change Preferences" }
  ],
  "b2_surface": [
    { "operation": "put_object", "why": "store raw sensor files, dataset records, run reports and checkpoints" },
    { "operation": "LitData optimize upload", "why": "LitData writes chunks and index.json through boto3 configured with the B2 endpoint and user agent" },
    { "operation": "LitData streaming download", "why": "StreamingDataset fetches chunks into its local cache through the same boto3 configuration" },
    { "operation": "get_object", "why": "one-request-per-file comparison and reading an existing raw prefix" },
    { "operation": "list_objects_v2", "why": "datasets, chunk explorer, raw files and the full-bucket listing" },
    { "operation": "head_object", "why": "file metadata and the /health connectivity probe" },
    { "operation": "presigned GET", "why": "frame previews, chunk and checkpoint downloads" },
    { "operation": "delete_objects", "why": "prefix-scoped removal of one dataset or one run" }
  ],
  "b2_key_prefix": "litdata/",
  "stack": {
    "web": "Next.js 16, React 19, Tailwind v4, shadcn/ui, TanStack Query, Recharts",
    "api": "FastAPI, Python 3.12, LitData, PyTorch, NumPy, boto3, Pydantic v2, Pillow",
    "storage": "Backblaze B2 (S3-compatible API)",
    "package_manager": "pnpm workspaces"
  },
  "deployment_targets": ["railway"],
  "env_vars": [
    { "name": "B2_APPLICATION_KEY_ID", "required": true, "secret": true, "note": "B2 application key ID (**keyID** in the B2 console); scope it to the bucket with name prefix `litdata/`" },
    { "name": "B2_APPLICATION_KEY", "required": true, "secret": true, "note": "B2 application key (**applicationKey**), shown once at creation" },
    { "name": "B2_BUCKET_NAME", "required": true, "secret": false, "note": "bucket unique name (**Bucket Unique Name** in the B2 console)" },
    { "name": "B2_REGION", "required": true, "secret": false, "note": "the region inside the bucket's **Endpoint** (`s3.<region>.backblazeb2.com`); the S3 endpoint is derived from it" },
    { "name": "B2_PUBLIC_URL_BASE", "required": false, "secret": false, "note": "public object base URL, when the bucket is public" },
    { "name": "SAMPLE_ROOT_PREFIX", "required": false, "secret": false, "note": "root key prefix for raw files, optimized datasets and reports (default `litdata/`)" },
    { "name": "LITDATA_CACHE_DIR", "required": false, "secret": false, "note": "local directory for LitData's chunk cache (default under `.local/`)" },
    { "name": "NEXT_PUBLIC_API_URL", "required": false, "secret": false, "note": "separate-origin deploys only; Next.js inlines it at build time" }
  ],
  "attribution_token": "b2ai-litdata-small-file-packing",
  "repo": { "org": "backblaze-b2-samples", "name": "litdata-small-file-packing" },
  "screenshots": []
}
```

If a kit check rejects a field value (for example a feature route with a
dynamic segment), the builder adjusts that value minimally and records it as a deviation.

---

## 6. Rename table (`vibe-coding-starter-kit` -> `litdata-small-file-packing`)

Grep the three case variants and the attribution token across the tree (33
files hit in the kit), replace, then hand-fix prose.

| Kind | From | To |
|---|---|---|
| kebab / repo slug, Railway service names, CI workflow names | `vibe-coding-starter-kit` | `litdata-small-file-packing` |
| pnpm scope | `@vibe-coding-starter-kit/web`, `@vibe-coding-starter-kit/shared` | `@litdata-small-file-packing/web`, `@litdata-small-file-packing/shared` |
| Title Case / `APP_NAME` (`lib/app-config.ts`) | `Vibe Coding Starter Kit` | `LitData Small File Packing` |
| `APP_DESCRIPTION` | starter copy | `Pack small sensor files into LitData chunks on Backblaze B2 and stream them into PyTorch training` |
| `API_TITLE` (derived from `APP_NAME`) | `Vibe Coding Starter Kit API` | `LitData Small File Packing API` |
| snake (Python ids, if any) | `vibe_coding_starter_kit` | `litdata_small_file_packing` |
| S3 `user_agent_extra` (`repo/b2_client.py`) and LitData `storage_options["config"]` | `b2ai-oss-start` | `b2ai-litdata-small-file-packing` |
| `utm_content` (sidebar and README Backblaze links) | `b2ai-oss-start` | `b2ai-litdata-small-file-packing` |
| `localStorage` namespace, CORS rule id | derived from slug | derived from `litdata-small-file-packing` (via `sample.json` / `APP_SLUG`) |
| `repo` | `backblaze-b2-samples/vibe-coding-starter-kit` | `backblaze-b2-samples/litdata-small-file-packing` |

Env vars: the kit already ships the standard names (`B2_APPLICATION_KEY_ID`,
`B2_APPLICATION_KEY`, `B2_BUCKET_NAME`, `B2_REGION`, optional
`B2_PUBLIC_URL_BASE`) with the endpoint derived from `B2_REGION`; keep them.
`.env.example` keeps `B2_PUBLIC_URL_BASE` commented and adds commented
`SAMPLE_ROOT_PREFIX` and `LITDATA_CACHE_DIR`.

---

## 7. Dependencies

`services/api/requirements.txt` keeps the kit's lower-bound-only convention
(enforced by `tests/test_dependency_lock.py`); the exact versions live in
`requirements.lock`, regenerated per `docs/dev-workflows.md`. Add:
- `litdata>=<latest stable at build time>` (builder records the exact version in
  the README and the run report; confirm the `storage_options`, `optimize`,
  `StreamingDataset`, `StreamingDataLoader` signatures in that version),
- `torch>=2.4` (CPU/MPS arm64 wheels; no torchvision: frames decode with Pillow),
- `numpy>=1.26`.
Remove nothing still used (`Pillow`, `pypdf` stay for the bucket explorer
detail panel unless `pypdf` becomes unused, in which case drop it).
Pin the lock so a clean install reproduces the tested resolution.

---

## 8. Tests

**Hermetic (inside `pnpm verify`, no network):**
- Structure tests extended: `litdata` imported only in `repo/litdata_storage.py`
  and the service modules that need it; `torch` only in `service/model.py`,
  `service/training.py`, `service/streaming.py`; boto3 only in `repo/`.
- Generator: deterministic output for a seed, label learnability sanity (blob
  position and lidar bearing agree with the label), checksum stability.
- LitData round trip on a local directory: `optimize` into a temp dir,
  `StreamingDataset` random access returns the right item and checksum,
  `StreamingDataLoader` with `num_workers=2` yields every index exactly once.
- `storage_options()`: endpoint derived from `B2_REGION`, the constructed LitData
  S3 client carries `user_agent_extra="b2ai-litdata-small-file-packing"`.
- Training: 30 CPU steps on a few hundred local items, loss at the end below
  loss at the start (averaged over windows), checkpoint loads into a fresh model.
- Datasets/runs service with the repo boundary mocked; OpenAPI contract and
  `api-contract.test.ts` updated; datasets e2e smoke replaces the upload spec.

**Live (opt-in, real B2 test bucket, local CPU):** `live_tests/test_litdata_b2.py`
behind the kit's live flag. Defaults to 10,000 items (30,000 small files),
`LIVE_ITEMS` overrides. Steps: generate and upload raw files, `optimize` into
`<root>optimized/live-<run>/v1`, assert item count and chunk count against
`index.json`, random access on 20 random indices with checksum match, one full
`StreamingDataLoader` epoch with `num_workers=2` hashing every item (exactly once,
all checksums match), a short CPU training run (loss decreases, checkpoint and
`metrics.jsonl` exist in `reports/<run-id>/`), a valid `report.json` schema, a
benchmark run on 2,000 items with request counts on both sides, and a User-Agent
header assertion. Cleans up only its own `live-<run>` dataset and run prefixes.
The README "Correctness evidence" table records the numbers from that run.

---

## 9. Build order

1. Start from the starter-kit tree, write `docs/exec-plans/sample.json` from
   section 5 and apply the rename table (section 6).
2. Confirm LitData endpoint and user-agent propagation for `optimize` and
   streaming in the pinned version (section 3) and record the finding.
3. Remove upload; keep the bucket explorer and the app shell (section 2).
4. Add the repo, service and runtime modules, the CLI and background jobs
   (sections 2 and 3).
5. Build the web pages: datasets list and create, dataset detail with chunk
   explorer, item inspector, edit, delete and run panel; runs list and report;
   dashboard (form UX from section 4).
6. Pin dependencies (section 7), write the docs, and regenerate the OpenAPI
   contract, the web seam and the doc regions.
7. `pnpm verify` passes and the three B2 standards hold.

## Third-party licenses

license: LitData | Apache-2.0 | https://github.com/Lightning-AI/litdata | disclose
license: boto3 | Apache-2.0 | https://github.com/boto/boto3 | disclose
license: PyTorch | BSD-3-Clause | https://github.com/pytorch/pytorch | disclose
license: BridgeData V2 | CC-BY-4.0 | https://rail-berkeley.github.io/bridgedata/ | disclose
