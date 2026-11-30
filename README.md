<!-- last_verified: 2026-11-28 -->
<!-- gen:begin readme-header -->
# LitData Small File Packing

Turn a small-file sensor bucket into streamable LitData chunks and train from it anywhere. Pack millions of small robot camera, lidar and telemetry files into LitData chunks on Backblaze B2, then read any item by position and stream shuffled batches into a small PyTorch model on any host.

Built for developers and AI coding agents: the scaffolding, the storage
wiring and the agent-facing docs are already done, so you start on your
app's own features instead of rebuilding the same shell. Storage is
**[Backblaze B2](https://www.backblaze.com/sign-up/ai-cloud-storage?utm_source=github&utm_medium=referral&utm_campaign=ai_artifacts&utm_content=b2ai-litdata-small-file-packing)**, integrated through the S3-compatible API.

**What you get out of the box:**
- Full-stack dashboard UI (Next.js 16, React 19, Tailwind v4, shadcn/ui, TanStack Query, Recharts)
- Datasets — generate labeled sensor files and pack them into versioned LitData chunks
- Chunk Explorer — browse one dataset's chunks, index and raw files
- Item Inspector — read the item at any position through StreamingDataset
- Streaming Training — stream batches into a small PyTorch model on CUDA, MPS or CPU
- Read Comparison — time packed reads against one request per file
- Run Reports — counts, timings, loss, checkpoint and exactly-once check per run
- Dashboard — dataset totals, latest throughput and loss
- File Browser — browse, preview, download and delete any object in the bucket
- Metadata Extraction — image dimensions and checksums in the file detail panel
- Settings — theme and run-form defaults
- Backend with a strict layered architecture and structural tests (FastAPI, Python 3.12, LitData, PyTorch, NumPy, boto3, Pydantic v2, Pillow)
- Agent-optimized docs — your AI coding agent can read the repo and start contributing immediately
<!-- gen:end readme-header -->

<!-- gen:begin readme-screenshots -->
## What it looks like

**Dashboard**: dataset, item and chunk totals, the latest throughput and packed-vs-per-file read time, the latest loss curve and recent runs.

![Dashboard with dataset totals, throughput, read comparison and the latest training loss](docs/images/dashboard.png)

**Datasets**: every sensor corpus in the bucket with its source, item count, packed versions and status.

![Datasets list with source, item count, versions and status](docs/images/datasets.png)

**Dataset detail**: packed versions, the chunk explorer, and the item inspector reading one camera frame, lidar sweep and telemetry record by position with a checksum check.

![Dataset detail with versions, chunk explorer and an item read through StreamingDataset](docs/images/dataset-detail.png)

**Runs**: every training and read-comparison run with its device, throughput and final loss.

![Runs list with kind, device, throughput and final loss](docs/images/runs.png)

**Training run**: throughput, the exactly-once check and the loss curve of a model trained by streaming batches from B2.

![Training run report with exactly-once check and loss curve](docs/images/run-train.png)

**Read comparison**: a cold packed epoch against one GET per raw file on the same 2,000 items, with request counts and read times.

![Benchmark run comparing packed LitData reads with one GET per file](docs/images/run-benchmark.png)
<!-- gen:end readme-screenshots -->

## How it works

Robot fleets write millions of tiny files: a camera frame, a lidar sweep and a
telemetry record per timestep, each a few KB. Training straight from one object
per file spends most of each epoch on per-request overhead. This sample keeps
the raw files as they are and adds a packed copy next to them with
[LitData](https://github.com/Lightning-AI/litData)'s own tools:

1. **Generate** a labeled synthetic corpus (or point at an existing raw prefix):
   `raw/<robot>/<session>/<item>.png|.npy|.json`, about 3 KB, 4 KB and 0.4 KB each.
2. **Pack** them with LitData `optimize` into `optimized/<dataset>/v<n>/chunk-*.bin`
   plus `index.json`. The chunks hold the original file bytes, so every read can
   re-hash an item and compare it with the raw manifest.
3. **Read the item at any position** with `StreamingDataset` random access: two
   ranged GETs fetch only that item's bytes, not the whole chunk.
4. **Stream shuffled batches** with `StreamingDataLoader` into a small fused
   PyTorch model on CUDA, Apple MPS or CPU.
5. **Measure**: a cold packed epoch against one GET per raw file on the same
   items, written to `reports/<run-id>/report.json` with a checkpoint and the
   loss curve.

**Where B2 fits:** one bucket holds the raw files, the packed versions and the
run reports. Any host with the key streams the same dataset version over the
S3-compatible API, with no copy step and no shared filesystem.

## Quick Start

You need: Node.js >= 20, pnpm >= 10, Python >= 3.12, and a free **[Backblaze B2 account](https://www.backblaze.com/sign-up/ai-cloud-storage?utm_source=github&utm_medium=referral&utm_campaign=ai_artifacts&utm_content=b2ai-litdata-small-file-packing)**.

**1. Clone and set up**

```bash
git clone https://github.com/backblaze-b2-samples/litdata-small-file-packing.git
cd litdata-small-file-packing
pnpm run setup
```

Setup copies `.env.example` to `.env` (only if missing), installs the workspace,
creates `services/api/.venv` with Python 3.12+ and installs the locked API
dependencies from `services/api/requirements.lock`, including PyTorch and
LitData (several hundred MB the first time). Use the `pnpm run` form: bare
`pnpm setup` runs pnpm's own command before pnpm 11.

**2. Add your B2 credentials**

Open `.env` and head to the [Backblaze B2 dashboard](https://secure.backblaze.com/b2_buckets.htm?utm_source=github&utm_medium=referral&utm_campaign=ai_artifacts&utm_content=b2ai-litdata-small-file-packing):

<!-- gen:begin readme-credentials -->
1. **Create a bucket** and an **application key** with `Read and Write`
   permission, then paste each value into `.env`:
   - `B2_APPLICATION_KEY_ID` — B2 application key ID (**keyID** in the B2 console); scope it to the bucket with name prefix `litdata/`
   - `B2_APPLICATION_KEY` — B2 application key (**applicationKey**), shown once at creation
   - `B2_BUCKET_NAME` — bucket unique name (**Bucket Unique Name** in the B2 console)
   - `B2_REGION` — the region inside the bucket's **Endpoint** (`s3.<region>.backblazeb2.com`); the S3 endpoint is derived from it

   B2 shows an application key once, at creation. The optional variables are
   documented in `.env.example` and in the delivery runbooks.
<!-- gen:end readme-credentials -->

> Walkthroughs: [creating a bucket](https://www.backblaze.com/docs/cloud-storage-create-and-manage-buckets) and [creating app keys](https://www.backblaze.com/docs/cloud-storage-create-and-manage-app-keys).

**3. Run it**

```bash
pnpm dev
```

Open `localhost:3000`, go to **Datasets**, click **New dataset**, pick
2,000 items (6,000 small files) and **Create and pack**. The dataset page shows
the job's progress, then the chunk explorer and item inspector. Start a
**Train** run and a **Benchmark reads** run from the same page. The API is at
`localhost:8000` (Swagger UI at `/docs`). `pnpm dev` runs `pnpm run doctor`
first and explains any setup problem it finds.

### Scope the B2 key to `litdata/`

Everything the sample writes sits under one prefix (`SAMPLE_ROOT_PREFIX`,
default `litdata/`): `litdata/raw/`, `litdata/optimized/` and `litdata/reports/`.
When you create the application key, restrict it to your bucket **and** to the
file name prefix `litdata/` (read and write). A leaked key then cannot touch
anything else in the bucket. Also set `ALLOWED_KEY_PREFIX=litdata/` in `.env`:
such a key cannot list the bucket root, so the explorer at `/files` then lists
only under that prefix. Details: [docs/SECURITY.md](docs/SECURITY.md#scoped-b2-application-key).

### Supported local environments

macOS, Linux and WSL2 (native Windows is not supported: the scripts use POSIX
shell). PyTorch picks CUDA, then Apple MPS, then CPU at runtime; CPU is always
enough to run the whole sample. See
[docs/verification.md](docs/verification.md#local-environments) for sandbox and
port notes.

## Run on another host

The training code is the same on a laptop and on a GPU VM. `litpack.py` drives
the service layer from a terminal and writes to the same bucket, so its runs
show up in the web UI:

```bash
cd services/api
.venv/bin/python scripts/litpack.py generate --dataset fleet-a --items 10000 --chunk-bytes 16MB
.venv/bin/python scripts/litpack.py inspect --dataset fleet-a --version 1 --position 4242
.venv/bin/python scripts/litpack.py train --dataset fleet-a --version 1 --batch-size 128 --num-workers 4 --max-steps 1000
.venv/bin/python scripts/litpack.py benchmark --dataset fleet-a --version 1 --items 2000 --concurrency 32
.venv/bin/python scripts/litpack.py optimize --dataset fleet-a --chunk-bytes 64MB   # pack v2 from the raw files in B2
```

Every command prints JSON and exits non-zero on failure. Shared flags:
`--dataset`, `--version`, `--items`, `--chunk-bytes`, `--num-workers`,
`--batch-size`, `--max-steps`, `--concurrency`, `--full-epoch`, and
`--report/--no-report` (keep or delete the run report in B2). On a second host,
clone the repo, run `pnpm run setup` (or create the venv and
`pip install -r services/api/requirements.lock`), put the same `.env` in the repo
root, and run any command against a dataset created elsewhere.

## Correctness evidence

From `RUN_LIVE_B2_TESTS=1 pnpm test:live:b2` against a real B2 bucket on a
macOS arm64 laptop (14 CPU cores, CPU only), LitData 0.2.76, PyTorch 2.15.0,
on 2026-11-28. All numbers are measured on this run, on this host and network.
These end-to-end runs used the code at the "Scaffold litdata-small-file-packing"
commit, before the `B2Config` change described below; they were not repeated
afterwards. The shorter upload user-agent test
(`test_optimize_uploads_carry_user_agent`) ran on the current code.

| Check | 10,000 items (30,000 files) | 2,000 items (6,000 files) |
| --- | --- | --- |
| Generate + upload raw files + `optimize` | 1,235 s (optimize 29.8 s) | 251 s (optimize 9.3 s) |
| Chunks written / packed size (16MB target) | 6 / 70.0 MB | 2 / 14.0 MB |
| Item and chunk counts match `index.json` | yes | yes |
| Random access, 20 indices, sha256 matches the raw manifest | 20 / 20 | 20 / 20 |
| Full `StreamingDataLoader` epoch, 2 workers | 18.6 s | 13.9 s |
| Items read / unique / checksum mismatches | 10,000 / 10,000 / 0 | 2,000 / 2,000 / 0 |
| Training, 200 steps, batch 64, CPU | 210 items/s, loss 1.359 to 0.002 | 121 items/s, loss 1.364 to 0.001 |
| `checkpoint.pt`, `metrics.jsonl`, `report.json` in `reports/<run-id>/` | yes | yes |
| Read comparison on 2,000 items: packed epoch (cold cache) | 17.6 s, 18 requests, 70.0 MB | 13.8 s, 6 requests, 14.0 MB |
| Read comparison on 2,000 items: one GET per file, 32 in parallel | 77.8 s, 6,000 requests, 13.8 MB | 59.1 s, 6,000 requests, 13.8 MB |
| LitData random-access download requests carrying `b2ai-litdata-small-file-packing` | 44 / 44 | 44 / 44 |

How to read the comparison: the per-file request count is exact (botocore
events). The packed count is derived from what LitData fetched into its cold
cache (1 HEAD + 1 GET per file below 8 MiB, one ranged GET per 8 MiB part
above), and the report says so. On the 10,000-item dataset the packed side
fetched all six chunks for 2,000 items, because two DataLoader workers each
start on their own chunks and prefetch ahead; that extra transfer is counted,
and it was still the faster read. The raw upload time is the same small-file
cost seen from the write side: 30,000 PUTs.

One fix came out of these runs: deleting a dataset right after a run of about
70,000 requests met B2 `SlowDown` responses, so bulk deletes now back off and
retry (`repo/b2_bulk.py::_with_backoff`). The 10,000-item run's own cleanup
was one of those failures; its prefixes (`optimized/live-20261128-205401/` and
`raw/live-20261128-205401-r*`) were removed afterwards. A point-in-time listing
taken on 2026-11-28 showed 0 objects under either.

## User-agent propagation (LitData 0.2.76)

The sample's own S3 client and the boto3 client LitData builds both set
`user_agent_extra="b2ai-litdata-small-file-packing"`. Findings from reading the
installed LitData source, with what was checked on real B2 requests at the end:

- `storage_options` given to `optimize` and `StreamingDataset` goes straight
  into `boto3.Session().client("s3", **storage_options)`
  (`litdata/streaming/client.py::S3Client._create_client`). So `endpoint_url`,
  the credentials, `region_name` and `config=botocore.config.Config(user_agent_extra=...)`
  reach the boto3 client on both the `optimize` upload path
  (`S3FsProvider.upload_file`) and the streaming download path (`S3Downloader`).
- LitData 0.2.76 no longer uses `s5cmd`; there is nothing to disable. Its
  alternative transport is `obstore` (a Rust S3 client, installed as a LitData
  dependency), which copies the endpoint and credentials but **not** the user
  agent. There is no environment variable for it, so
  `repo/litdata_storage.py::force_boto3_transport()` sets
  `litdata.streaming.downloader._OBSTORE_AVAILABLE = False`, so LitData
  falls back to boto3.
- That switch is a module global, and `optimize` can upload from a separate
  spawned process (`_upload_fn`, started per worker when
  `keep_data_ordered=True`) that never imports this sample's code on its own.
  So the switch travels with `storage_options`: its `config` is
  `repo/litdata_storage.py::B2Config`, a `botocore.config.Config` subclass,
  and unpickling it in any child imports the module that turns obstore off.
  With LitData's default (`keep_data_ordered=False`, what this sample uses),
  uploads run on I/O threads in the calling process instead.
- Also from these runs: LitData `optimize` registers a SIGINT handler, which
  fails off the main thread; the API runs it on a worker thread, so
  `allow_optimize_off_main_thread()` skips that registration there.
- Evidence, hermetic: `tests/test_litdata_storage.py` asserts LitData's
  client carries our endpoint and `user_agent_extra`, that obstore is off, and
  that a spawn-mode child receiving only `storage_options()` and litdata sees
  obstore off (a plain `Config` in the same child leaves it on).
  `tests/test_litdata_roundtrip.py` iterates a `StreamingDataLoader` with two
  spawned workers and asserts obstore is off inside each one.
- Evidence, live on B2: the end-to-end run captured the `User-Agent` on 44 of
  44 LitData random-access download requests.
  `test_optimize_uploads_carry_user_agent` packs 200 items with `optimize`
  (one worker) in both upload modes and finds every chunk and `index.json`
  upload in the botocore request log with the user agent. obstore requests
  never reach botocore, so a missing upload would fail it. The run on
  2026-11-28 (LitData 0.2.76) on the current code; the test writes its counts
  locally to `.local/live-evidence-ua-upload.json` each time it runs (that file
  is not committed): in-process I/O threads, 6 of 6 upload
  requests carried the user agent, all from the test process; spawned uploader,
  6 of 6, with the 5 chunk uploads sent from a separate child process and
  `index.json` from the test process. The end-to-end test also contains the same
  upload assertion on the dataset it packs; that assertion was added after the
  end-to-end runs above and has not run live yet.

Full write-up: [ARCHITECTURE.md](ARCHITECTURE.md#litdata-storage-boundary).

## Human validation checklist

These steps use the same CLI and are run by a person; they are not automated
here. Record the numbers in the run reports (the report already stores host,
device, versions, timings and request counts).

- [ ] **Cross-host read.** Create a 50,000-item dataset on host A
      (`litpack.py generate --items 50000`), then on host B in another location
      run `benchmark --items all` and `train --full-epoch`. Record per host:
      packed epoch seconds, items/s, request counts, exactly-once result.
- [ ] **GPU reference run.** On a CUDA GPU host, `pnpm run setup`
      (or install the lock), then `train --batch-size 128 --num-workers 4 --max-steps 1000`
      and `benchmark --items all --concurrency 64`. Record: device (`cuda`),
      GPU type, region, LitData version, `gpu_utilization`, items/s, training
      epoch seconds, packed vs per-object read seconds and requests.
- [ ] **Chunk size.** Pack v2 with `--chunk-bytes 64MB` and repeat the
      benchmark; compare packed requests and epoch time with v1.

## When to use

Use this as a working reference when your training data is many small objects
in S3-compatible storage and you want to see what packing does before changing
your pipeline: the generator, packer, loader, model and reports are small enough
to read in one sitting, and the CLI runs the same code on any host.

## When not to use

It is not a training framework, a data platform or a hosted service: no
distributed training, no hyperparameter tuning, no convergence claims, no user
accounts or authentication. If you already standardize on WebDataset tar
shards, see the related WebDataset sample below. Before adapting it for
production you own security, operations, capacity and support decisions.

## Why Backblaze B2?

[Backblaze B2](https://www.backblaze.com/cloud-storage?utm_source=github&utm_medium=referral&utm_campaign=ai_artifacts&utm_content=b2ai-litdata-small-file-packing) holds every stage of
this pipeline in one bucket:

- **S3-compatible API.** LitData, boto3 and the rest of the S3 tooling work
  unchanged against the B2 endpoint; all access is isolated in
  `services/api/app/repo/`.
- **Built for data-heavy training.** Raw corpora, packed versions, checkpoints
  and reports accumulate fast; B2 keeps them affordable and reachable from any
  host that trains.
- **Free to start.** A [free B2 account](https://www.backblaze.com/sign-up/ai-cloud-storage?utm_source=github&utm_medium=referral&utm_campaign=ai_artifacts&utm_content=b2ai-litdata-small-file-packing)
  runs everything in this repo.

## Building on this sample

- **Keep** the UI kit (`apps/web/src/components/ui/`, tokens in `globals.css`,
  `/design`) and the full-bucket explorer (`/files`).
- **Swap the generator** for your own sensor files by pointing a dataset at an
  existing raw prefix (`.png/.npy/.json` triplets), or adapt
  `service/sensors.py` and `service/packing.py::pack_item` to your formats.
- **Swap the model** in `service/model.py`; the loop in `service/training.py`
  stays the same.
- **Keep the storage boundary**: LitData learns about B2 only through
  `repo/litdata_storage.py::storage_options()`.

Full contract: [AGENTS.md section 2, Shared Scaffolding Contract](AGENTS.md#2-shared-scaffolding-contract).

## Agent-First Architecture

[AGENTS.md](AGENTS.md) is the single source of truth for coding agents:
layout, invariants, commands and pointers to deeper docs. Agent-specific files
(`CLAUDE.md`, `GEMINI.md`, Copilot instructions) are thin pointers to it.
Architecture is enforced mechanically: structural tests keep `boto3` in
`repo/`, `litdata` in its three modules and `torch` in model, training and
streaming; Python files stay under 300 lines; the API contract and the
generated client seam are checked on every `pnpm verify`.

```
AGENTS.md              Single source of truth: layout, invariants, commands
ARCHITECTURE.md        Layering, LitData storage boundary, data flows
docs/
  features/            One doc per feature (inputs, outputs, flow, edge cases)
  app-workflows.md     User journeys
  dev-workflows.md     Engineering workflows, command index
  verification.md      What each gate checks, live tests, failure recovery
  SECURITY.md          Scoped key, prefix-scoped deletes, input validation
  RELIABILITY.md       Background jobs, single process, cache, cold vs warm reads
  exec-plans/          Plans, tech debt, sample manifest
```

## Core Features

<!-- gen:begin readme-core-features -->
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
<!-- gen:end readme-core-features -->
- Synthetic, deterministic sensor generator: same seed, same bytes, labels learnable from frame position and lidar bearing.
- Every finite form field is a selector that starts on its guidance value (or your Settings default), validated again by the API (`Literal` request fields).
- In-process job worker with progress in `status.json`; pages poll only while a job runs.
- Structured JSON logging, `/health` (B2 connectivity), Prometheus `/metrics`, interactive API docs at `/docs` (toggle with `ENABLE_DOCS=false`).

## Tech Stack

- TypeScript, Next.js 16, React 19, Tailwind v4, shadcn/ui, TanStack Query, Recharts
- Python 3.12+, FastAPI, LitData 0.2.76, PyTorch, NumPy, boto3, Pydantic v2, Pillow
- Backblaze B2 (S3-compatible object storage)
- pnpm workspaces (monorepo)

## Commands

<!-- gen:begin readme-commands -->
| Command | What it does |
| --- | --- |
| `pnpm run setup` | One-time cold start: copy `.env.example` → `.env` (only if missing), install workspace deps, create the backend venv, install locked API deps |
| `pnpm dev` | Start frontend + backend (runs the `pnpm run doctor` preflight first) |
| `pnpm wait-ready` | Block until the running web + API answer, print one line, exit 0/1 — use instead of sleeping before driving the app |
| `pnpm contract:export` | Export the FastAPI OpenAPI contract into `docs/api/openapi.json` |
| `pnpm contract:check` | Verify the exported contract and the generated client routes agree, both ways |
| `pnpm gen:api` | Regenerate the shared types, the client route registry and the query-key factory from the exported contract |
| `pnpm gen:docs` | Regenerate the marker-delimited doc regions from `docs/exec-plans/sample.json` |
| `pnpm gen:check` | Fail if any generated file or doc region is stale (first step of `pnpm verify:web`) |
| `pnpm verify` | Credential-free pre-PR suite — runs `check:agent-docs`, `verify:api`, then `verify:web` |
| `pnpm verify:full` | `pnpm verify` plus Playwright E2E; needs a live local stack, real `.env`, a free web port, and Chromium |
| `pnpm test:verify` | Run throwaway verification specs from `apps/web/e2e/verify/` against the app, with the shared browser fixtures |
<!-- gen:end readme-commands -->

`pnpm verify` is the gate before a PR: credential-free, no browser, it runs
`pnpm check:agent-docs`, `pnpm verify:api` (lint, tests including a real local
LitData round trip and a 30-step CPU training test, structure) and
`pnpm verify:web` (generator drift, lint, unit tests, typecheck, build). Real-bucket tests are
opt-in: `RUN_LIVE_B2_TESTS=1 pnpm test:live:b2` (add `LIVE_ITEMS=2000` for a
shorter run). Full reference: [docs/dev-workflows.md](docs/dev-workflows.md#commands)
and [docs/verification.md](docs/verification.md).

## Deploying

<!-- gen:begin readme-deploy-button -->
_This app does not ship a one-click deploy button._
<!-- gen:end readme-deploy-button -->

Run it locally, or on Railway as two services (`web` and `api`) following the
[Railway delivery contract](infra/railway/README.md); keep the API at one
replica because jobs run in-process. Vercel is not a target: the API imports
PyTorch and LitData and runs multi-minute jobs, which do not fit serverless
Function limits. Deploying anything is always a human-approved action.

## Documentation Map

<!-- gen:begin readme-doc-map -->
| Doc | Purpose |
| --- | --- |
| [AGENTS.md](AGENTS.md) | Agent table of contents — start here |
| [ARCHITECTURE.md](ARCHITECTURE.md) | System layout, layering, data flows |
| [docs/features/](docs/features/) | Feature docs (datasets, chunk explorer, item inspector, streaming training, read comparison, run reports, dashboard, file browser, metadata extraction, settings) |
| [docs/design-system.md](docs/design-system.md) | Design tokens, primitives, loader, error/empty states |
| [docs/app-workflows.md](docs/app-workflows.md) | User journeys |
| [docs/dev-workflows.md](docs/dev-workflows.md) | Engineering workflows, command index, releases |
| [docs/verification.md](docs/verification.md) | What each gate checks, and failure recovery |
| [docs/frontend-conventions.md](docs/frontend-conventions.md) | Frontend conventions, screens, data fetching |
| [docs/SECURITY.md](docs/SECURITY.md) | Security principles |
| [docs/RELIABILITY.md](docs/RELIABILITY.md) | Reliability expectations |
| [docs/api/openapi.json](docs/api/openapi.json) | The checked-in API contract the client seam is generated from |
| [infra/railway/README.md](infra/railway/README.md) | Railway delivery contract |
| [docs/exec-plans/](docs/exec-plans/) | Execution plans, tech debt, and the sample manifest |
<!-- gen:end readme-doc-map -->

## FAQ

**Does it need a GPU?**
No. Everything runs on CPU; CUDA or Apple MPS are used automatically when present.

**Does it work with my own data?**
Yes, if your raw files can be grouped into items. Create a dataset with source
"Existing raw prefix in B2" for `.png/.npy/.json` triplets, or adapt
`service/packing.py::pack_item` for other formats.

**Why not s5cmd?**
LitData 0.2.76 does not use it anymore. Its newer `obstore` transport would
drop the custom user agent, so the sample switches it off and LitData uses boto3.

**Is the speedup a promise?**
No. The read comparison is measured on each run, on that host and network, and
labelled that way. Run it yourself, or on the hosts in the validation checklist.

**What does it cost to run?**
No AI provider and no paid API: only B2 storage and transactions. The default
2,000-item dataset is about 15 MB of raw files plus about 14 MB of chunks.

**Where do I get help or report bugs?**
[GitHub Issues](https://github.com/backblaze-b2-samples/litdata-small-file-packing/issues)
for this repository; [Backblaze Support](https://www.backblaze.com/help) for B2
account, billing or API questions.

## Maintenance and support

Backblaze maintains this open-source sample to help developers get started
with B2. Production use is possible with caution and requires your own
validation. This sample is not covered by the Backblaze service level
agreement, and no SLA is provided for the repository software; any B2 service
or support commitments are governed separately by the applicable Backblaze
terms and support plan.

## Contributing

Start with [AGENTS.md](AGENTS.md). For local commit hooks, follow [the pre-commit workflow](docs/verification.md#pre-commit).

## License

The code is MIT-licensed; see [LICENSE](LICENSE). Main third-party components:

| Component | License |
| --- | --- |
| [LitData](https://github.com/Lightning-AI/litData) | Apache-2.0 |
| [boto3](https://github.com/boto/boto3) | Apache-2.0 |
| [PyTorch](https://github.com/pytorch/pytorch) | BSD-3-Clause |
| [NumPy](https://github.com/numpy/numpy) | BSD-3-Clause |

Data: every file is produced by the sample's own synthetic generator
(`service/sensors.py`); no third-party dataset is downloaded or redistributed.

## Related projects

- [webdataset-streaming-pytorch-training](https://github.com/backblaze-b2-samples/webdataset-streaming-pytorch-training): the same small-file problem solved with WebDataset tar shards streamed from B2.
- [LitData](https://github.com/Lightning-AI/litData): the packing and streaming library this sample uses.
- [claude-skill-b2-cloud-storage](https://github.com/backblaze-b2-samples/claude-skill-b2-cloud-storage): manage Backblaze B2 from your terminal using natural language.
