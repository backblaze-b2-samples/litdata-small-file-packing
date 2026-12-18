<!-- last_verified: 2026-11-28 -->
<!-- gen:begin readme-header -->
# LitData Small File Packing

Turn a small-file sensor bucket into streamable LitData chunks and train from it anywhere. Pack BridgeData V2 camera frames into LitData chunks on Backblaze B2. Inspect frames by position, train a PyTorch model to predict frame order, and compare packed and per-file reads.

Built for developers and AI coding agents: the scaffolding, the storage
wiring and the agent-facing docs are already done, so you start on your
app's own features instead of rebuilding the same shell. Storage is
**[Backblaze B2](https://www.backblaze.com/sign-up/ai-cloud-storage?utm_source=github&utm_medium=referral&utm_campaign=ai_artifacts&utm_content=b2ai-litdata-small-file-packing)**, integrated through the S3-compatible API.

**What you get out of the box:**
- Full-stack dashboard UI (Next.js 16, React 19, Tailwind v4, shadcn/ui, TanStack Query, Recharts)
- Datasets - import BridgeData V2 JPEGs and pack them into versioned LitData chunks
- Chunk Explorer - browse one dataset's chunks, index and raw files
- Item Inspector - read the item at any position through StreamingDataset
- Streaming Training - train a frame-order model on CUDA, MPS or CPU
- Read Comparison - time packed reads against one request per file
- Run Reports - loss, held-out accuracy, sample counts, checkpoints and read comparisons
- Dashboard - dataset totals, latest throughput and loss
- File Browser - browse, preview, download and delete any object in the bucket
- Metadata Extraction - image dimensions and checksums in the file detail panel
- Settings - theme and run-form defaults
- Backend with a strict layered architecture and structural tests (FastAPI, Python 3.12, LitData, PyTorch, NumPy, boto3, Pydantic v2, Pillow)
- Agent-optimized docs - your AI coding agent can read the repo and start contributing immediately
<!-- gen:end readme-header -->

<!-- gen:begin readme-screenshots -->

<!-- gen:end readme-screenshots -->

For BridgeData items, the inspector shows the episode, step, task, and SHA-256 of
the original JPEG streamed from B2. The sample repacks
[BridgeData V2](https://rail-berkeley.github.io/bridgedata/) frames under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## How it works

Robotics datasets contain many small camera frames. Reading one object per
frame adds request overhead to each pass through the data.

1. **Import** the default BridgeData V2 cloth-folding subset. The original JPEGs
   are stored under `raw/bridgedata/<dataset>/` with an episode and SHA-256 manifest.
2. **Pack** the original JPEG bytes into LitData chunks under
   `optimized/<dataset>/v<n>/`. Read any packed position and verify its bytes
   against the manifest.
3. **Train** a shared image encoder to predict which of two frames in an episode
   came first. The run reports loss, accuracy on held-out episodes, pair counts,
   and a downloadable checkpoint.
4. **Compare** cold packed reads with one GET per raw JPEG on the same frames.

**Where B2 fits:** one bucket holds the raw files, the packed versions and the
run reports. Any host with the key streams the same dataset version over the
S3-compatible API, with no copy step and no shared filesystem.

## Quick start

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

Create a private bucket and a key restricted to `litdata/` using the
[B2 setup guide](docs/setup-b2.md).

<!-- gen:begin readme-credentials -->
Set the following values in `.env`:
- `B2_APPLICATION_KEY_ID` - B2 application key ID (**keyID** in the B2 console); scope it to the bucket with name prefix `litdata/`
- `B2_APPLICATION_KEY` - B2 application key (**applicationKey**), shown once at creation
- `B2_BUCKET_NAME` - bucket unique name (**Bucket Unique Name** in the B2 console)
- `B2_REGION` - the region inside the bucket's **Endpoint** (`s3.<region>.backblazeb2.com`); the S3 endpoint is derived from it

Set `ALLOWED_KEY_PREFIX=litdata/` to scope the Files page to the key's prefix.
<!-- gen:end readme-credentials -->

**3. Run it**

```bash
pnpm dev
```

Open `localhost:3000`, go to **Datasets**, click **New dataset**, enter a name,
and choose **Create and pack** to import the default subset. The dataset page shows
the job's progress, then the chunk explorer and item inspector. Start a
**Train** run and a **Benchmark reads** run from the same page. The API is at
`localhost:8000` (Swagger UI at `/docs`). `pnpm dev` runs `pnpm run doctor`
first and explains any setup problem it finds. Follow the
[walkthrough](docs/walkthrough.md) to inspect a packed item, run training and
compare reads. The sample writes raw files, packed versions and reports under
`litdata/`. Use "Delete dataset" after your runs finish to remove those objects.

### Supported local environments

macOS, Linux and WSL2 (native Windows is not supported: the scripts use POSIX
shell). PyTorch picks CUDA, then Apple MPS, then CPU at runtime; CPU is always
enough to run the whole sample. See
[docs/verification.md](docs/verification.md#local-environments) for sandbox and
port notes.

## Run on another host

The training code is the same on a laptop and on a GPU VM. `litpack.py` drives
the service layer from a terminal and writes to the same bucket, so its runs
show up in the web UI. The final command packs a second version from the raw
files already in B2.

The [BridgeData import and preparation probe](docs/features/datasets.md#bridgedata-v2-import)
use the original JPEG bytes for both the individual B2 objects and the LitData chunks.

```bash
cd services/api
.venv/bin/python scripts/litpack.py import-bridge --dataset bridge-fold-cloth --chunk-bytes 16MB
.venv/bin/python scripts/litpack.py inspect --dataset bridge-fold-cloth --version 1 --position 0
.venv/bin/python scripts/litpack.py train --dataset bridge-fold-cloth --version 1 --batch-size 128 --max-steps 1000
.venv/bin/python scripts/litpack.py benchmark --dataset bridge-fold-cloth --version 1 --items 2000 --concurrency 32
.venv/bin/python scripts/litpack.py optimize --dataset bridge-fold-cloth --chunk-bytes 64MB
```

Commands print JSON. `train` prints the run report with its held-out accuracy,
sample counts, and checkpoint key. Use `litpack.py <command> --help` for flags.
On another host, configure the same bucket and prefix, then pass the dataset ID
and version to `train` or `benchmark`.

## Correctness evidence

The offline suite packs deterministic BridgeData-shaped JPEG episodes and
checks byte integrity, episode holdout, loss reduction, held-out accuracy and
weights-only checkpoint loading. The opt-in live import test compares raw B2
objects with the upstream archive. See [verification](docs/verification.md#non-live-verification).

## User-agent propagation

The sample's boto3 client and the client LitData uses for streaming both send
`b2ai-litdata-small-file-packing`. The packed chunks and index are written
locally before upload. For streaming, the boto3 transport uses the B2 endpoint
and preserves the custom user agent. See [the storage boundary](ARCHITECTURE.md#litdata-storage-boundary).

## When to use

Use this as a working reference when your training data is many small objects
in S3-compatible storage and you want to see what packing does before changing
your pipeline: the importer, packer, loader, model and reports are small enough
to read in one sitting, and the CLI runs the same code on any host.

### Limits

The BridgeData V2 demo is sized for a local run with about 4,300 frames
(about 260 MiB) from episodes 25 to 30 of
`datacol2_robot_desk/fold_cloth`. Use fewer complete episodes for checking
packing or inspection, and more complete episodes for throughput comparisons
that span more chunks.

The BridgeData V2 workflow targets 4 MB chunks for small subsets or selective
reads, 16 MB by default for the demo, and 64 MB for larger subsets that are
mostly streamed in full. Larger chunks reduce object count and can fetch
more unused data when a read needs only part of a chunk.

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
- **Adapt the importer** in `service/bridge_import.py` for other JPEG episode layouts.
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
- [Datasets](docs/features/datasets.md) - import BridgeData V2 JPEGs and pack them into versioned LitData chunks
- [Chunk Explorer](docs/features/chunk-explorer.md) - browse one dataset's chunks, index and raw files
- [Item Inspector](docs/features/item-inspector.md) - read the item at any position through StreamingDataset
- [Streaming Training](docs/features/streaming-training.md) - train a frame-order model on CUDA, MPS or CPU
- [Read Comparison](docs/features/read-comparison.md) - time packed reads against one request per file
- [Run Reports](docs/features/run-reports.md) - loss, held-out accuracy, sample counts, checkpoints and read comparisons
- [Dashboard](docs/features/dashboard.md) - dataset totals, latest throughput and loss
- [File Browser](docs/features/file-browser.md) - browse, preview, download and delete any object in the bucket
- [Metadata Extraction](docs/features/metadata-extraction.md) - image dimensions and checksums in the file detail panel
- [Settings](docs/features/settings.md) - theme and run-form defaults
<!-- gen:end readme-core-features -->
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
| `pnpm wait-ready` | Block until the running web + API answer, print one line, exit 0/1 - use instead of sleeping before driving the app |
| `pnpm contract:export` | Export the FastAPI OpenAPI contract into `docs/api/openapi.json` |
| `pnpm contract:check` | Verify the exported contract and the generated client routes agree, both ways |
| `pnpm gen:api` | Regenerate the shared types, the client route registry and the query-key factory from the exported contract |
| `pnpm gen:docs` | Regenerate the marker-delimited doc regions from `docs/exec-plans/sample.json` |
| `pnpm gen:check` | Fail if any generated file or doc region is stale (first step of `pnpm verify:web`) |
| `pnpm verify` | Credential-free pre-PR suite - runs `check:agent-docs`, `verify:api`, then `verify:web` |
| `pnpm verify:full` | `pnpm verify` plus Playwright E2E; needs a live local stack, real `.env`, a free web port, and Chromium |
| `pnpm test:verify` | Run throwaway verification specs from `apps/web/e2e/verify/` against the app, with the shared browser fixtures |
<!-- gen:end readme-commands -->

`pnpm verify` is the gate before a PR: credential-free, no browser, it runs
`pnpm check:agent-docs`, `pnpm verify:api` (lint, tests including a real local
LitData round trip and a 30-step CPU training test, structure) and
`pnpm verify:web` (generator drift, lint, unit tests, typecheck, build). Real-bucket tests are
opt-in: `RUN_LIVE_B2_TESTS=1 pnpm test:live:b2`. Full reference: [docs/dev-workflows.md](docs/dev-workflows.md#commands)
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
| [AGENTS.md](AGENTS.md) | Agent table of contents - start here |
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
The sample imports BridgeData V2. To support another source, adapt the importer
to produce ordered JPEG episodes and the same manifest fields.

**Why not s5cmd?**
LitData 0.2.76 does not use it anymore. Its newer `obstore` transport would
drop the custom user agent, so the sample switches it off and LitData uses boto3.

**Is the speedup a promise?**
No. The read comparison is measured on each run, on that host and network, and
labelled that way. Use the run report to compare requests and read time on your host.

**What does it cost to run?**
No AI provider and no paid API: only B2 storage and transactions. The default
BridgeData subset contains about 260 MiB of raw JPEGs plus a packed copy.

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

The code is MIT-licensed. See [LICENSE](LICENSE) and the
[third-party notices](THIRD_PARTY_NOTICES.md). Main third-party components follow.

| Component | License |
| --- | --- |
| [LitData](https://github.com/Lightning-AI/litData) | Apache-2.0 |
| [boto3](https://github.com/boto/boto3) | Apache-2.0 |
| [PyTorch](https://github.com/pytorch/pytorch) | BSD-3-Clause |
| [NumPy](https://github.com/numpy/numpy) | BSD-3-Clause |

Data: the sample downloads and repacks original BridgeData V2 JPEGs under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Related projects

- [webdataset-streaming-pytorch-training](https://github.com/backblaze-b2-samples/webdataset-streaming-pytorch-training): the same small-file problem solved with WebDataset tar shards streamed from B2.
- [LitData](https://github.com/Lightning-AI/litData): the packing and streaming library this sample uses.
- [claude-skill-b2-cloud-storage](https://github.com/backblaze-b2-samples/claude-skill-b2-cloud-storage): manage Backblaze B2 from your terminal using natural language.
