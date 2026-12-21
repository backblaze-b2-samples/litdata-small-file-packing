<!-- gen:begin readme-header -->
# LitData Small File Packing

Stream packed robot steps from object storage into PyTorch training. Pack BridgeData V2 RLDS steps into LitData chunks on Backblaze B2. Train a PyTorch model to predict robot actions, inspect steps by position, and compare packed reads with one GET per raw camera JPEG and step JSON.

The sample reads and writes through the [Backblaze B2](https://www.backblaze.com/sign-up/ai-cloud-storage?utm_source=github&utm_medium=referral&utm_campaign=ai_artifacts&utm_content=b2ai-litdata-small-file-packing) S3-compatible API.
<!-- gen:end readme-header -->

## Results

The three default BridgeData V2 RLDS shards yield 6,039 steps. A full read
requires 17,224 raw GETs, compared with an estimated 49 cold packed GETs
at the default 16 MB chunk size. A warm pass can reuse all 19 chunks from
disk. The [storage evidence](docs/evidence.md#read-comparison) explains the
request counts and how to calculate throughput in MB/s from your run.

The importer packs per-step raw logs reconstructed from the official
BridgeData V2 RLDS release. It keeps the original camera JPEGs and stores
each step's metadata as JSON. Training uses the camera image, robot state,
and language instruction from steps streamed from B2. The run shows a
falling training loss curve. The training step serves only as a demonstration
of streaming from B2.

<!-- gen:begin readme-screenshots -->

<!-- gen:end readme-screenshots -->

## Why Backblaze B2

One bucket holds the raw step objects, packed dataset versions, and training
checkpoints. You can change the chunk size while keeping the raw objects,
then stream a chosen version from another host without copying the dataset to
that host first. LitData reads B2 through the S3-compatible API and caches
chunks locally as it goes.

## Quick start

Use Node.js 20+, pnpm 10+, and Python 3.12 on macOS, Linux, or WSL2.
Clone the repository and install its locked dependencies.

```bash
git clone https://github.com/backblaze-b2-samples/litdata-small-file-packing.git && cd litdata-small-file-packing
pnpm run setup
```

Create a private bucket and a prefix-scoped key with the
[B2 setup guide](docs/setup-b2.md), then start the app.

<!-- gen:begin readme-credentials -->
Set the following values in `.env`:
- `B2_APPLICATION_KEY_ID` - B2 application key ID (**keyID** in the B2 console); scope it to the bucket with name prefix `litdata/`
- `B2_APPLICATION_KEY` - B2 application key (**applicationKey**), shown once at creation
- `B2_BUCKET_NAME` - bucket unique name (**Bucket Unique Name** in the B2 console)
- `B2_REGION` - the region inside the bucket's **Endpoint** (`s3.<region>.backblazeb2.com`); the S3 endpoint is derived from it

Set `ALLOWED_KEY_PREFIX=litdata/` to scope the Files page to the key's prefix.
<!-- gen:end readme-credentials -->

```bash
pnpm dev
```

Open `http://localhost:3000`. In "Datasets", choose "New dataset", enter
`bridge-rlds`, keep the default 16 MB chunk size, and choose "Create and pack".
Follow the [walkthrough](docs/walkthrough.md) to inspect a step, compare reads, and train.

When the first version is ready, the chunk list shows the packed files and
"Item inspector" displays the retained camera views and step metadata with their
matching checksum. B2 holds the raw JPEGs and step JSON objects under `litdata/raw/bridgedata/<dataset-id>/`, the manifest and
chunks under `litdata/optimized/<dataset-id>/`, and run reports and the
checkpoint under `litdata/reports/<run-id>/`. After the runs finish, choose
"Delete dataset" and confirm "Delete" to remove the dataset and its runs.

## When to use

Use this sample to compare storage layouts for training data made up of many
small files, or to inspect how LitData streams image inputs into PyTorch.

### Limits

The catalog supports one, two, or three leading BridgeData V2 RLDS 1.0.0
train shards. Use the CLI's `--shard-count 1` for import and inspection with
the least local storage, or `--shard-count 2` for a multi-shard import with
less data than the default. Use three for the full walkthrough and broader
episode coverage when training and comparing reads.

Use 4 MB chunks for selective reads with smaller cache misses, 16 MB for a
mix of inspection and streaming, or 64 MB for workloads dominated by full
passes. Larger chunks mean fewer objects and more bytes on a cache miss.

See the [terminal and deployment guide](docs/commands.md), the
[read comparison and integrity evidence](docs/evidence.md), and the
[architecture and storage boundary](ARCHITECTURE.md#litdata-storage-boundary).

<!-- gen:begin readme-core-features -->
- [Datasets](docs/features/datasets.md) - import BridgeData V2 RLDS shards and pack their steps into versioned LitData chunks
- [Chunk Explorer](docs/features/chunk-explorer.md) - browse one dataset's chunks, index and raw step objects
- [Item Inspector](docs/features/item-inspector.md) - read the item at any position through StreamingDataset
- [Streaming Training](docs/features/streaming-training.md) - train a behavior cloning model on CUDA, MPS or CPU
- [Read Comparison](docs/features/read-comparison.md) - time packed reads against one GET per raw object
- [Run Reports](docs/features/run-reports.md) - loss, held-out action metrics, split counts, checkpoints and read comparisons
- [Dashboard](docs/features/dashboard.md) - dataset totals, latest throughput and loss
- [File Browser](docs/features/file-browser.md) - browse, preview, download and delete objects within the configured key prefix
- [Metadata Extraction](docs/features/metadata-extraction.md) - image dimensions and checksums in the file detail panel
- [Settings](docs/features/settings.md) - theme and run-form defaults
<!-- gen:end readme-core-features -->

<!-- gen:begin readme-doc-map -->
| Doc | Purpose |
| --- | --- |
| [AGENTS.md](AGENTS.md) | Agent table of contents - start here |
| [ARCHITECTURE.md](ARCHITECTURE.md) | System layout, layering, data flows |
| [docs/features/](docs/features/) | Feature docs (datasets, chunk explorer, item inspector, streaming training, read comparison, run reports, dashboard, file browser, metadata extraction, settings) |
| [docs/commands.md](docs/commands.md) | Terminal workflow, developer commands and deployment |
| [docs/evidence.md](docs/evidence.md) | Byte integrity, benchmark accounting and storage attribution |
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

### Do I need a GPU?

The local workflow runs on CPU. PyTorch also uses CUDA or Apple MPS when
available. See the [GPU host guide](infra/gpu-vm/README.md) for the CUDA workflow.

### Can I use another dataset?

The demo imports BridgeData V2. For another source, adapt the importer to
produce step records with camera JPEGs, state, action, and episode identity.

### Why do benchmark results vary?

The read comparison measures your host, network, selected steps, and
chunk size. Read the request counts and elapsed time for both sides of the same run.

### What stays in B2 after a run?

B2 stores step JSON, camera JPEGs, packed versions, reports, and checkpoints
until you delete the dataset or its individual runs.

## License

The code is [MIT-licensed](LICENSE). The sample credits the
[BridgeData V2 authors](https://rail-berkeley.github.io/bridgedata/) and
repacks their original JPEGs under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
See the [third-party notices](THIRD_PARTY_NOTICES.md).
