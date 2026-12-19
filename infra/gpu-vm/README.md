# Run the sample on a GPU host

## Requirements

Use these provisioning floors for initial setup and the one-shard probe.
Use measurements from the host run to size the selected workload.

| Resource | Provisioning floor | Basis |
| --- | --- | --- |
| GPU | 1 CUDA-capable NVIDIA GPU supported by the installed PyTorch wheel | The behavior cloning model trains on one device. |
| VRAM | 8 GiB | Allows room for the CUDA runtime, batches of camera images, and model activations. |
| Driver | NVIDIA driver compatible with the CUDA runtime in the Linux `torch==2.15.0` wheel | The lock pins PyTorch. Setup checks `torch.cuda.is_available()` and prints the wheel's `torch.version.cuda` and device name. |
| RAM | 16 GiB | Allows room for Python, pack and loader workers, decoded images, and in-memory episode and step metadata. |
| Disk | 40 GiB free | Allow for the installed dependencies, verified shard cache, raw and packed staging copies, and cold benchmark cache. Confirm free space for the chosen whole-shard tier before running it. |
| OS and tools | Linux x86-64, Bash, GNU coreutils, curl, Node.js 20+, pnpm 10+, and Python 3.12 | GPU setup uses the same Python lock and frozen pnpm workspace as local setup. |

## Copy the sample to the host

Start from a clean checkout on the host, or copy the tracked files from a
committed local checkout. Keep local configuration and reports out of the copy.

Follow the [B2 setup guide](../../docs/setup-b2.md) for the required bucket and
key capabilities. Supply the four required B2 variables in the host process
environment. Use a dedicated prefix per run. For example, if the application
key allows the run prefix below, set both variables to that prefix.

```bash
export SAMPLE_ROOT_PREFIX=litdata/litdata-small-file-packing/run-example/gpu/
export ALLOWED_KEY_PREFIX="$SAMPLE_ROOT_PREFIX"
```

The guard also accepts a slash-terminated ancestor as the allowlist.
Verification narrows the CLI's allowlist to the exact GPU prefix.

## Set up and verify

Run both commands from the repository root.

```bash
pnpm gpu:setup
pnpm gpu:verify
```

Setup waits for cloud-init when present, installs uv 0.11.26, and delegates
dependency installation to the repository setup command. Dependency and
chunk caches use a writable local filesystem. Set `LITDATA_CACHE_DIR` to direct
chunk caches, dataset staging, and the TorchInductor cache to a specific disk.
The verified release shards use the shared `examples/bridgedata-v2/` cache,
so also account for free space on that filesystem. To repeat a completed
setup, remove `.local/gpu-setup.done` and rerun setup.

Verification fetches the first pinned BridgeData V2 RLDS shard fresh. The
download timer includes size and SHA-256 verification, both TFRecord CRC32C
checks, decoding, and staging each step. The probe then measures raw object
uploads and packed output writes to B2.

The step tiers are 25,000, 50,000, 100,000, and 200,000. Each tier takes the
smallest leading set of pinned shards that reaches its target, keeping every
episode and step. A tier is unavailable when the catalog falls short. The
projection uses pinned download bytes and scales the probe's raw upload and
packed output bytes by the selected step count. For each stage, it takes the
larger of the projected time from step throughput and byte throughput.

The CLI prepares the largest available tier with a projected total of at
most 3,600 seconds. Preparation fetches the selected shards fresh and has a
3,600-second deadline. Verification records the projections and stops when
no tier qualifies. After successful preparation, the benchmark compares
packed reads with per-object JPEG and JSON reads for every step. Training
runs a full epoch on CUDA and reloads the selected checkpoint from B2.

## Reports and cleanup

Open `.local/gpu-reports/summary.md` for the step results. The report directory
contains the probe measurements and tier projections, measured preparation
with verified shard identities and per-stage byte, object, step, and time
counts, the read comparison, and held-out training metrics. All measurements
come from the host run. Set `REPORT_DIR` to choose a different directory.

The probe and any larger workload create datasets inside the GPU prefix. After
collecting the reports, use the web app configured for that prefix to delete
the `bridge-probe-*` datasets. The app removes the raw step objects, packed versions,
reports, and checkpoints owned by each dataset.
