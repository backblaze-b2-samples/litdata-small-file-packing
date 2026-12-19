# Run the sample on a GPU host

## Requirements

Use these provisioning floors for the initial run. Replace the capacity
figures with measured values from the GPU run.

| Resource | Provisioning floor | Basis |
| --- | --- | --- |
| GPU | 1 CUDA-capable NVIDIA GPU supported by the installed PyTorch wheel | The behavior cloning model trains on one device. |
| VRAM | 8 GiB | Allows room for the CUDA runtime, two image tensors per training pair, and model activations. |
| Driver | NVIDIA driver compatible with the CUDA runtime in the Linux `torch==2.15.0` wheel | The lock pins PyTorch. Setup checks `torch.cuda.is_available()` and prints the wheel's `torch.version.cuda` and device name. |
| RAM | 16 GiB | Allows room for Python, pack and loader workers, decoded pairs, and in-memory episode and frame metadata. |
| Disk | 40 GiB free for the default subset, 64 GiB free for the tier workflow | Allow for Linux PyTorch and CUDA wheels, installed copies and caches, and workspace dependencies. The default JPEGs use about 260 MiB. Packing stages raw and packed copies together, and training uses a 512 MB chunk cache. Larger tiers also need disk for the cold benchmark cache. |
| OS and tools | Linux x86-64, Bash, GNU coreutils, curl, Node.js 20+, pnpm 10+, and Python 3.12 | GPU setup uses the same Python lock and frozen pnpm workspace as local setup. |

At the default subset's average JPEG size, 200,000 frames are about 12 GiB
before packing. Allow about 24 GiB for the simultaneous raw and packed staging
copies, plus capacity for the benchmark cache, wheels and installed packages.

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
chunk caches and dataset staging to a specific disk. To repeat a completed
setup, remove `.local/gpu-setup.done` and rerun setup.

Verification measures download, upload, and packing for the first pinned
BridgeData V2 RLDS shard. It projects preparation for each leading catalog
selection from the measured step and byte rates. Each stage uses the slower
projection. The CLI uses the largest selection projected to fit within
3,600 seconds. The benchmark compares packed reads with per-object JPEG and
JSON reads, and training runs a full epoch on CUDA.

## Reports and cleanup

Open `.local/gpu-reports/summary.md` for the step results. The report directory
contains the catalog projections, measured preparation, read comparison, and
training metrics. Set `REPORT_DIR` to choose a different directory.

The probe and any larger workload create datasets inside the GPU prefix. After
collecting the reports, use the web app configured for that prefix to delete
the `bridge-probe-*` datasets. The app removes the raw step objects, packed versions,
reports, and checkpoints owned by each dataset.
