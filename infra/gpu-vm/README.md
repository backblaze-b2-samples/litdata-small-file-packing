# Verify BridgeData on a GPU host

This GPU setup is only for the BridgeData example. You can use the CLI and library with other datasets without it.

Use Linux x86-64 with Bash, GNU coreutils, curl, and `nvidia-smi`. Provision one NVIDIA CUDA GPU with at least 8 GiB of VRAM, a driver compatible with the locked PyTorch build, 16 GiB of RAM, and 40 GiB of local disk. Allow 64 GiB of disk for tier verification, which stages shards, decoded files, packed output, and cold read caches. Run from the repository root.

## Set up the host

Choose this GPU-specific root and create a key scoped to that exact prefix. The wrapper checks the root's shape before running Python. The key's scope protects other roots. Export `B2_APPLICATION_KEY_ID`, `B2_APPLICATION_KEY`, `B2_BUCKET_NAME`, and `B2_REGION` on the host. [B2 setup](../../docs/setup-b2.md)

```bash
export B2_SAMPLE_ROOT="litdata/litdata-small-file-packing/run-$(date -u +%Y%m%dT%H%M%SZ)/gpu/"
```

Setup installs the locked Python project, chooses disk-backed caches, and checks CUDA. Set `LITDATA_CACHE_DIR` to use a specific cache disk.

```bash
bash infra/gpu-vm/setup.sh setup
```

## Verify a workload

Verification checks the driver and CUDA, then measures fetch, decode, upload, and pack on one freshly fetched shard. It projects whole-shard tiers of 25,000, 50,000, 100,000, and 200,000 steps. Extend the included catalog with verified shard pins to reach a tier. Use a fresh report directory for every attempt.

```bash
mkdir -p .local
export REPORT_DIR="$(mktemp -d .local/gpu-reports.XXXXXX)"
bash infra/gpu-vm/setup.sh verify
```

The verifier selects the largest tier projected to fit the 3,600-second preparation deadline and stops active commands and workers on expiry. If a tier qualifies, it verifies cold reads, samples GPU utilization with `nvidia-smi` during one fit epoch, and reloads the stored checkpoint. Otherwise it records the projection and stops. [GPU verifier](verify.py), [tier selection and deadlines](../../examples/bridgedata/gpu_preparation.py)

To probe locally without CUDA, use the locked environment, a dedicated root, and the same four exported B2 settings.

```bash
.venv/bin/python -m examples.bridgedata.bridge_probe --prefix "$B2_SAMPLE_ROOT" --report .work/bridge-probe.json
```

## Reports and cleanup

Open `summary.md` in the GPU report directory for host checks and logs. Check `probe.json`, `projection.json`, and, for a qualifying tier, `workload-preparation.json` for the selected shards and phases. `benchmark.json` records read verification, and `training-evidence.json` records the device and checkpoint verification. The training metrics are in the local training report.

After workers stop, use `dataset_id` and `b2_prefix` from each preparation receipt, including partial preparations. Preview and confirm the delete for each probe or workload dataset.

```bash
printf 'Dataset ID from the preparation receipt: '
read -r SAMPLE_DATASET
printf 'Exact B2 prefix from the preparation receipt: '
read -r SAMPLE_RECEIPT_ROOT
.venv/bin/b2-dataset-chunks delete "$SAMPLE_DATASET" --prefix "$SAMPLE_RECEIPT_ROOT"
```
