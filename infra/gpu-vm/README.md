# Verify BridgeData on a GPU host

Use a Linux host with Bash, GNU coreutils, curl, and an NVIDIA GPU with a driver compatible with the locked PyTorch build. Allow local disk space for shards, decoded files, packed output, and cold read caches. Run from the repository root.

## Set up the host

Follow the [B2 setup guide](../../docs/setup-b2.md), substituting this GPU-specific root before creating the scoped key. The wrapper checks the exact slash-terminated shape before running Python. Supply the B2 settings as exported variables on the host.

```bash
export B2_SAMPLE_ROOT="litdata/litdata-small-file-packing/run-$(date -u +%Y%m%dT%H%M%SZ)/gpu/"
```

The setup script waits for host initialization when available, installs the locked Python project with uv, chooses local disk-backed caches, and checks that PyTorch sees CUDA. Set `LITDATA_CACHE_DIR` to use a specific cache disk. Set `REPORT_DIR` to override `.local/gpu-reports/`.

```bash
bash infra/gpu-vm/setup.sh setup
```

## Verify a workload

Verification checks the driver and CUDA, then probes one pinned shard from a fresh cache. It records fetch, decode, upload, and pack separately. The projection considers whole-shard tiers of 25,000, 50,000, 100,000, and 200,000 steps. The default catalog is too short for those tiers. Extend it with verified shard pins to exercise a full tier.

```bash
bash infra/gpu-vm/setup.sh verify
```

The verifier selects the largest available tier projected to fit the configured 3,600-second preparation deadline. On expiry it stops the active command and its workers. If no tier qualifies, it writes the projection and stops. For a qualifying tier, it verifies cold reads over the full workload, runs one fit epoch on CUDA, and independently reloads the checkpoint declared by the training receipt. [GPU verifier](verify.py), [tier selection and deadlines](../../examples/bridgedata/gpu_preparation.py)

To measure the same preparation phases on a local computer without CUDA, use its locked environment and a dedicated root from the setup guide.

```bash
.venv/bin/python -m examples.bridgedata.bridge_probe --prefix "$B2_SAMPLE_ROOT" --report .work/bridge-probe.json
```

## Reports and cleanup

Open `summary.md` in the GPU report directory for host checks and logs. Check `probe.json`, `projection.json`, and, for a qualifying tier, `workload-preparation.json` for the selected shards and phases. `benchmark.json` records read verification, and `training-evidence.json` records the device and checkpoint verification. The training metrics are in the local training report.

Each preparation receipt names its B2 dataset as `dataset_id`, including a partial preparation. Use the recorded name and the same root to preview and confirm cleanup. Repeat for each probe or workload dataset you created.

```bash
printf 'Dataset ID from the preparation receipt: '
read -r SAMPLE_DATASET
.venv/bin/b2-dataset-chunks delete "$SAMPLE_DATASET" --prefix "$B2_SAMPLE_ROOT"
```
