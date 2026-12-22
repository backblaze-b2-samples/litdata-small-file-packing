# Run BridgeData on a GPU host

Use a Linux x86-64 host with Bash, GNU coreutils, curl, and a CUDA-capable GPU with a driver compatible with the locked PyTorch wheel. The setup checks CUDA from the installed Python project. For the initial one-shard probe, allow 8 GiB of VRAM, 16 GiB of RAM, and 40 GiB of local disk. Check the disk available for the selected workload, including downloads, decoded files, packing, and cold read caches.

## Set up and verify

Run from a clean checkout of the repository. Follow the [B2 setup guide](../../docs/setup-b2.md) and supply the required B2 variables in the host process. Use a key scoped to a dedicated root of this form, replacing `run-example` with your run name.

```bash
export B2_SAMPLE_ROOT=litdata/litdata-small-file-packing/run-example/gpu/
bash infra/gpu-vm/setup.sh setup
bash infra/gpu-vm/setup.sh verify
```

Both commands require the exact slash-terminated GPU root before running Python. Setup waits for host initialization when available, installs the locked Python project with uv, and checks CUDA. Verification records the driver and GPU visible to the host.

By default, setup selects a writable local disk for the caches. Set `LITDATA_CACHE_DIR` to a writable path on a local disk to control the location of the TorchInductor cache, verified shards, and temporary dataset and benchmark files. Set `REPORT_DIR` to change the report destination from `.local/gpu-reports/`.

## Probe and select a workload

Verification downloads one pinned shard into a fresh cache, decodes it to step folders, uploads those files, and packs them with the example item function. The [preparation probe](../../examples/bridgedata/bridge_probe.py) records the four phases separately, including pinned shard identities and bytes, object counts, steps, and measured times.

The [projection](../../examples/bridgedata/gpu_preparation.py) considers tiers of 25,000, 50,000, 100,000, and 200,000 steps. Each tier uses the shortest leading set of whole shards that meets its target. Projections take the larger of the byte-based and step-based estimates for each phase. The three default pins make all four tiers unavailable. An extended pinned catalog is required for GPU workload verification.

Verification takes the largest available tier projected to fit within 3,600 seconds. It starts with fresh shards and applies one deadline across fetch, decode, upload, and pack. On deadline expiry it interrupts the command so it can stop its workers before verification returns. When no tier qualifies, verification keeps the projection evidence and stops.

To measure the same preparation phases on macOS, activate the locked local Python project and supply a separate scoped B2 root. The probe does not require CUDA.

```bash
.venv/bin/python -m examples.bridgedata.bridge_probe \
  --prefix "$B2_SAMPLE_ROOT" --report .work/bridge-probe.json
```

## Reports and cleanup

Open `summary.md` in the report directory for the host checks and logs. The verification command also writes the probe, projection, and workload preparation JSON files. After preparation, the benchmark verifies the packed and raw reads over the full workload. Training runs one fit epoch on CUDA and independently reloads the checkpoint named in the completed B2 receipt. Model metrics and the loss table are in the local training report folder.

The probe and workload receipts record their dataset names as `dataset_id`, including partial preparation. To clean up, use the applicable receipt's dataset name and the same GPU root.

```bash
.venv/bin/b2-dataset-chunks delete DATASET --prefix "$B2_SAMPLE_ROOT" --yes
```
