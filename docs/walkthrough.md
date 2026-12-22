# BridgeData V2 walkthrough

This example downloads three official BridgeData V2 shards (335,150,767 bytes) and uploads 17,224 small objects. Fetch transfers the shards, prepare decodes each step, upload sends each file, and pack reads the raw objects back before publishing chunks. Benchmark reads the whole dataset both ways. Those steps can take a while. Start with the [small text example](../README.md#quick-start) to try the CLI on a smaller input. See the [measured storage counts](evidence.md).

## Before you start

Clone the repository and run these commands from its root. Create a scoped key and keep `B2_SAMPLE_ROOT` exported. The examples use the locked Python environment, so `make setup` also installs the BridgeData dependencies. Use a fresh root and new local output directories for a repeat run. [B2 setup](setup-b2.md)

```bash
make setup
```

## 1. Fetch verified shards

**Example only**. Download the catalog's pinned shards so the next command can decode verified local files. The fetch script calls [`download_shard`](../examples/bridgedata/fetch.py#L63).

```bash
bash examples/fetch.sh
```

**Expected:**

**In the terminal**

- Fetch reports that each selected shard was verified, including any reused from the cache.

**On disk**

- The verified TFRecord files are in `.work/bridgedata/shards/`.

## 2. Prepare step folders

**Example only**. Decode the cached shards into ordinary folders, one per robot step. This makes the original JPEG bytes and the step's metadata available to the generic uploader. See [`prepare_shards`](../examples/bridgedata/prepare.py#L33).

```bash
.venv/bin/python -m examples.bridgedata.prepare --output-dir .work/bridgedata/steps
```

**Expected:**

**In the terminal**

- Prepare reports the number of decoded steps and their destination.

**On disk**

- Each numbered folder contains `step.json` and the JPEGs for cameras present in that step. Known black placeholder views are omitted.

## 3. Upload the raw files

**Reusable**. Upload the prepared folder as individual B2 objects so the benchmark has a per-file baseline. See [`upload`](../src/b2_dataset_chunks/cli.py#L91).

```bash
.venv/bin/b2-dataset-chunks upload bridge .work/bridgedata/steps --prefix "$B2_SAMPLE_ROOT"
```

**Expected:**

**In the terminal**

- Upload reports the destination prefix, file count, and byte total.

**In B2**

- Under `${B2_SAMPLE_ROOT}bridge/raw/`, each file has its original relative path. `upload.json` records the completed inventory.

## 4. Pack a version

**Reusable**. Use the completed raw upload. Group each step folder into one item and use the BridgeData item function to flatten its metadata and keep the camera bytes. See [`pack_dataset`](../src/b2_dataset_chunks/packing.py#L216) and [`build_item`](../examples/bridgedata/item.py#L20).

```bash
.venv/bin/b2-dataset-chunks pack bridge --group-by folder --item-fn examples/bridgedata/item.py:build_item --prefix "$B2_SAMPLE_ROOT"
```

**Expected:**

**In the terminal**

- Pack reports a version, item count, and chunk count. The following commands select the newest ready version automatically. Keep the printed version, such as `v1` on a fresh root, to pin the same data if you pack another version.

**In B2**

- The version prefix contains the chunks, `manifest.json`, `version.json`, and the ready marker `index.json`.

## 5. Inspect an item and export camera files

**Reusable**. Inspect item zero to see what the trainer will receive. Export its byte fields so you can open a camera frame. See [`inspect_item`](../src/b2_dataset_chunks/inspection.py#L32).

```bash
.venv/bin/b2-dataset-chunks inspect bridge --index 0 --export-dir .work/bridgedata/export --prefix "$B2_SAMPLE_ROOT"
```

**Expected:**

**In the terminal**

- Inspect lists the resolved version, fields, types, and byte sizes. A nonzero size for an `image_N` field indicates a present camera.

**On disk**

- For each exported field with a nonzero size, open `.work/bridgedata/export/image_N` as a JPEG. Its bytes match `.work/bridgedata/steps/000000/image_N.jpg` for the same camera slot. Empty exports represent missing cameras.

## 6. Compare cold reads

**Reusable**. Read the same inputs from packed chunks and from individual B2 objects so you can compare HTTP requests. This benchmark runs no model. See [`benchmark`](../src/b2_dataset_chunks/benchmark.py#L185).

```bash
.venv/bin/b2-dataset-chunks benchmark bridge --workers 2 --report-dir .work/bridgedata/reports --prefix "$B2_SAMPLE_ROOT"
```

**Expected:**

**In the terminal**

- Benchmark reports packed and raw reads and prints the local report directory.

**On disk**

- Open `benchmark.md` in the reported directory under `.work/bridgedata/reports/`. Compare both HTTP request counts and their measurement labels. Check the verification summary for the packed field checksums and raw file hashes.
- `benchmark.json` in the same directory contains the run receipt.

## 7. Train from the packed version

**Example only**. Read packed items from B2 and train the example to predict robot actions from the primary image, robot state, and instruction. The trainer chooses CUDA if PyTorch detects it, otherwise Apple MPS if available, otherwise CPU. It prints the choice and reason. See [`main`](../examples/bridgedata/train.py#L99) and [`pick_device`](../examples/bridgedata/model.py#L24).

```bash
.venv/bin/python -m examples.bridgedata.train bridge --report-dir .work/bridgedata/reports --prefix "$B2_SAMPLE_ROOT"
```

**Expected:**

**In the terminal**

- Training reports which device it selected, where it saved the reports, and that it verified the checkpoint read back from B2.

**On disk**

- Open `training.md` in the reported directory under `.work/bridgedata/reports/`. Check the device, episode splits, and the loss by optimizer step. `training.json` contains the same run's recorded results.
- Training metrics stay in the local reports and are unsuitable for model benchmarking.

**In B2**

- The completed training run holds `run.json` and `checkpoint.pt`.

## 8. List what is stored

**Reusable**. List completed records for the dataset so you can see which raw upload, version, and runs cleanup will target. See [`list_command`](../src/b2_dataset_chunks/cli.py#L213).

```bash
.venv/bin/b2-dataset-chunks list bridge --prefix "$B2_SAMPLE_ROOT"
```

**Expected:**

- The terminal lists a completed raw upload, a packed version, a benchmark run, and a training run under the chosen root.

## 9. Delete the dataset

**Reusable**. Preview permanent deletion of the raw objects, packed version, and run files owned by the sample for this dataset. Review the prefix before confirming at the prompt. See [`delete`](../src/b2_dataset_chunks/cli.py#L228).

```bash
.venv/bin/b2-dataset-chunks delete bridge --prefix "$B2_SAMPLE_ROOT"
```

**Expected:**

- The terminal reports how many object versions and delete markers were removed.
- The owned objects are gone from the dataset prefix. The local shard cache, exports, and reports are still available under `.work/bridgedata/`.

If a command fails, see [If it does not work](setup-b2.md#if-it-does-not-work).
