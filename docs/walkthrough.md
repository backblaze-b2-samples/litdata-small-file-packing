# BridgeData V2 walkthrough

This example downloads three official BridgeData V2 shards (335,150,767 bytes) and uploads 17,224 small objects. Fetch transfers the shards, prepare decodes each step, upload sends each file, and pack reads the raw objects back before publishing chunks. Benchmark reads the whole dataset both ways. Those steps can take a while. Start with the [small text example](../README.md#quick-start) to try the CLI on a smaller input. See the [measured storage counts](evidence.md).

The numbers match the steps below, with dashed orange arrows for BridgeData-specific work and solid blue arrows for reusable operations.

![Nine steps from fetching BridgeData shards to packing, reading, training on, and deleting the dataset in Backblaze B2](walkthrough.svg)

The first pack in a fresh root creates `v1`.

## Before you start

Clone the repository and run these commands from its root. Create a scoped key and keep `B2_SAMPLE_ROOT` exported. The examples use the locked Python environment, so `make setup` also installs the BridgeData dependencies. Use a fresh root and new local output directories for a repeat run. [B2 setup](setup-b2.md)

```bash
make setup
```

## 1. Fetch verified shards

**Example only**. Download the catalog's pinned shards so the next command can decode verified local files. The fetch script calls [`download_shard`](../examples/bridgedata/fetch.py#L63).

```bash
bash examples/bridgedata/fetch.sh
```

**Expected:**

**In the terminal**

- Fetch announces each shard before verifying or downloading it, then reports one total for the verified shards.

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

- Each numbered folder contains `step.json` and the JPEGs for cameras present in that step. Known black placeholders are omitted. Steps without a primary camera stay in the packed data and are skipped during training.

## 3. Upload the raw files

**Reusable**. Upload the prepared folder as individual B2 objects so the benchmark has a per-file baseline. See [`upload`](../src/b2_dataset_chunks/cli.py#L93).

```bash
.venv/bin/b2-dataset-chunks upload bridge .work/bridgedata/steps --prefix "$B2_SAMPLE_ROOT"
```

**Expected:**

**In the terminal**

- Upload reports the destination prefix, file count, and byte total.

**In B2**

- Under `${B2_SAMPLE_ROOT}bridge/raw/`, files keep their relative paths. `owner.json` declares ownership and `upload.json` records the completed inventory.

## 4. Pack a version

**Reusable**. Use the completed raw upload. Group each step folder into one item and use the BridgeData item function to flatten its metadata and keep the camera bytes. See [`pack_dataset`](../src/b2_dataset_chunks/packing.py#L233) and [`build_item`](../examples/bridgedata/item.py#L20).

```bash
.venv/bin/b2-dataset-chunks pack bridge --group-by folder --item-fn examples/bridgedata/item.py:build_item --prefix "$B2_SAMPLE_ROOT"
```

**Expected:**

**In the terminal**

- Pack reports a version, item count, and chunk count. The following commands select the newest ready version automatically. Keep the printed version, such as `v1` on a fresh root, to pin the same data if you pack another version.

**In B2**

- The version prefix contains `owner.json`, the chunks, `manifest.json`, `version.json`, and the final `index.json`.

## 5. Inspect an item and export camera files

**Reusable**. Inspect item zero to see what the trainer will receive. Export its byte fields so you can open a camera frame. See [`inspect_item`](../src/b2_dataset_chunks/inspection.py#L20).

```bash
.venv/bin/b2-dataset-chunks inspect bridge --index 0 --export-dir .work/bridgedata/export --prefix "$B2_SAMPLE_ROOT"
```

**Expected:**

**In the terminal**

- Inspect lists the resolved version, fields, types, and byte sizes. A nonzero size for an `image_N` field indicates a present camera.

**On disk**

- Copy a nonempty export such as `image_0` to `image_0.jpg` and open the copy in an image viewer. Its bytes match the prepared JPEG in step folder `000000` for the same camera slot. Empty exports represent missing cameras.

## 6. Compare cold reads

**Reusable**. Read the same inputs from packed chunks and from individual B2 objects so you can compare HTTP requests. This benchmark runs no model. See [`benchmark`](../src/b2_dataset_chunks/benchmark.py#L199).

```bash
.venv/bin/b2-dataset-chunks benchmark bridge --workers 2 --report-dir .work/bridgedata/reports --prefix "$B2_SAMPLE_ROOT"
```

**Expected:**

**In the terminal**

- Benchmark reports packed and raw reads and prints the local report directory.

**On disk**

- Open `benchmark.md` in the reported directory. Compare the two HTTP data-read counts and their measurement labels. The verification summary covers packed field checksums and raw file hashes.
- `benchmark.json` in the same directory contains the run receipt.

**In B2**

- The run prefix contains `owner.json`, `benchmark.md`, and `run.json`.

## 7. Train from the packed version

**Example only**. Predict robot actions from the primary image, robot state, and instruction. The trainer chooses CUDA, Apple MPS, or CPU in that order and prints why. See [`main`](../examples/bridgedata/train.py#L172) and [`pick_device`](../examples/bridgedata/model.py#L24).

```bash
.venv/bin/python -m examples.bridgedata.train bridge --report-dir .work/bridgedata/reports --prefix "$B2_SAMPLE_ROOT"
```

**Expected:**

**In the terminal**

- Training reports the device, optimizer steps, files and bytes stored, the run prefix, and where it saved the local reports. It safely loads the B2 checkpoint to verify it.
- The `max_cache_size` warning is expected because this example uses a 512 MB cache budget, below LitData's 25 GB recommendation for many loader workers.

**On disk**

- Open `training.md` in the reported directory. The epoch table tracks mean training and validation loss and marks the selected checkpoint. Fit items are shuffled each epoch. Entire episodes are set aside for validation and held-out evaluation.
- The held-out results compare action error with always predicting the average action from the fit episodes, and gripper accuracy with always predicting their most common gripper state. These are local demo metrics. `training.json` and `checkpoint.pt` are in the same directory.

**In B2**

- The completed training run holds `owner.json`, `checkpoint.pt`, and `run.json`.

## 8. List what is stored

**Reusable**. List the dataset's ready raw upload, version, and runs. If an upload or pack was interrupted, the listing also shows its unfinished objects and the cleanup command. See [`list_command`](../src/b2_dataset_chunks/cli.py#L221).

```bash
.venv/bin/b2-dataset-chunks list bridge --prefix "$B2_SAMPLE_ROOT"
```

**Expected:**

- The terminal lists the completed raw upload, packed version, benchmark run, and training run as ready under the chosen root, with zero unfinished records.

## 9. Delete the dataset

**Reusable**. Preview permanent deletion of the raw objects, packed version, and run files owned by the sample for this dataset. Review the prefix before confirming at the prompt. See [`delete`](../src/b2_dataset_chunks/cli.py#L241).

```bash
.venv/bin/b2-dataset-chunks delete bridge --prefix "$B2_SAMPLE_ROOT"
```

**Expected:**

- The terminal reports how many object versions and delete markers were removed.
- The owned objects are gone from the dataset prefix. The local shard cache, exports, and reports are still available under `.work/bridgedata/`.

If a command fails, see [If it does not work](setup-b2.md#if-it-does-not-work).
