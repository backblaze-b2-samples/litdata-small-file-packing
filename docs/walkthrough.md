# BridgeData V2 walkthrough

The default 12 shards download **1,361,733,693 bytes** and contain **23,718 robot steps**. The upload writes **68,650 data objects** totaling **1,240,573,190 bytes**. For a small trial, use the [README quick start](../README.md#quick-start). See [Backblaze B2 pricing](https://www.backblaze.com/cloud-storage/pricing).

| Step | Raw GETs | Raw bytes | Packed bytes read |
| --- | ---: | ---: | ---: |
| Pack | 68,650 | 1,240,573,190 | 0 |
| Compare loading, 3 reads per side | 205,950 | 3,721,719,570 | 3 × packed size (about 3.72 GB) |
| Compare a training epoch, 3 reads per side | 205,950 | 3,721,719,570 | 4 × packed size (about 4.96 GB) |
| Train | 0 | 0 | 1 × packed size (about 1.24 GB) |

These totals cover dataset reads before retries. Pack verifies chunks on local disk and prints the exact packed size, including the index. Use that size to calculate the packed totals. The epoch comparison includes one untimed packed pass in a separate cache to prepare model inputs. Training uses a 4 GB cache, which holds this packed dataset across its training and validation passes.

## Before you start

Run these commands from the clone. Create a scoped key for the root shown below. [B2 setup](setup-b2.md)

To measure on a GPU VM, run steps 1 to 5 where you prepare the data and steps 6 to 8 on the VM. [GPU VM guide](../infra/gpu-vm/README.md)

```bash
export B2_SAMPLE_ROOT="litdata-small-file-packing/"
make setup
source .venv/bin/activate
```

Activation lasts only in the current terminal. You can customize the root or set it per command with `--prefix`. Keep it within the prefix your key was created for.

The numbers match the steps below, with dashed orange arrows for BridgeData-specific work and solid blue arrows for reusable operations.

![Ten steps to fetch, prepare, upload, pack, inspect, compare loading, compare a training epoch, train, list, and delete BridgeData in Backblaze B2](walkthrough.svg)

The first pack in a fresh root creates `v1`. Use new local output directories for a repeat run.

## 1. Fetch verified shards

**Example only**. Download the catalog's pinned shards so the next command can decode verified local files. The fetch command calls [`download_shard`](../examples/bridgedata/fetch.py#L63).

```bash
python -m examples.bridgedata.fetch
```

**Expected:**

**In the terminal**

- Fetch announces each shard before verifying or downloading it, then reports one total for the verified shards.

**On disk**

- The verified TFRecord files are in `.work/bridgedata/shards/`.

## 2. Prepare step folders

**Example only**. Decode the cached shards into ordinary folders, one per robot step. This makes the original JPEG bytes and the step's metadata available to the generic uploader. See [`prepare_shards`](../examples/bridgedata/prepare.py#L33).

```bash
python -m examples.bridgedata.prepare --output-dir .work/bridgedata/steps
```

**Expected:**

**In the terminal**

- Prepare reports the number of decoded steps and their destination.

**On disk**

- Each numbered folder contains `step.json` and the JPEGs for cameras present in that step. Known black placeholders are omitted. Steps without any camera stay in the packed data and are skipped when fitting the trainer.

## 3. Upload the raw files

**Reusable**. Upload the prepared folder as individual B2 objects so the benchmark has a per-file baseline. See [`upload`](../src/b2_dataset_chunks/cli.py#L94).

```bash
b2-dataset-chunks upload bridge .work/bridgedata/steps
```

**Expected:**

**In the terminal**

- Upload reports the destination prefix, file count, and byte total.

**In B2**

- Under `${B2_SAMPLE_ROOT}bridge/raw/`, files keep their relative paths. `owner.json` declares ownership and `upload.json` records the completed inventory.

## 4. Pack a version

**Reusable**. Use the completed raw upload. Group each step folder into one item and use the BridgeData item function to flatten its metadata and keep the camera bytes. See [`pack_dataset`](../src/b2_dataset_chunks/packing.py#L246) and [`build_item`](../examples/bridgedata/item.py#L20).

```bash
b2-dataset-chunks pack bridge --group-by folder --item-fn examples/bridgedata/item.py:build_item
```

**Expected:**

**In the terminal**

- Pack reports a version, item and chunk counts, and the packed byte total. The following commands select the newest ready version automatically. Keep the printed version, such as `v1` on a fresh root, to pin the same data if you pack another version.

**In B2**

- The version prefix contains `owner.json`, the chunks, `manifest.json`, `version.json`, and the final `index.json`.

## 5. Inspect an item and export camera files

**Reusable**. Inspect item zero to see what the trainer will receive. Export its byte fields so you can open a camera frame. See [`inspect_item`](../src/b2_dataset_chunks/inspection.py#L20).

```bash
b2-dataset-chunks inspect bridge --index 0 --export-dir .work/bridgedata/export
```

**Expected:**

**In the terminal**

- Inspect lists the resolved version, fields, types, and byte sizes. A nonzero size for an `image_N` field indicates a present camera.

**On disk**

- Copy a nonempty export such as `image_0` to `image_0.jpg` and open the copy in an image viewer. Its bytes match the prepared JPEG in step folder `000000` for the same camera slot. Empty exports represent missing cameras.

## 6. Compare loading

**Reusable**. Use `benchmark` to find how much sooner data loads from chunks. It works with any dataset that has a raw source in B2. It verifies the same items on both sides, starting each read with an empty cache. See [`benchmark`](../src/b2_dataset_chunks/benchmark.py#L132).

```bash
b2-dataset-chunks benchmark bridge --report-dir .work/bridgedata/reports
```

Without request rejections, each small file still needs its own request and network round trip. Raw reads need many requests in parallel to keep data moving. Chunks need far fewer requests. Both comparisons default to 12 raw workers with up to 32 file downloads each, and 8 packed workers.

B2 limits request rates per account. Above the limit, it responds with `503 SlowDown` and the client waits and retries, so the advantage depends on the account's limit. Packing lowers the number of requests, and you can ask for a higher limit if your workload needs one. [Current limits and how to request an increase](https://www.backblaze.com/docs/en/cloud-storage-rate-limits)

Both comparisons alternate which side goes first over three repetitions. They wait before the first measurement and before any measurement that follows a raw read, so requests from packing or a previous run have time to clear. The report records the wait. On a slow connection, packed reads can tie with or be slower than individual file reads because bandwidth limits throughput even when packing reduces the request count. Use a machine with a fast link to B2 to compare them.

**Expected:**

**In the terminal**

- Benchmark reports packed and raw reads and prints the local report directory.

**On disk**

- Open `benchmark.md` in the reported directory. Compare median and range across reads, and check the HTTP data-read counts and their measurement labels. The verification summary covers packed field checksums and raw file hashes.
- `run.json` in the same directory contains the run receipt.

**In B2**

- The run prefix contains `owner.json`, `benchmark.md`, and `run.json`.

## 7. Compare a training epoch

**Example only**. Use `compare` to find how much sooner one BridgeData training epoch finishes with chunks. Each run trains the same ResNet-18 model with the same settings and batch size. The report separates time waiting for data from time training. See [comparison command](../examples/bridgedata/compare.py).

```bash
python -m examples.bridgedata.compare bridge --report-dir .work/bridgedata/reports
```

Both comparisons budget 512 MB by default for packed measurements of this roughly 1.24 GB dataset. LitData downloads chunks ahead, uses them, and deletes them while the epoch continues. To set `--cache-limit`, multiply loader workers by chunks to keep ahead per worker and by chunk size. The command requires at least three times the largest chunk per packed worker and raises the default if needed. Chunk size mainly affects speed. The cache budget determines how many chunks fit at once. A dataset larger than the cache is downloaded again every epoch.

**Expected:**

- Compare prints its local report directory. Open `comparison.md` or `comparison.json` for the epoch times, cache limit, peak disk use, and machine details.
- The B2 run contains `owner.json`, both comparison reports, and `run.json`.

## 8. Train from the packed version

**Example only**. Train ResNet-18 to predict robot actions from all available camera images at 128 × 128 pixels, arm state, and instruction. The trainer chooses CUDA, Apple MPS, or CPU in that order. It uses mixed precision on NVIDIA GPUs that support bfloat16. See [training command](../examples/bridgedata/train.py).

```bash
python -m examples.bridgedata.train bridge --report-dir .work/bridgedata/reports
```

**Expected:**

**In the terminal**

- Training reports the device, optimizer steps, files and bytes stored, the run prefix, and where it saved the local reports. It safely loads the B2 checkpoint to verify it.

**On disk**

- The local directory contains `training.md`, `training.json`, and `checkpoint.pt`. The trainer shuffles fit items each epoch and selects a checkpoint using separate validation episodes.

**In B2**

- The completed training run holds `owner.json`, `checkpoint.pt`, and `run.json`.

## 9. List what is stored

**Reusable**. List the dataset's ready raw upload, version, and runs. If an upload or pack was interrupted, the listing also shows its unfinished objects and the cleanup command. See [`list_command`](../src/b2_dataset_chunks/cli.py#L249).

```bash
b2-dataset-chunks list bridge
```

**Expected:**

- The terminal lists the completed raw upload, packed version, benchmark run, comparison run, and training run as ready under the chosen root, with zero unfinished records.

## 10. Delete the dataset

**Reusable**. Preview permanent deletion of the raw objects, packed version, and run files owned by the sample for this dataset. Review the prefix before confirming at the prompt. See [`delete`](../src/b2_dataset_chunks/cli.py#L272).

```bash
b2-dataset-chunks delete bridge
```

**Expected:**

- The terminal reports how many object versions and delete markers were removed.
- The owned objects are gone from the dataset prefix. The local shard cache, exports, and reports are still available under `.work/bridgedata/`.

If a command fails, see [If it does not work](setup-b2.md#if-it-does-not-work).
