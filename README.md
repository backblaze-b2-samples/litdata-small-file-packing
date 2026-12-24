# LitData Small File Packing

Pack any folder of files into LitData chunks on [Backblaze B2 Cloud Storage](https://www.backblaze.com/sign-up/ai-cloud-storage?utm_source=github&utm_medium=referral&utm_campaign=ai_artifacts&utm_content=b2ai-litdata-small-file-packing), then stream the items into your Python training code. The CLI accepts arbitrary file types and keeps each file's relative path and bytes by default. BridgeData V2 is the realistic example. It groups robot camera images and step metadata for PyTorch training.

Use this when the dataset does not fit on the training machine's disk or you want to avoid copying it to every training machine.

**Your own folder: one command.** Run `b2-dataset-chunks pack my-data --folder ./my-files` after setup.

| Part | What to reuse |
| --- | --- |
| [CLI and Python library](src/b2_dataset_chunks/) | Pack, inspect, stream, compare reads, and clean up your datasets. |
| [Small text example](examples/generic/files/) | Try the CLI with short support messages and label files. |
| [BridgeData V2 example](examples/bridgedata/) | Compare packed and raw training epochs, then train ResNet-18 from chunks. |

## Which guide do I need?

- [Use your own data](docs/adapt.md) to pack a folder, customize items, and load them in your training code.
- [Complete BridgeData V2 walkthrough](docs/walkthrough.md) to measure loading with `benchmark`, measure one training epoch with `compare`, and train the example model.
- [GPU VM guide](infra/gpu-vm/README.md) to run the measurements on an NVIDIA GPU.

## Example output

The [walkthrough](docs/walkthrough.md) reads 23,718 robot steps. On a VM with one NVIDIA A16 GPU and packed disk use capped at 512 MB for a 1.24 GB dataset, these are medians of three runs. [Method](docs/evidence.md)

| BridgeData V2 | Raw files | Packed | Speedup in this run |
| --- | ---: | ---: | ---: |
| **Train one epoch** | 132.5 s | 42.7 s | **3.1×** |
| Wait for data in that epoch | 93.5 s | 4.1 s | |
| **Load every item, without decoding images** | 126.9 s | 8.1 s | **About 16×** |
| Objects to read | 68,650 | 81 | |

Results depend on network, data, and account request limit.

## Why Backblaze B2

Keep one copy of the dataset in B2 and train on whichever GPU machine you have. LitData streams the packed chunks through B2's [S3-compatible API](https://www.backblaze.com/docs/cloud-storage-s3-compatible-api), so each machine needs disk space for a cache, not for the whole dataset.

With a cache smaller than the dataset, every epoch downloads the data again. B2 includes a free egress allowance, plus free egress to several compute partners. See [current pricing](https://www.backblaze.com/cloud-storage/pricing?utm_source=github&utm_medium=referral&utm_campaign=ai_artifacts&utm_content=b2ai-litdata-small-file-packing).

## Quick start

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). Create a private bucket and a scoped application key, then export the root from the [B2 setup guide](docs/setup-b2.md). The command uses your environment variables and fills gaps from a local `.env` in the current directory.

`b2-dataset-chunks` is a sample separate from the official B2 CLI. Install it globally and clone this repository for the example inputs. If the command is missing from your shell after installation, run `uv tool update-shell` and open a new shell with the same B2 root exported.

Tests use Python 3.12 with LitData 0.2.78, PyTorch 2.16.0, boto3 1.45.5, and python-dotenv 1.2.4. The BridgeData example adds NumPy 2.5.5 and Pillow 13.0.0. The GPU results above used the versions locked at the [measured commit](docs/evidence.md). A global install can resolve newer versions.

```bash
uv tool install --python 3.12 git+https://github.com/backblaze-b2-samples/litdata-small-file-packing
git clone https://github.com/backblaze-b2-samples/litdata-small-file-packing
cd litdata-small-file-packing
```

Pack the example directly from disk. Each text or label file becomes one item. Inspect the new version, export its first file to a fresh directory, and list what is ready in B2.

```bash
b2-dataset-chunks pack support-files --folder examples/generic/files
b2-dataset-chunks inspect support-files --index 0 --export-dir "$(mktemp -d)"
b2-dataset-chunks list support-files
```

Open the export directory shown in the terminal. Item zero is `001.json`, the JSON label for the first support message. To keep the text and label together in one item, follow the [custom item example](docs/adapt.md#2-build-your-own-item).

### Load items in your training code

Try the loader on `support-files` before deleting it. Run this from the clone with the same B2 settings. `uv sync` creates the project environment for Python imports. The globally installed command has its own environment.

```bash
uv sync --locked --python 3.12
.venv/bin/python - <<'PY'
from litdata import StreamingDataLoader
from b2_dataset_chunks import open_dataset

dataset = open_dataset("support-files")
loader = StreamingDataLoader(dataset, batch_size=4, num_workers=0, collate_fn=list)
batch = next(iter(loader))
print([(item["path"], len(item["data"])) for item in batch])
PY
```

Each default item has `path` (str), `data` (bytes), `index` (int), and `checksum` (str). `collate_fn=list` keeps the items together without stacking variable-length bytes. Next, [use your own data](docs/adapt.md) or follow the [BridgeData V2 walkthrough](docs/walkthrough.md).

### Clean up

When you're done, preview deletion of the B2 objects this sample owns for `support-files` and confirm at the prompt. The exported copy stays on disk.

```bash
b2-dataset-chunks delete support-files
```

## Reference architecture

Pack once from a local folder, files stored with `upload`, or an existing prefix in the same bucket. Training machines then stream chunks from B2 without copying the whole dataset first.

```mermaid
flowchart TB
    F["Local folder"] -->|pack --folder| P["LitData pack<br/>and verify"]
    R[("Raw upload<br/>in B2")] -->|pack| P
    E[("Existing<br/>B2 prefix")] -->|pack --from-prefix| P
    P -->|index published last| V[("Packed chunks<br/>in B2")]
    V -->|chunks on demand| D["open_dataset<br/>and data loader"]
    D --> T["Your PyTorch<br/>training code"]
```

- **Reusable with your own files:** `pack`, `open_dataset`, and LitData's `StreamingDataLoader`. `open_dataset` keeps chunks in a temporary local cache. Set `max_cache_size` to limit its disk use.
- **Added by the BridgeData V2 example:** it prepares the robot data, defines each item, and compares loading from chunks and individual files over one training epoch.

## Benchmark your own data

`pack --folder` writes only the packed version to B2. `benchmark` rejects it because there are no raw objects to read. For a per-file baseline, upload your folder and pack the completed raw upload. Replace `my-data` and `./my-files` with your dataset name and folder.

```bash
b2-dataset-chunks upload my-data ./my-files
b2-dataset-chunks pack my-data
b2-dataset-chunks benchmark my-data
```

## When to use it

Use it when your code reads many small files across repeated training passes and can use a LitData loader. Pack from a local folder, a raw upload, or files in an existing prefix in the configured bucket.

For files already suitable for efficient sequential reads, measure before adding a packed copy. Keep raw files if you still need independent access by object key.

## Limits

- Packing stages inputs and verifies the packed copy locally. Allow disk space for both and use one writer per dataset.
- Each open dataset owns a temporary chunk cache. The comparisons default to a 512 MB packed cache or the minimum for their worker count, whichever is larger. If the dataset exceeds the limit, chunks are downloaded again each epoch. The BridgeData trainer uses a 4 GB cache.
- Training code defines the model and how it batches the item fields. The BridgeData trainer expects BridgeData items.

## FAQ

**Can I pack data already in B2?**  
Yes. Pass `--from-prefix` and grant the key list and read access to that source. The command writes to the sample root and leaves source objects in place.

**Can I pair files or add labels?**  
Yes. Pass a trusted Python item function and select a grouping mode. The function defines the fields a training script receives.

**Do I need a GPU?**  
The CLI, loading benchmark, and small text example run on CPU. BridgeData comparison and training choose CUDA, then Apple MPS, then CPU.

**What should I check after AccessDenied?**  
Match the configured bucket and root to the application key, including the trailing slash. [Troubleshooting](docs/setup-b2.md#if-it-does-not-work)

## Docs and license

- [Commands and other ways to install](docs/commands.md)
- [B2 bucket and key setup](docs/setup-b2.md)
- [Architecture](ARCHITECTURE.md) and [verification](docs/verification.md)

The code is [MIT licensed](LICENSE). The [BridgeData V2 project](https://rail-berkeley.github.io/bridgedata/) provides the example data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [third-party notices](THIRD_PARTY_NOTICES.md).
