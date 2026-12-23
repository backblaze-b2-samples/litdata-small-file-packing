# Use your own data

Install the CLI and configure B2 as in the [quick start](../README.md#quick-start). The commands below use the cloned example inputs so you can paste them from the repository root.

## 1. Pack your own folder

Run this command with the path to your folder in place of `examples/generic/files`. The CLI reads it recursively and stores each file's relative path and bytes. It writes a packed version to B2 directly.

```bash
b2-dataset-chunks pack own-files --folder examples/generic/files
```

Use inspect to see the fields in the first item and export the original file to a new directory.

```bash
b2-dataset-chunks inspect own-files --index 0 --export-dir "$(mktemp -d)"
```

If you need a raw-object comparison for this folder, use [upload](commands.md#upload) and [pack](commands.md#pack) to create a version with raw objects in B2.

## 2. Build your own item

The example folder pairs each `NNN.txt` message with a `NNN.json` label like `{"label": "billing"}`. Group by `stem` to bring files with the same stem and parent together. The example function returns the message as `text` and its class ID as `label`. [`build_item`](../examples/generic/item.py)

```bash
b2-dataset-chunks pack support-pairs --folder examples/generic/files --group-by stem --item-fn examples/generic/item.py:build_item
b2-dataset-chunks inspect support-pairs
```

For a different shape, pass a top-level `build_item(files: list[Path]) -> dict` from your own Python file. It receives temporary copies of the group's files by basename. Return a nonempty flat dictionary using the same keys and exact types for each item. Use UTF-8 `str`, `bytes`, signed 64-bit `int`, or finite `float`. The packer reserves `index`, `checksum`, `packed_checksum`, `type`, and `kind`. Use trusted code because it can access your environment.

## 3. Train with your own code

The [text training example](../examples/generic/train.py) opens `support-pairs` with `open_dataset` and supplies it to LitData's `StreamingDataLoader`. It trains a small classifier on the paired messages. Use the dataset just packed and the same B2 root.

```bash
make setup
.venv/bin/python examples/generic/train.py support-pairs
```

To use the library in a separate project, run the following from the sample clone. It creates a fresh project, installs the library there, and runs one optimizer step using a batch of the packed messages. Use exported B2 settings in the separate project. The globally installed command has its own Python environment.

```bash
training_project="$(mktemp -d)"
(
  cd "$training_project"
  uv init --bare --python 3.12
  uv add git+https://github.com/backblaze-b2-samples/litdata-small-file-packing
  cat > train.py <<'PY'
import torch
from litdata import StreamingDataLoader

from b2_dataset_chunks import open_dataset


def main():
    dataset = open_dataset("support-pairs", shuffle=True)
    loader = StreamingDataLoader(dataset, batch_size=4, num_workers=2, persistent_workers=True)
    batch = next(iter(loader))
    lengths = torch.tensor([[len(text)] for text in batch["text"]], dtype=torch.float32)
    model = torch.nn.Linear(1, 3)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
    loss = torch.nn.functional.cross_entropy(model(lengths), batch["label"])
    loss.backward()
    optimizer.step()
    print(f"Trained on {len(batch['text'])} messages. Loss {loss.item():.6f}")


if __name__ == "__main__":
    main()
PY
  uv run python train.py
)
```

The script and main guard let workers start through multiprocessing on macOS. With `persistent_workers=True`, workers start once and stay alive across epochs.

For another model, keep `open_dataset` and the LitData loader, and adapt the fields, batching, and training loop. Use `benchmark` to compare loading for your dataset. The BridgeData epoch comparison uses its own model and batching code. [Loading benchmark](commands.md#benchmark), [BridgeData epoch comparison](commands.md#compare-a-bridgedata-training-epoch)

Call `check_item(dataset, item)` on an individual item from `open_dataset` to verify its position, checksums, and payload against the version's manifest. It raises a storage error on a mismatch and loads the manifest once per dataset.

### Dataset options

`shuffle=True` and `seed` set a reproducible shuffled order. `transform` converts each item as it is read. `max_cache_size` sets the budget for the temporary chunk cache. See [LitData](https://github.com/Lightning-AI/litdata) for other `StreamingDataset` options.

```python
from b2_dataset_chunks import open_dataset


def message_length(item):
    return {"length": len(item["text"]), "label": item["label"]}


dataset = open_dataset(
    "support-pairs", shuffle=True, seed=7, transform=message_length, max_cache_size="512MB",
)
item = next(iter(dataset))
print(f"First shuffled message has {item['length']} characters")
```

If LitData prints `PrepareChunksThread CRASHED` with `cannot schedule new futures after shutdown` as this snippet exits after printing its result, the message is harmless because only background chunk prefetch was interrupted.

Use `check_item` before changing any fields if you need to verify the original item against its manifest.

### Batch byte fields

The loader calls `collate_fn` with a list of items. This function converts each file to a byte tensor and keeps the tensors in a list so different file sizes can share a batch.

```python
import torch
from litdata import StreamingDataLoader

from b2_dataset_chunks import open_dataset


def collate_files(items):
    return {
        "path": [item["path"] for item in items],
        "data": [torch.tensor(list(item["data"]), dtype=torch.uint8) for item in items],
    }


dataset = open_dataset("own-files")
loader = StreamingDataLoader(dataset, batch_size=4, num_workers=0, collate_fn=collate_files)
batch = next(iter(loader))
print(f"Collated {len(batch['data'])} byte tensors")
```

### Hold out validation items

Use disjoint item ranges for independent samples, then shuffle the fitting subset. Keep the original dataset alive while using its subsets so their verified index and cache stay available. For related samples, choose the two sets of indexes by group so related items stay together.

```python
from b2_dataset_chunks import open_dataset

dataset = open_dataset("support-pairs", seed=7)
split_at = 4 * len(dataset) // 5
fit = dataset.subset(slice(0, split_at))
validation = dataset.subset(slice(split_at, None))
fit.set_shuffle(True)
print(f"{len(fit)} fit items, {len(validation)} validation items")
```

## Pack files already in B2

Use a slash-terminated source in the same bucket and outside the target dataset's prefix. The key also needs list and read access to that source. To pack the target dataset's own raw upload, run `pack DATASET` without a source flag. [B2 key reach](setup-b2.md#existing-files-outside-the-root)

```bash
printf 'Existing B2 source prefix: '
read -r SOURCE_PREFIX
b2-dataset-chunks pack existing-files --from-prefix "$SOURCE_PREFIX"
```

Cleanup preserves the external source. The sample owns every version at each object name it declares, so keep other tools from writing under the sample root.

## Clean up

Run each delete only for the dataset you created. Check the preview before confirming.

```bash
b2-dataset-chunks delete own-files
b2-dataset-chunks delete support-pairs
b2-dataset-chunks delete existing-files
```
