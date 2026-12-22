# Use your own data

Install the CLI and configure B2 as in the [quick start](../README.md#quick-start). The commands below use the cloned example inputs so you can paste them from the repository root.

## 1. Pack your own folder

Run this command with the path to your folder in place of `examples/generic/files`. The CLI reads it recursively and stores each file's relative path and bytes. It writes a packed version to B2 directly.

```bash
b2-dataset-chunks pack own-files --folder examples/generic/files --prefix "$B2_SAMPLE_ROOT"
```

Use inspect to see the fields in the first item and export the original file to a new directory.

```bash
b2-dataset-chunks inspect own-files --index 0 --export-dir "$(mktemp -d)" --prefix "$B2_SAMPLE_ROOT"
```

If you need a raw-object comparison for this folder, use [upload and pack](commands.md#core-cli) to create a version with raw objects in B2.

## 2. Build your own item

The example folder pairs each `NNN.txt` message with a `NNN.json` label like `{"label": "billing"}`. Group by `stem` to bring files with the same stem and parent together. The example function returns the message as `text` and its class ID as `label`. [`build_item`](../examples/generic/item.py)

```bash
b2-dataset-chunks pack support-pairs --folder examples/generic/files --group-by stem --item-fn examples/generic/item.py:build_item --prefix "$B2_SAMPLE_ROOT"
b2-dataset-chunks inspect support-pairs --prefix "$B2_SAMPLE_ROOT"
```

For a different item shape, write a top-level `build_item(files: list[Path]) -> dict` in your own Python file and pass its path and function name to the same flag. Use the same keys and exact value types in every item. Supported values are UTF-8 `str`, `bytes`, signed 64-bit `int`, and finite `float`. The packer adds `index`, `checksum`, and `packed_checksum`. Keep those names out of your return value. The CLI, B2 layout, and reader work as before. Run functions from trusted code because they execute locally with access to your environment.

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
  uv run python - <<'PY'
import torch
from litdata import StreamingDataLoader

from b2_dataset_chunks import open_dataset

dataset = open_dataset("support-pairs", shuffle=True)
loader = StreamingDataLoader(dataset, batch_size=4, num_workers=0)
batch = next(iter(loader))
lengths = torch.tensor([[len(text)] for text in batch["text"]], dtype=torch.float32)
model = torch.nn.Linear(1, 3)
optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
loss = torch.nn.functional.cross_entropy(model(lengths), batch["label"])
loss.backward()
optimizer.step()
PY
)
```

For another model, use your own training script. Keep the call to `open_dataset("support-pairs", shuffle=True)` or supply a dataset name and version of your own. Change the model, field handling, batching, and training loop to suit your items. The loader still handles streaming. [`open_dataset`](../src/b2_dataset_chunks/__init__.py)

## Pack files already in B2

Use the existing files as a read-only source. The source must be in the configured bucket and disjoint from the packed destination. The key must be able to list and read it while retaining access to the write root. Enter a slash-terminated source prefix at the prompt. [B2 key reach](setup-b2.md#existing-files-outside-the-root)

```bash
printf 'Existing B2 source prefix: '
read -r SOURCE_PREFIX
b2-dataset-chunks pack existing-files --from-prefix "$SOURCE_PREFIX" --prefix "$B2_SAMPLE_ROOT"
```

Use the same inspect and streaming calls with the new dataset name. Cleanup removes only the packed dataset's owned objects and preserves the source.

## Clean up

Run each delete only for the dataset you created. Check the preview before confirming.

```bash
b2-dataset-chunks delete own-files --prefix "$B2_SAMPLE_ROOT"
b2-dataset-chunks delete support-pairs --prefix "$B2_SAMPLE_ROOT"
b2-dataset-chunks delete existing-files --prefix "$B2_SAMPLE_ROOT"
```
