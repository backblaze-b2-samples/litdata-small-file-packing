# Commands

## Install

Use Python 3.12. See the [quick start](../README.md#quick-start) for global installation, or run help without a persistent install.

```bash
uvx --python 3.12 --from git+https://github.com/backblaze-b2-samples/litdata-small-file-packing b2-dataset-chunks --help
```

From the clone, use `make install` for an editable global command. For the locked project environment and the Python examples, run `make setup` and `source .venv/bin/activate` at the repo root.

## Core CLI

Configure B2 using the [setup guide](setup-b2.md). Pass subcommand options after the subcommand name.

### CLI help and version

Find commands or show the installed version. [`build_parser`](../src/b2_dataset_chunks/cli.py#L285)

Usage `b2-dataset-chunks --help` or `b2-dataset-chunks --version`

- `-h, --help` (off) shows help.
- `--version` (off) shows the installed version.

```bash
b2-dataset-chunks --help
```

Writes nothing to B2.

### Upload

Copy original files and relative paths to B2. An incomplete upload can resume if the local inventory matches. [`upload`](../src/b2_dataset_chunks/cli.py#L93)

Usage `b2-dataset-chunks upload DATASET FOLDER [options]`

- `-h, --help` (off) shows help.
- `--prefix PREFIX` (default `B2_SAMPLE_ROOT`) sets the B2 root.
- `--json` (off) prints the result as JSON.
- `--include-sensitive-files` (off) allows inputs such as `.git` and local environment files. Review them before upload.

```bash
b2-dataset-chunks upload my-data ./my-files
```

Writes raw files, `owner.json`, and the completed `upload.json` to B2.

### Pack

Pack verified inputs into LitData chunks. Without a source option, pack uses the dataset's completed raw upload. [`pack_dataset`](../src/b2_dataset_chunks/packing.py#L233)

Usage `b2-dataset-chunks pack DATASET [options]`

- `-h, --help` (off) shows help.
- `--prefix PREFIX` (default `B2_SAMPLE_ROOT`) sets the B2 root.
- `--json` (off) prints the result as JSON.
- `--folder DIR` (unset) reads directly from disk. Use at most one source option.
- `--from-prefix PREFIX` (unset) reads from an existing B2 prefix.
- `--chunk-size SIZE` (default `16MB`) sets the target chunk size in LitData size syntax.
- `--workers N` (default `4`) sets the worker count. Each active worker writes its own chunks.
- `--group-by MODE` (default `file`) groups by `file`, `stem`, or `folder`.
- `--item-fn FILE:FUNCTION` (unset) runs a trusted local item function.
- `--include-sensitive-files` (off) allows inputs such as `.git` and local environment files with `--folder`. Review them before packing.

```bash
b2-dataset-chunks pack my-data
```

Writes a new version to B2 with `owner.json`, chunks, `manifest.json`, `version.json`, and the final `index.json`.

### Inspect

Read one item and show its fields, types, sizes, and scalar previews. The version defaults to the newest ready version. [`inspect_item`](../src/b2_dataset_chunks/inspection.py#L20)

Usage `b2-dataset-chunks inspect DATASET [VERSION] [options]`

- `-h, --help` (off) shows help.
- `--prefix PREFIX` (default `B2_SAMPLE_ROOT`) sets the B2 root.
- `--json` (off) prints the result as JSON.
- `--index N` (default `0`) selects a zero-based item.
- `--export-dir DIR` (unset) exports byte fields locally, using the original relative path for default items or field names for custom items.

```bash
b2-dataset-chunks inspect my-data --index 0
```

Writes nothing to B2.

### Benchmark

Compare verified cold packed and per-object reads. Use a version made from a raw upload or `--from-prefix`. The version defaults to the newest ready version. [`benchmark`](../src/b2_dataset_chunks/benchmark.py#L199)

Usage `b2-dataset-chunks benchmark DATASET [VERSION] [options]`

- `-h, --help` (off) shows help.
- `--prefix PREFIX` (default `B2_SAMPLE_ROOT`) sets the B2 root.
- `--json` (off) prints the result as JSON.
- `--workers N` (default `2`) sets the packed reader count, capped by item count. One worker reads in-process.
- `--report-dir DIR` (default `reports`) sets the local destination for `benchmark.md` and `run.json`.

```bash
b2-dataset-chunks benchmark my-data
```

Writes `owner.json`, `benchmark.md`, and the completed `run.json` to B2.

### List

Show ready and unfinished uploads, versions, and runs. Omit the dataset to list the configured root. [`list_command`](../src/b2_dataset_chunks/cli.py#L221)

Usage `b2-dataset-chunks list [DATASET] [options]`

- `-h, --help` (off) shows help.
- `--prefix PREFIX` (default `B2_SAMPLE_ROOT`) sets the B2 root.
- `--json` (off) prints the result as JSON.

```bash
b2-dataset-chunks list my-data
```

Writes nothing to B2.

### Delete

Preview permanent removal of owned object versions and delete markers. Review the preview before confirming. [`delete`](../src/b2_dataset_chunks/cli.py#L241)

Usage `b2-dataset-chunks delete DATASET [options]`

- `-h, --help` (off) shows help.
- `--prefix PREFIX` (default `B2_SAMPLE_ROOT`) sets the B2 root.
- `--json` (off) prints the result as JSON.
- `--version VERSION` (unset) limits deletion to one version. Use at most one of the version and run options.
- `--run RUN` (unset) limits deletion to one run.
- `--yes` (off) accepts the preview without a terminal prompt.

```bash
b2-dataset-chunks delete my-data
```

Writes nothing to B2. Deletes the selected owned objects.

### Input rules

- Start dataset names with an ASCII letter or digit. Use up to 128 letters, digits, underscores, or hyphens.
- Use a nonempty folder of regular files. The CLI rejects symlinks and names that collide after Unicode normalization. Upload reserves top-level `owner.json` and `upload.json` and rejects B2 keys with control characters or more than 1,024 UTF-8 bytes, including the prefix.
- Groups with several files require `--item-fn`. Use filename-safe names for custom byte fields you plan to export.
- A `--from-prefix` source must be outside the target dataset. For its own raw upload, run `pack DATASET`. Packing another sample raw upload skips its owner and upload records. Keep other tools from writing at object names owned by the sample.

On SIGTERM, upload stops starting transfers and waits for in-flight requests. Give a container at least 30 seconds to stop. An interrupted pack leaves an unfinished version and the next pack allocates a fresh version. Before deleting an unfinished record, check that the writer has stopped. The suggested cleanup for an unfinished raw upload targets the whole dataset.

In JSON listings, `count`, `bytes`, and `items` cover ready records. The `unfinished` array lists unfinished records. The `ready` and `unfinished_totals` objects give separate record, object, and byte totals.

## Exit codes and output

For the core CLI and BridgeData Python commands, exit `0` means success, `1` means a failed operation or declined deletion, `2` means invalid input or configuration, and `130` means a terminal interruption. The core CLI returns `143` on SIGTERM.

Core subcommands and BridgeData training print one result to stdout, as text by default or JSON with `--json`. Progress and errors go to stderr. Fetch, prepare, and generic training report in text. The GPU wrapper returns nonzero for failed checks and `2` for an invalid mode or root.

## Generic training example

Train a small classifier on packed `text` and `label` fields. The root comes from `B2_SAMPLE_ROOT` and the version defaults to the newest ready version. [Text training script](../examples/generic/train.py)

Usage `python examples/generic/train.py DATASET [VERSION] [options]`

- `-h, --help` (off) shows help.

```bash
python examples/generic/train.py support-pairs
```

Writes nothing to B2.

## BridgeData-only commands

### Fetch shards

Download or verify pinned shards in the local cache. [`main`](../examples/bridgedata/fetch.py#L109)

Usage `python -m examples.bridgedata.fetch [options]` or `bash examples/bridgedata/fetch.sh [options]`

- `-h, --help` (off) shows help.
- `--shards N` (default `3`) selects the first N catalog shards.
- `--cache-dir DIR` (default `.work/bridgedata/shards` in the clone) sets the shard directory.

```bash
python -m examples.bridgedata.fetch
```

Writes nothing to B2.

### Prepare step folders

Decode cached shards into local step folders. Use the shard count and cache directory from fetch. [`prepare_shards`](../examples/bridgedata/prepare.py#L33)

Usage `python -m examples.bridgedata.prepare --output-dir DIR [options]`

- `-h, --help` (off) shows help.
- `--output-dir DIR` (required) sets a new or empty destination for the step folders.
- `--shards N` (default `3`) selects the first N catalog shards.
- `--cache-dir DIR` (default `.work/bridgedata/shards` in the clone) sets the shard directory.

```bash
python -m examples.bridgedata.prepare --output-dir .work/bridgedata/steps
```

Writes nothing to B2.

### Train on BridgeData

Train on packed BridgeData items and safely reload the stored checkpoint. The version defaults to the newest ready version. [`main`](../examples/bridgedata/train.py#L173)

Usage `python -m examples.bridgedata.train DATASET [VERSION] [options]`

- `-h, --help` (off) shows help.
- `--prefix PREFIX` (default `B2_SAMPLE_ROOT`) sets the B2 root.
- `--report-dir DIR` (default `reports`) sets the local report and checkpoint directory.
- `--batch-size N` (default `64`) sets the batch size.
- `--seed N` (default `0`) sets the random seed.
- `--device DEVICE` (automatic) accepts `cpu`, `mps`, `cuda`, or `cuda:N`. Automatic selection checks CUDA, MPS, then CPU.
- `--json` (off) prints the result as JSON.
- `--epochs N` (default `4`) caps the number of fit epochs.
- `--max-steps N` (unset) optionally caps the total optimizer steps across epochs.

```bash
python -m examples.bridgedata.train bridge --epochs 1
```

Writes `owner.json`, the selected `checkpoint.pt`, and the completed `run.json` to B2.

### Probe preparation

Measure fetch, prepare, upload, and pack. The probe writes its JSON to the requested report file. [`run_probe`](../examples/bridgedata/bridge_probe.py#L57)

Usage `python -m examples.bridgedata.bridge_probe --report FILE [options]`

- `-h, --help` (off) shows help.
- `--report FILE` (required) sets the local JSON output path.
- `--tier N` (unset) selects a GPU workload of `25000`, `50000`, `100000`, or `200000` steps. A tier requires the scoped GPU root and an expanded pinned catalog. Without a tier, the probe uses one fresh shard.
- `--prefix PREFIX` (default `B2_SAMPLE_ROOT` from the environment) sets the B2 root.

```bash
python -m examples.bridgedata.bridge_probe --report .work/bridge-probe.json
```

Writes the raw upload and packed version with their owner and completion records to B2.

### GPU host setup and verification

Set up the locked environment and check CUDA, or verify preparation, benchmarking, and training for a qualifying tier. Use the scoped GPU root described in the [GPU host guide](../infra/gpu-vm/README.md). [GPU wrapper](../infra/gpu-vm/setup.sh)

Usage `bash infra/gpu-vm/setup.sh [setup|verify]`

- `setup` (default) prepares the host and checks CUDA.
- `verify` runs the workload on the prepared host.

```bash
bash infra/gpu-vm/setup.sh setup
bash infra/gpu-vm/setup.sh verify
```

Writes probe data and the qualifying workload's raw and packed data, benchmark receipt, and training checkpoint and receipt to B2 during verification. Setup writes nothing to B2.
