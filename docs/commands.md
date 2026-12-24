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

Find commands or show the installed version. [`build_parser`](../src/b2_dataset_chunks/cli.py#L348)

Usage `b2-dataset-chunks --help` or `b2-dataset-chunks --version`

- `-h, --help` (off) shows help.
- `--version` (off) shows the installed version.

```bash
b2-dataset-chunks --help
```

Writes nothing to B2.

### Upload

Copy original files and relative paths to B2. The command retries transient failures for each file. To resume, repeat the command with the same folder. It reports the remaining files and bytes, checks the stored files, and continues upload progress from the verified counts. See [Reliability](RELIABILITY.md) and [`upload`](../src/b2_dataset_chunks/cli.py#L107).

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

Pack verified inputs into LitData chunks. Without a source option, pack uses the dataset's completed raw upload. [`pack_dataset`](../src/b2_dataset_chunks/packing.py#L246)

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

Writes a new version to B2 with `owner.json`, chunks, `manifest.json`, `version.json`, and the final `index.json`. Source downloads and chunk uploads retry transient failures for each file.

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

Measure how long verified cold packed and per-object reads take. Use a version made from a raw upload or `--from-prefix`. The version defaults to the newest ready version. [`benchmark`](../src/b2_dataset_chunks/benchmark.py#L132)

Usage `b2-dataset-chunks benchmark DATASET [VERSION] [options]`

- `-h, --help` (off) shows help.
- `--prefix PREFIX` (default `B2_SAMPLE_ROOT`) sets the B2 root.
- `--json` (off) prints the result as JSON.
- `--packed-workers N` (default `8`, range 0 to 256) sets packed loader processes.
- `--raw-workers N` (default `12`, range 0 to 256) sets raw loader processes.
- `--raw-threads N` (default `32`, range 1 to 256) sets concurrent file downloads per raw reader.
- `--repeats N` (default `3`, range 1 to 100) sets reads per side. The order alternates.
- `--cooldown SECONDS` (default `65`) sets the wait before the first read and after raw reads. Use a number from 0 to 3600. Zero disables the wait.
- `--cache-limit SIZE` (default `512MB` or the minimum, whichever is larger) caps the packed cache. Use bytes or a size such as `512MB`. The minimum is three times the largest chunk per packed worker, counting the main process if there are no workers.
- `--report-dir DIR` (default `reports`) sets the local destination for `benchmark.md` and `run.json`. The command checks it before reading from B2.

Worker counts are capped by item count. Set either worker count to zero to run that reader in the main process. Each read starts cold. The report includes per-run measurements, medians, ranges, request counts, and peak packed cache use.

```bash
b2-dataset-chunks benchmark my-data
```

Writes `owner.json`, `benchmark.md`, and the completed `run.json` to B2.

### List

Show ready and unfinished uploads, versions, and runs. Entries with invalid completion JSON appear as damaged. The cleanup command for a damaged raw upload also removes the dataset's packed versions. Omit the dataset to list the configured root. [`list_command`](../src/b2_dataset_chunks/cli.py#L281)

Usage `b2-dataset-chunks list [DATASET] [options]`

- `-h, --help` (off) shows help.
- `--prefix PREFIX` (default `B2_SAMPLE_ROOT`) sets the B2 root.
- `--json` (off) prints the result as JSON.

```bash
b2-dataset-chunks list my-data
```

Writes nothing to B2.

### Delete

Preview permanent removal of owned object versions and delete markers. Review the preview before confirming. If missing or invalid completion records hide the raw source of a packed version outside the deletion plan, deletion stops and identifies the version to repair or remove separately. [`delete`](../src/b2_dataset_chunks/cli.py#L304)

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

Deletes the selected owned object versions and delete markers from B2.

### Input rules

- Start dataset names with an ASCII letter or digit. Use up to 128 letters, digits, underscores, or hyphens.
- Use a nonempty folder of regular files. The CLI rejects symlinks and names that collide after Unicode normalization. Upload reserves top-level `owner.json` and `upload.json` and rejects B2 keys with control characters or more than 1,024 UTF-8 bytes, including the prefix.
- Groups with several files require `--item-fn`. Use filename-safe names for custom byte fields you plan to export.
- A `--from-prefix` source must be outside the target dataset. For its own raw upload, run `pack DATASET`. Packing another sample raw upload skips its owner and upload records. Keep other tools from writing at object names owned by the sample.
- Enter B2 prefixes without leading or trailing spaces.
- When selecting the newest ready version, a storage error stops the lookup. A malformed completion record can be skipped.

On SIGTERM, upload stops starting transfers and waits for in-flight requests. Give a container at least 30 seconds to stop. A pack that stops before writing the final index leaves any published objects unfinished. If the final index write is interrupted or its outcome cannot be confirmed, use `list` to check whether the version is ready. The next pack allocates a fresh version while objects from the previous attempt remain. Before deleting an unfinished record, check that the writer has stopped. The suggested cleanup for an unfinished raw upload targets the whole dataset.

In JSON listings, `count`, `bytes`, and `items` cover ready records. The `unfinished` array includes entries with status `unfinished` or `damaged`. The `ready` and `unfinished_totals` objects give separate record, object, and byte totals.

## Exit codes and output

For the core CLI and BridgeData Python commands, exit `0` means success, `1` means a failed operation or declined deletion, `2` means invalid input or configuration, and `130` means a terminal interruption. The core CLI returns `143` on SIGTERM and `129` on SIGHUP. Both signals stop packing and clean up its local staging directory. An inherited SIGHUP ignore, as set by `nohup`, is preserved.

Core subcommands and the BridgeData comparison and training commands print one result to stdout, as text by default or JSON with `--json`. Progress and errors go to stderr. Fetch, prepare, and generic training report in text. The GPU wrapper returns nonzero for failed checks and `2` for invalid arguments.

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
- `--shards N` (default `12`) selects the first N catalog shards.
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
- `--shards N` (default `12`) selects the first N catalog shards.
- `--cache-dir DIR` (default `.work/bridgedata/shards` in the clone) sets the shard directory.

```bash
python -m examples.bridgedata.prepare --output-dir .work/bridgedata/steps
```

Writes nothing to B2.

### Compare a BridgeData training epoch

Train one epoch per read on packed and raw BridgeData. The version defaults to the newest ready version. A verified packed pass prepares the normalization and instruction vocabulary before the timed runs. [Comparison command](../examples/bridgedata/compare.py)

Usage `python -m examples.bridgedata.compare DATASET [VERSION] [options]`

- `-h, --help` (off) shows help.
- `--prefix PREFIX` (default `B2_SAMPLE_ROOT`) sets the B2 root.
- `--json` (off) prints the result as JSON.
- `--packed-workers N` (default `8`, range 0 to 256) sets packed loader processes.
- `--raw-workers N` (default `12`, range 0 to 256) sets raw loader processes.
- `--raw-threads N` (default `32`, range 1 to 256) sets concurrent file downloads per raw reader.
- `--repeats N` (default `3`, range 1 to 100) sets epochs per side. The order alternates.
- `--cooldown SECONDS` (default `65`) sets the wait before the first read and after raw reads. Use a number from 0 to 3600. Zero disables the wait.
- `--cache-limit SIZE` (default `512MB` or the minimum, whichever is larger) caps the packed cache. Use bytes or a size such as `512MB`. The minimum is three times the largest chunk per packed worker, counting the main process if there are no workers.
- `--batch-size N` (default `64`, range 1 to 65,536) sets the training batch size on both sides.
- `--seed N` (default `42`) sets the random seed.
- `--device DEVICE` (automatic) accepts `cpu`, `mps`, `cuda`, or `cuda:N`. Automatic selection checks CUDA, MPS, then CPU.
- `--report-dir DIR` (default `reports`) sets the local destination for `comparison.md` and `comparison.json`. The command checks it before opening the dataset.

Worker counts are capped by item count. Set either worker count to zero to run that reader in the main process. Both sides start cold, using the same model and training settings. The reports include epoch times, time waiting for data, time training, request counts, packed cache use, and machine details.

```bash
python -m examples.bridgedata.compare bridge
```

Writes `owner.json`, `comparison.md`, `comparison.json`, and the completed `run.json` to B2.

### Train on BridgeData

Train ResNet-18 on packed BridgeData items with a 4 GB chunk cache, then verify the stored checkpoint. Train again to publish a new checkpoint in a separate run. The version defaults to the newest ready version. [`main`](../examples/bridgedata/train.py#L245)

Usage `python -m examples.bridgedata.train DATASET [VERSION] [options]`

- `-h, --help` (off) shows help.
- `--prefix PREFIX` (default `B2_SAMPLE_ROOT`) sets the B2 root.
- `--report-dir DIR` (default `reports`) sets the local report and checkpoint directory.
- `--batch-size N` (default `64`) sets the batch size.
- `--workers N` (default `8`) sets packed loader processes, capped at half the item count. Zero loads items in the main process.
- `--seed N` (default `0`) sets the random seed.
- `--device DEVICE` (automatic) accepts `cpu`, `mps`, `cuda`, or `cuda:N`. Automatic selection checks CUDA, MPS, then CPU.
- `--json` (off) prints the result as JSON.
- `--epochs N` (default `4`) caps the number of fit epochs.
- `--max-steps N` (unset) optionally caps the total optimizer steps across epochs.

```bash
python -m examples.bridgedata.train bridge --epochs 1
```

Writes `owner.json`, the selected `checkpoint.pt`, and the completed `run.json` to B2.

### GPU host setup

Prepare the locked environment on a Linux host and check that PyTorch can use CUDA. [GPU wrapper](../infra/gpu-vm/setup.sh), [GPU host guide](../infra/gpu-vm/README.md)

Usage `bash infra/gpu-vm/setup.sh [setup]`

```bash
bash infra/gpu-vm/setup.sh
```

Writes nothing to B2.
