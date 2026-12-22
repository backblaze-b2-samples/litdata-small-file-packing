# Commands

## Install

Install the global command as in the [quick start](../README.md#quick-start). Use Python 3.12. Try the command without a persistent installation by asking for help through uvx.

```bash
uvx --python 3.12 --from git+https://github.com/backblaze-b2-samples/litdata-small-file-packing b2-dataset-chunks --help
```

From a clone, `make install` installs an editable global command from the checkout. Use `make setup` for the locked local environment, then run commands through `uv run` or call the executable under `.venv/bin/`.

```bash
make setup
uv run --locked --no-sync b2-dataset-chunks --help
```

## Core CLI

Set the B2 variables in the [setup guide](setup-b2.md). Pass `--prefix` and `--json` after the subcommand. The prefix overrides `B2_SAMPLE_ROOT`. If you omit the version, inspect and benchmark report the newest ready version they read.

| Command | Purpose and inputs | Writes to B2 | Main options | Source |
| --- | --- | --- | --- | --- |
| `b2-dataset-chunks --help` or `b2-dataset-chunks --version` | Find commands or print the installed version. | None. | No B2 settings needed. Each subcommand also supports `-h` and `--help`. | [`build_parser`](../src/b2_dataset_chunks/cli.py#L285) |
| `b2-dataset-chunks upload DATASET FOLDER` | Copy original bytes and relative paths from a local folder to use as a raw input or comparison baseline. A retry resumes an incomplete upload only if the inventory matches. | Raw objects, an owner marker, and a completed `upload.json`. | `--include-sensitive-files` allows files the default filter refuses. Use it only for reviewed inputs. | [`upload`](../src/b2_dataset_chunks/cli.py#L93) |
| `b2-dataset-chunks pack DATASET` | Pack the completed raw upload, or select a source. | A new version with chunks, a manifest, an owner and version record, and the final index. | `--folder DIR` or `--from-prefix PREFIX`. Choose `--group-by file\|stem\|folder` (default `file`). Set a trusted `--item-fn FILE:FUNCTION`, `--workers N` (default 4), or `--chunk-size SIZE` (default `16MB`, LitData size syntax). `--include-sensitive-files` applies to local folders. | [`pack_dataset`](../src/b2_dataset_chunks/packing.py#L233) |
| `b2-dataset-chunks inspect DATASET [VERSION]` | Read one item and show field names, types, sizes, and scalar previews. | None. | `--index N` starts at zero and defaults to zero. `--export-dir DIR` writes the original file at its relative path or custom byte fields by field name. | [`inspect_item`](../src/b2_dataset_chunks/inspection.py#L20) |
| `b2-dataset-chunks benchmark DATASET [VERSION]` | Compare full cold packed and per-object reads for a version with a B2 raw source. | Owner marker, benchmark Markdown, and completed run receipt. | `--workers N` defaults to 2 and is capped by item count. `--workers 1` reads in-process. `--report-dir DIR` defaults to `reports/` for local Markdown and JSON. | [`benchmark`](../src/b2_dataset_chunks/benchmark.py#L199) |
| `b2-dataset-chunks list [DATASET]` | Show ready raw uploads, packed versions and runs, along with unfinished ones. | None. | The dataset argument limits the listing. | [`list_command`](../src/b2_dataset_chunks/cli.py#L221) |
| `b2-dataset-chunks delete DATASET` | Preview and permanently remove owned object versions and delete markers. | Deletes selected objects. | Use `--version VERSION` or `--run RUN` to limit the target. A nonempty delete needs terminal confirmation or `--yes`. | [`delete`](../src/b2_dataset_chunks/cli.py#L241) |

### Input rules

- Start dataset names with an ASCII letter or digit. Use up to 128 letters, digits, underscores, or hyphens.
- Use a nonempty folder of regular files. Symlinks and names that collide after Unicode normalization are refused. Upload reserves top-level `owner.json` and `upload.json` and refuses B2 keys with control characters or more than 1,024 UTF-8 bytes, including the prefix.
- Groups containing multiple files require `--item-fn`. Inspect exports custom byte fields with filename-safe field names. Scalar-only custom items produce no export files.
- `--from-prefix` refuses sources inside the target dataset. For its own raw upload, use `pack DATASET`. When the source is another sample raw upload, packing omits its owner and upload records. Every version at a declared object name belongs to the sample. Keep other tools from writing under the sample root.

Chunk count depends on `--chunk-size` and `--workers`. Each active worker writes its own chunks, so a small input that fits within the size target can produce one chunk per active worker.

During an upload, SIGTERM stops new transfers and waits for requests already in flight. Give a container at least 30 seconds to stop.

An interrupted or failed publish leaves an unfinished version that readers cannot open. The next pack allocates a fresh version. A command that is still writing also appears as unfinished in `list`, so check that it has stopped before you delete. Use `list` to see the dataset, version, run, or raw scope, status, current owned objects and bytes, and the delete command. An unfinished raw upload can resume with identical local files. Its delete command targets the whole dataset, so review the preview before confirming.

The totals for ready and unfinished records are separate. In JSON, `count`, `bytes`, and `items` describe ready records as before. The added `unfinished` array contains unfinished records. `ready` and `unfinished_totals` each give record, object, and byte totals.

## Example commands

Run these from the clone after `make setup`. Local report destinations are printed by the commands that generate them.

| Command | Purpose and inputs | Writes to B2 | Main options | Source |
| --- | --- | --- | --- | --- |
| `bash examples/bridgedata/fetch.sh` or `.venv/bin/python -m examples.bridgedata.fetch` | Download or verify the pinned BridgeData shards in a local cache. The shell script calls the same Python command. | None. | `--shards N` takes the first N catalog entries, default 3. `--cache-dir DIR` defaults to `.work/bridgedata/shards/`. | [`main`](../examples/bridgedata/fetch.py#L109) |
| `.venv/bin/python -m examples.bridgedata.prepare` | Decode cached shards into local step folders. | None. | `--output-dir DIR` is required and must be new or empty. Use the same `--shards N` and `--cache-dir DIR` as for fetch. | [`prepare_shards`](../examples/bridgedata/prepare.py#L33) |
| `.venv/bin/python -m examples.bridgedata.train DATASET [VERSION]` | Train the robot action model from packed BridgeData items and safely reload the stored checkpoint. | Owner marker, checkpoint, and completed run receipt. | `--report-dir DIR` defaults to `reports/` for local reports and the checkpoint. Use `--batch-size N` (64), `--seed N` (0), `--device cpu\|mps\|cuda\|cuda:N`, and either `--max-steps N` (200) or `--full-epoch`. `--prefix` and `--json` work as in the core CLI. | [`main`](../examples/bridgedata/train.py#L172) |
| `.venv/bin/python examples/generic/train.py DATASET [VERSION]` | Train a small text classifier on packed `text` and `label` fields. The B2 root comes from `B2_SAMPLE_ROOT`. | None. | Omit the version to load the newest ready one. | [Text training script](../examples/generic/train.py) |
| `.venv/bin/python -m examples.bridgedata.bridge_probe` | Measure fetch, prepare, upload, and pack for one freshly fetched shard by default. | Raw upload and packed version with their owner records. | `--report FILE` is required. `--prefix PREFIX` defaults to `B2_SAMPLE_ROOT`. `--tier N` requires the GPU root and more pinned shards than the included catalog contains. | [`run_probe`](../examples/bridgedata/bridge_probe.py#L57) |
| `bash infra/gpu-vm/setup.sh setup` | Prepare the locked Python environment and check CUDA on the host. | None. | Requires the exact GPU root shape. | [GPU setup script](../infra/gpu-vm/setup.sh) |
| `bash infra/gpu-vm/setup.sh verify` | Probe preparation and, if a tier qualifies, benchmark and train on it. | Probe data and the selected workload's raw data, packed version, benchmark, and checkpoint. | Requires the exact GPU root shape. | [GPU verification](../infra/gpu-vm/verify.py) |

See the [GPU host guide](../infra/gpu-vm/README.md) for prerequisites, report locations, and cleanup.

## Exit codes and JSON

| Exit | Core CLI and BridgeData Python commands |
| --- | --- |
| `0` | Success, including help and the core version display. |
| `1` | An operation failed, such as a storage error, or the deletion prompt was declined. |
| `2` | Invalid arguments or configuration. |
| `130` | Interrupted from the terminal. |
| `143` | The core CLI stopped on `SIGTERM`. |

For the core subcommands and BridgeData training, `--json` writes one successful result object to stdout. Progress and errors go to stderr. With text output, the successful result is a human-readable summary. Fetch and prepare report in text. The preparation probe writes its JSON to the requested report file.

The generic training example uses positional arguments and text output. The GPU wrapper returns a nonzero status for failed checks and uses exit `2` for an invalid mode or root.
