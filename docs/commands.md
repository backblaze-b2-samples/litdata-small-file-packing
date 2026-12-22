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

Set the B2 variables in the [setup guide](setup-b2.md). Pass `--prefix` and `--json` after the subcommand. The prefix overrides `B2_SAMPLE_ROOT`. A dataset name is one key segment. With an omitted version, inspect and benchmark choose the newest ready version and report the one they read.

| Command | Purpose and inputs | Writes to B2 | Main options | Source |
| --- | --- | --- | --- | --- |
| `b2-dataset-chunks --help` or `b2-dataset-chunks --version` | Find commands or print the installed version. | None. | No B2 settings needed. Each subcommand also supports `-h` and `--help`. | [`build_parser`](../src/b2_dataset_chunks/cli.py#L271) |
| `b2-dataset-chunks upload DATASET FOLDER` | Copy original bytes and relative paths from a local folder to use as a raw input or comparison baseline. A retry resumes an incomplete upload only if the inventory matches. | Raw objects, an owner marker, and a completed `upload.json`. | `--include-sensitive-files` allows files the default filter refuses. Use it only for reviewed inputs. | [`upload`](../src/b2_dataset_chunks/cli.py#L91) |
| `b2-dataset-chunks pack DATASET` | Pack the completed raw upload, or select a source. | A new version with chunks, a manifest, an owner and version record, and the final index. | `--folder DIR` or `--from-prefix PREFIX`. Choose `--group-by file\|stem\|folder` (default `file`). Set a trusted `--item-fn FILE:FUNCTION`, `--workers N` (default 4), or `--chunk-size SIZE` (default `16MB`, LitData size syntax). `--include-sensitive-files` applies to local folders. | [`pack_dataset`](../src/b2_dataset_chunks/packing.py#L216) |
| `b2-dataset-chunks inspect DATASET [VERSION]` | Read one item and show field names, types, sizes, and scalar previews. | None. | `--index N` starts at zero and defaults to zero. `--export-dir DIR` writes the original file at its relative path or custom byte fields by field name. | [`inspect_item`](../src/b2_dataset_chunks/inspection.py#L32) |
| `b2-dataset-chunks benchmark DATASET [VERSION]` | Compare full cold packed and per-object reads for a version with a B2 raw source. | Benchmark Markdown and a completed run receipt. | `--workers N` defaults to 2 packed reader workers. `--report-dir DIR` defaults to `reports/` for local Markdown and JSON. | [`benchmark`](../src/b2_dataset_chunks/benchmark.py#L185) |
| `b2-dataset-chunks list [DATASET]` | Show completed raw uploads, ready versions, and completed runs in the root or one dataset. | None. | The dataset argument limits the listing. | [`list_command`](../src/b2_dataset_chunks/cli.py#L213) |
| `b2-dataset-chunks delete DATASET` | Preview and permanently remove owned object versions and delete markers. | Deletes selected objects. | `--version VERSION` or `--run RUN` limits the target. `--yes` accepts the preview without an interactive prompt. | [`delete`](../src/b2_dataset_chunks/cli.py#L228) |

## Example commands

Run these from the clone after `make setup`. Local report destinations are printed by the commands that generate them.

| Command | Purpose and inputs | Writes to B2 | Main options | Source |
| --- | --- | --- | --- | --- |
| `bash examples/fetch.sh` or `.venv/bin/python -m examples.bridgedata.fetch` | Download or verify the pinned BridgeData shards in a local cache. The shell script calls the same Python command. | None. | `--shards N` takes the first N catalog entries, default 3. `--cache-dir DIR` defaults to `.work/bridgedata/shards/`. | [`main`](../examples/bridgedata/fetch.py#L109) |
| `.venv/bin/python -m examples.bridgedata.prepare` | Decode cached shards into local step folders. | None. | `--output-dir DIR` is required and must be new or empty. Use the same `--shards N` and `--cache-dir DIR` as for fetch. | [`prepare_shards`](../examples/bridgedata/prepare.py#L33) |
| `.venv/bin/python -m examples.bridgedata.train DATASET [VERSION]` | Train the robot action model from packed BridgeData items, then verify the stored checkpoint. | The checkpoint and run receipt. | `--prefix PREFIX`, `--report-dir DIR`, `--batch-size N` (default 64), `--seed N` (default 0), `--device cpu\|mps\|cuda\|cuda:N`, and either `--max-steps N` (default 200) or `--full-epoch`. `--json` returns the receipt and local report path. | [`main`](../examples/bridgedata/train.py#L99) |
| `.venv/bin/python examples/generic/train.py DATASET [VERSION]` | Train a small text classifier on packed `text` and `label` fields. The B2 root comes from `B2_SAMPLE_ROOT`. | None. | Omit the version to load the newest ready one. | [Text training script](../examples/generic/train.py) |
| `.venv/bin/python -m examples.bridgedata.bridge_probe` | Measure fetch, prepare, upload, and pack separately and save a local JSON report. | Raw objects and a packed version for the probe dataset. | `--report FILE` is required. `--prefix PREFIX` defaults to `B2_SAMPLE_ROOT`. `--tier N` requires the GPU root and enough pinned shards. | [`run_probe`](../examples/bridgedata/bridge_probe.py#L57) |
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

For the core subcommands and BridgeData training, `--json` writes one successful result object to stdout. Progress and errors go to stderr. With text output, the successful result is a human-readable summary. Fetch and prepare report in text. The preparation probe writes its JSON to the requested report file.

The generic training example uses positional arguments and text output. The GPU wrapper returns a nonzero status for failed checks and uses exit `2` for an invalid mode or root.
