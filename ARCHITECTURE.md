# Architecture

## Data flow

A local folder can go straight to pack, or through upload to keep raw objects in B2. Pack can also read a named source prefix in the same bucket. It stages source bytes locally, groups files in order, runs LitData's public `optimize()`, and verifies the output before publishing. `open_dataset` checks a version's index and returns a LitData `StreamingDataset` for direct reads or a `StreamingDataLoader`. BridgeData's fetch, decoding, and training live in the example. [Pack and publish](src/b2_dataset_chunks/packing.py), [public Python interface](src/b2_dataset_chunks/__init__.py)

## Local and B2 layout

| Location | Contents |
| --- | --- |
| Temporary packing workspace | Staged raw bytes, item inventories, private optimizer caches, and local chunks. |
| Private streaming cache | The verified index snapshot and LitData's cached chunks. |
| Local report directory | Benchmark Markdown and JSON, and BridgeData training reports and checkpoint. |
| `ROOT/DATASET/raw/` | Original files by relative path, `owner.json`, and `upload.json`. |
| `ROOT/DATASET/vN/` | `owner.json`, LitData chunks, `manifest.json`, `version.json`, and `index.json`. |
| `ROOT/DATASET/runs/KIND-TIMESTAMP/` | `owner.json`, declared run files, and `run.json`. |

`ROOT` is the configured B2 root. Ownership records declare the object names the sample manages. Raw uploads and runs write their receipts after the corresponding files, with readback verification for run files. Each pack allocates a new version, writes the owner record, uploads verified chunks and metadata, and publishes `index.json` last. Incomplete versions stay hidden from ready listings.

## Integrity

The manifest binds item order to raw names, sizes, and SHA-256 hashes. Each packed item carries a raw group checksum. Custom items also carry a checksum over their stored field names, types, and values. Pack, inspect, benchmark, and the public `check_item` verify payloads against the manifest. The benchmark compares full raw digests when packed items retain the original bytes. It verifies each side independently when items change or omit source bytes. [Integrity checks](src/b2_dataset_chunks/integrity.py)

## LitData storage boundary

The reader checks the index against the version receipt and validates the flat field layout, supported serializers, and chunk names before constructing LitData's reader. Workers use a private verified copy of that index. Packed field serializers are restricted to file bytes, text, integers, and floats. The transport uses boto3 with the B2 endpoint and the sample's user agent. LitData's obstore transport stays off because it drops that user agent. The pinned downloader integration also lets the benchmark count actual sends from worker clients. [Reader and transport](src/b2_dataset_chunks/litdata_io.py)

Packing runs in a supervised child process so LitData can spawn ordered workers with private caches and the CLI can stop the whole child process group on interruption. Verification and publishing happen after the child finishes and the index has been read successfully. [Optimizer supervisor](src/b2_dataset_chunks/optimizer.py)
