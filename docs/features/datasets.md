# Feature: Datasets

Import the default BridgeData V2 cloth-folding subset and pack its original
camera JPEGs into versioned LitData chunks on Backblaze B2.

## BridgeData V2 import

On `/datasets`, choose **New dataset**, enter a name, and select **Create and
pack**. The same import is available from the CLI.

```bash
cd services/api
.venv/bin/python scripts/litpack.py import-bridge --dataset bridge-fold-cloth
```

The default selection is `datacol2_robot_desk/fold_cloth/25..30`. The importer
orders each episode by numeric frame step and records the full episode ID,
task, archive path, raw B2 key, byte count and SHA-256. An opt-in preparation
probe accepts a frame budget, keeps complete episodes and measures download,
upload and packing separately. It requires the configured sample root and
allowed key prefix to be equal and slash-terminated.

## API and storage

`POST /datasets` accepts a name, optional description, the explicit
source `"bridgedata"`, chunk size (4, 16 or 64 MB) and packing workers (1, 2 or 4).
The API returns 202 and queues the import.

- `raw/bridgedata/<id>/` holds the original JPEGs.
- `optimized/<id>/raw-manifest.jsonl` records each frame's provenance and digest.
- `optimized/<id>/v<n>/` holds chunks, an index and version metadata. A version
  becomes ready after the chunk objects and index are present.
- A new version stages the JPEGs from B2, verifies them against the manifest,
  and packs the next version in the same order.

The API returns 422 for unsupported sources and fields. Old dataset records
remain visible for deletion. Deleting a dataset removes its own raw objects,
packed versions and reports. Raw objects previously adopted from a shared
prefix remain available in the Files browser.

B2 access failures return the refused key prefix and selected frame count.
Check the [B2 setup guide](../setup-b2.md) for key permissions.

## RLDS shard preparation

The BridgeData V2 RLDS 1.0.0 source reads whole train shards. The
[shard catalog](../../examples/bridgedata-v2-shards.tsv) lists the original
shard names, pinned sizes and SHA-256 digests, and verified episode and step
counts in train order. The first three rows define the default selection.

In the API, `load_shard_catalog()` reads the pins and `download_shard()`
returns a verified local path in the ignored `examples/bridgedata-v2/` cache.
Use `allow_download=False` to require a valid cached copy. `iter_shard()`
verifies the TFRecord checksums and validates each episode against the release
schema. `summarize_shard()` returns the episode and step counts for a local
shard. The reader preserves all four JPEG slots and treats the camera flags
as provenance.

## Verification

The deterministic JPEG fixture covers import, byte identity, failure status,
repack, and old creation-mode rejection. The opt-in live test checks the
official source and B2 objects. See [verification](../verification.md#non-live-verification).
