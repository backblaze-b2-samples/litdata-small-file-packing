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

The internal `queue_rlds_dataset()` path uses the same job worker and dataset
ownership rules. It stages the selected shards in catalog order and writes
each step under `raw/bridgedata/<id>/<shard>/<record>/<step>/`. The ordinals
are zero-based and padded to five, five, and four digits respectively.
`step.json` uses canonical UTF-8 JSON and contains the episode ID, shard and record provenance, instruction,
state, action, boundary flags and retained camera slots. Each real JPEG is
stored byte-for-byte as `image_N.jpg` in its original camera slot. The
importer omits placeholder payloads using their pinned size and SHA-256.
A step must retain at least one camera.

The worker verifies the staged bytes before upload. After all raw PUTs
complete, it writes a JSONL manifest with one entry per step and the key, size
and SHA-256 of each object. The supplied completion operation owns version
publication. On a partial raw upload the worker records a failed job, skips
manifest publication, and leaves any written objects under the dataset's
owned prefix for deletion. An access denial reports the refused prefix and
selected step count. The product's Create and pack flow uses the loose JPEG
import described above.

## Verification

The deterministic JPEG fixture covers import, byte identity, failure status,
repack, and old creation-mode rejection. The opt-in live test checks the
official source and B2 objects. See [verification](../verification.md#non-live-verification).
