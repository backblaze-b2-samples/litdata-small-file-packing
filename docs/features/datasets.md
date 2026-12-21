# Feature: Datasets

Import the first three BridgeData V2 RLDS 1.0.0 train shards and pack one item
per robot step into versioned LitData chunks on Backblaze B2.

## Create a dataset

On `/datasets`, choose **New dataset**, enter a name, and select **Create and
pack**. The CLI uses the same queued import.

```bash
cd services/api
.venv/bin/python scripts/litpack.py import-bridge --dataset bridge-rlds
```

The [shard catalog](../../examples/bridgedata-v2-shards.tsv) pins size, SHA-256,
episode count and step count in train order. Use `--shard-count 1` to import
just the first shard, or `--shard-count 2` for a multi-shard subset. The
[local example](../walkthrough.md#1-fetch-and-inspect-a-shard) uses the same
verified cache. `POST /datasets` also accepts an integer `shard_count`
between 1 and the catalog length, in addition to the explicit source
`"bridgedata"`, optional description, chunk size and packing workers.

## What the importer stores

1. Verify the selected shard bytes against the catalog and cache them locally.
   The reader checks both TFRecord CRCs on each record and validates the
   release schema, episode count and step count.
2. Stage each step under `raw/bridgedata/<id>/<shard>/<record>/<step>/`.
   Each real camera view keeps its original JPEG bytes in `image_N.jpg`. The
   importer omits black placeholder views by size and pinned SHA-256. The canonical
   `step.json` stores provenance, instruction, state, action, boundary flags
   and the kept camera slots.
3. Upload the raw objects, then write `optimized/<id>/raw-manifest.jsonl`.
   Each entry records the object keys, sizes, digests and aggregate step
   checksum. The checksum hashes the UTF-8 lines `step.json:<digest>` and
   `image_N:<digest>` in camera slot order, each ending with a newline.
4. Pack one item per step using fixed byte slots and scalar metadata, upload
   the chunks and index, then mark the version ready. Empty byte slots
   represent omitted cameras. The packed scalars recreate the exact canonical
   JSON for checksum verification.

Choose **New version** to fetch each raw JPEG and JSON once, verify their
object digests and aggregate checksum, and pack another version. Deleting the
dataset removes its own raw objects, versions and reports. Legacy loose-JPEG
manifests are rejected for reading and repacking, and their owned prefixes
can still be deleted.

The Overview's status line counts the two long stages: uploaded raw objects
("N of M objects") and, once every item is packed, uploaded chunks ("uploading
chunk N of M to B2"), so a slow stage still visibly advances. Its progress bar
exposes the same fraction to assistive technology. "Train on vN" and
"Benchmark vN" pick the Run panel's tab, scroll the panel into view and focus
its "Start run" button. While sections above it finish loading, the panel is
scrolled back into view on each layout change for a few seconds, until the user
scrolls, clicks or types. "Delete dataset" keeps the confirmation open with a
"Deleting..." state until the delete finishes. While an import or new version
is queued or running the button is disabled, with a note that it becomes
available when that job finishes or fails. Jobs cannot be cancelled.

An incomplete upload leaves the version failed and skips manifest
publication. A B2 access denial reports the refused prefix and selected step
count. See the [B2 setup guide](../setup-b2.md) for key permissions.

## Probe the import

`litpack.py bridge-probe --report <path>` imports the default three shards
with a fresh verified fetch. Use `--shard-count 1` to probe one shard.
`SAMPLE_ROOT_PREFIX` and `ALLOWED_KEY_PREFIX` must match the active
configuration and end in a slash. The report records the projection before
queueing, actual import stages, raw inventory, and source-to-B2 and packed
readback for eight representative steps per shard. See
[verification](../verification.md#non-live-verification).

The [GPU host workflow](../../infra/gpu-vm/README.md) runs a separate
one-shard throughput probe. It selects a whole-shard step tier and runs the
same queued import and pack under a preparation deadline. The packed-index
step limit allows the largest whole-shard selection to pass the 200,000-step
target by up to the largest pinned shard's step count.
