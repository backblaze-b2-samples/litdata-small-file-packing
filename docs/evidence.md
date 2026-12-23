# BridgeData V2 storage evidence

## Reference run on a GPU VM

This run used the [walkthrough](walkthrough.md) commands with their defaults on December 23, 2026. One machine prepared, uploaded, and packed the data. A different machine, the GPU VM, ran the measurements.

| Setting | Value |
| --- | --- |
| Sample commit | [`0ce46b4`](https://github.com/backblaze-b2-samples/litdata-small-file-packing/commit/0ce46b4d98b73619ff0ffe9f38af9094198ae8bc) |
| GPU VM | One NVIDIA A16 with 16 GB of memory, 6 vCPUs, about 60 GB of RAM, New Jersey (US) |
| B2 region | `us-east-005` |
| Dataset | 12 shards, 23,718 steps, 68,650 raw files, 1.24 GB |
| Packed version | 80 chunks, 1.24 GB |
| Packed reader | 8 workers, 512 MB cache limit |
| Raw reader | 12 workers with 32 parallel downloads each, no data written to disk |
| Model | ResNet-18, all cameras at 128 × 128 pixels, batch size 64, bfloat16 mixed precision |
| Repetitions | 3 per source, alternating which source goes first |

Each value is the median of three runs, with the range in parentheses.

| Measurement | Raw files | Packed |
| --- | ---: | ---: |
| Load 12 shards | 126.9 s (103.2 to 135.1) | 8.1 s (6.2 to 8.7) |
| Load 3 shards | 13.7 s (12.9 to 16.9) | 4.8 s (4.2 to 5.0) |
| Train one epoch, 12 shards | 132.5 s (120.3 to 137.2) | 42.7 s (42.4 to 42.9) |
| Waiting for data in that epoch | 93.5 s (81.1 to 98.3) | 4.1 s (3.8 to 4.2) |
| Training in that epoch | 37.8 s (37.8 to 38.1) | 37.6 s (37.6 to 37.7) |
| HTTP data-read requests in that epoch | 80,466 | 238 |
| Peak disk used by the packed cache in that epoch | n/a | 486 MB |

The epoch time also includes work between batches, so waiting and training do not add up to the exact total.

- **Loading** reads every item and verifies its checksum. It does not decode images. [`benchmark`](../src/b2_dataset_chunks/benchmark.py)
- **Training one epoch** decodes the images and trains the same model from each source, starting with an empty cache. [`compare`](../examples/bridgedata/compare.py)
- **Three shards** hold 6,039 steps in 17,224 raw files. No request was retried at this size, so this row compares loading without the request limit affecting it. The 304 MB packed version fits under the cache limit, so that row does not show chunks being deleted.

### Retried requests

B2 limits request rates per account. With 12 shards, some raw requests got `503 SlowDown` and the client retried them. The raw epochs made 6,097 to 12,841 extra attempts. In one more raw read that recorded response codes, all 9,407 extra attempts followed a `503 SlowDown`. Its times are not in the table. With 3 shards there were no extra attempts, and the packed reads had none at either size. Results vary with the account's limit. [Current limits and how to request an increase](https://www.backblaze.com/docs/en/cloud-storage-rate-limits)

The raw settings were the fastest of those tested for this dataset and machine. Another machine, dataset, or account can favor different settings.

## Request counts

The first three catalog shards contain 6,039 steps. Preparation produced 17,224 files totaling 303,882,591 bytes. Packing the step folders with the BridgeData item function produced 21 chunks.

| Cold read path | Data objects | Measured HTTP data-read requests |
| --- | ---: | ---: |
| Packed | 21 chunks, plus the index | 62 |
| Raw | 17,224 raw objects | 17,224 |

Both reads ran on a laptop over the internet. The packed side used two LitData loader workers and a fresh cache. The counts cover the index and chunks on the packed side and the original objects on the raw side. Listing, manifest, and report requests are excluded. A client hook recorded each send, including retries, a HEAD per chunk, and two range reads per chunk larger than 8 MiB in this run. [Request recording](../src/b2_dataset_chunks/request_log.py), [read comparison](../src/b2_dataset_chunks/benchmark.py)

The current walkthrough uses 12 shards. For the same inputs as this table, pass `--shards 3` to fetch and prepare. Check the request labels in `benchmark.md` because retries can change the counts. The report labels a count estimated when the recorded requests do not cover all expected reads. [Compare loading](walkthrough.md#6-compare-loading)

BridgeData transforms step metadata into packed fields, so the benchmark verifies both sides independently against the manifest. The parity test rebuilds the original step JSON and checks the JPEG bytes directly. [Full parity test](../tests/live/test_bridgedata_b2.py)
