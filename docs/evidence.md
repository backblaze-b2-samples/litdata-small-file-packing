# BridgeData V2 storage evidence

The three default shards contain 6,039 steps. Preparation produced 17,224 files totaling 303,882,591 bytes. Packing the step folders with the BridgeData item function produced 21 chunks.

| Cold read path | Data objects | Measured HTTP data-read requests |
| --- | ---: | ---: |
| Packed | 21 chunks, plus the index | 62 |
| Raw | 17,224 raw objects | 17,224 |

Both reads ran on a laptop over the internet with two LitData loader workers and a fresh packed cache. The counts cover the index and chunks on the packed side and the original objects on the raw side. Listing, manifest, and report requests are excluded. A client hook recorded each send, including retries, a HEAD per chunk, and two range reads per chunk larger than 8 MiB in this run. [Request recording](../src/b2_dataset_chunks/request_log.py), [read comparison](../src/b2_dataset_chunks/benchmark.py)

To repeat the measurement, follow the walkthrough through pack, using the default shards and chunk size. Then run the cold comparison with two loader workers. Open `benchmark.md` in the reported directory and check both measurement labels. Counts can vary with retries. The benchmark labels a request count estimated if it cannot verify the recorded coverage. [Repeat the walkthrough](walkthrough.md#6-compare-cold-reads)

BridgeData transforms step metadata into packed fields, so the benchmark verifies both sides independently against the manifest. The parity test rebuilds the original step JSON and checks the JPEG bytes directly. [Full parity test](../tests/live/test_bridgedata_b2.py)

Training metrics stay in the local training reports and are unsuitable for model benchmarking.
