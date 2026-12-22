# BridgeData V2 storage evidence

The three default shards contain 6,039 steps. Preparation produced 17,224 files totaling 303,882,591 bytes. Packing the step folders with the BridgeData item function produced 21 chunks.

| Cold read path | Data objects | Measured HTTP requests |
| --- | ---: | ---: |
| Packed | 21 chunks, plus the index | 62 |
| Raw | 17,224 raw objects | 17,224 |

Both reads ran on a laptop over the internet. The packed read used two LitData loader workers with a fresh cache. The raw read issued one logical GET per file in the same manifest. A botocore hook on each client recorded every HTTP send attempt, including retries and HEADs. The packed count includes the index GET and a HEAD per chunk. A chunk larger than 8 MiB takes two range reads in this dataset. That is why the request count exceeds the chunk count. [Request recording](../src/b2_dataset_chunks/request_log.py), [read comparison](../src/b2_dataset_chunks/benchmark.py)

To repeat the measurement, follow the walkthrough through pack, using the default shards and chunk size. Then run the cold comparison with two loader workers. Open `benchmark.md` in the reported directory and check both measurement labels. Counts can vary with retries. The benchmark labels a request count estimated if it cannot verify the recorded coverage. [Repeat the walkthrough](walkthrough.md#6-compare-cold-reads)

The packed read verifies every item once against the stored field checksums. The raw read verifies each file against the same manifest. The BridgeData-specific test also reconstructs the original step JSON from the packed fields and checks the JPEG bytes directly. [Full parity test](../tests/live/test_bridgedata_b2.py)

Training metrics stay in the local training reports and are unsuitable for model benchmarking.
