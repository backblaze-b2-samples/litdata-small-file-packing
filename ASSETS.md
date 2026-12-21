# Media assets

| path | source | license | real_person |
| --- | --- | --- | --- |
| docs/images/dashboard.png | Screenshot of this sample app | own output | no |
| docs/images/dataset-detail.png | Screenshot of this sample app | own output | no |
| docs/images/datasets.png | Screenshot of this sample app | own output | no |
| docs/images/run-benchmark.png | Screenshot of this sample app | own output | no |
| docs/images/run-train.png | Screenshot of this sample app | own output | no |
| docs/images/runs.png | Screenshot of this sample app | own output | no |

The walkthrough downloads official [BridgeData V2 RLDS 1.0.0 shards](https://rail.eecs.berkeley.edu/datasets/bridge_release/data/tfds/bridge_dataset/1.0.0/) from Homer Walke et al. under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The importer reconstructs raw logs with one JPEG per real camera view and
one JSON per step. It omits black placeholder views and preserves the
original JPEG bytes. Downloaded shards stay in the local ignored cache.
See the [third-party notices](THIRD_PARTY_NOTICES.md).
