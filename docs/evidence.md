# Interpret the sample outputs

## Step integrity

The [shard catalog](../examples/bridgedata-v2-shards.tsv) pins each train shard
by size and SHA-256. The reader verifies TFRecord checksums before decoding
each episode. The [item inspector](features/item-inspector.md) reconstructs
canonical step JSON and hashes it with the retained JPEG bytes to check the
raw manifest's aggregate checksum. The opt-in live import test compares
decoded source steps with the raw objects in B2 and the packed readback.
Offline TFRecord fixtures cover placeholder omission, episode splits, step
integrity, and evaluation from the saved checkpoint. See
[Verification](verification.md).

## Read comparison

The benchmark reads the same manifest items through a cold LitData cache
and through per-file GETs. It totals requests and transferred bytes, measures
elapsed time, and compares independent digests in manifest order. Per-file
requests are counted on the boto3 client. Packed requests are estimated from
the index and cached chunks, including HEADs and multipart range GETs.
Results describe the host, network, and workload for that run. See the
[read comparison feature](features/read-comparison.md).

## Storage attribution

The sample boto3 client and LitData's streaming client send the attribution
token `b2ai-litdata-small-file-packing` in their user agent. The packer writes
chunks locally before their upload. LitData uses the boto3 transport so
streaming requests carry the B2 endpoint and user agent. See the
[LitData storage boundary](../ARCHITECTURE.md#litdata-storage-boundary).
