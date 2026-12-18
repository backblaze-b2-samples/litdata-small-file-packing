# Interpret the sample outputs

## Frame integrity

The [item inspector](features/item-inspector.md) computes SHA-256 from the
packed JPEG bytes and compares it with the raw manifest entry. The opt-in
live import test compares upstream JPEGs and the corresponding raw objects
in B2 with the committed [default subset manifest](../examples/bridgedata-v2.sha256).
The offline tests use deterministic JPEG episodes to check ordering, episode
holdout, frame integrity, loss, and weights-only checkpoint loading. See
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
