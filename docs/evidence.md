# Interpret the sample outputs

## Read comparison

The sample's three default shards yield 6,039 steps. Packing those steps
locally with the default 16 MB chunk size produced the following storage
counts for a full read.

| Read path | GETs | Data read |
| --- | ---: | ---: |
| Raw files | 17,224 | 303.9 MB |
| Packed, cold cache | 49 estimated | 303.4 MB |
| Packed, warm cache | 0 chunk GETs with all chunks cached | 303.4 MB from local cache |

Raw counts include 11,185 camera JPEGs and 6,039 step JSON objects. The cold
packed estimate includes one index GET and 48 chunk GETs, including multipart
range GETs across 19 chunks. The report counts 19 additional HEAD requests
for the chunks. The warm figure applies to a repeat pass within the same
stream while all chunks remain cached. A new benchmark starts with an empty
cache.

The benchmark reads the same steps on both paths and checks that their
digests match. Per-file requests are counted on the boto3 client. To calculate
MB/s for either path on your host, divide the report's transferred bytes by
its elapsed seconds and by 1,000,000. See the [read comparison feature](features/read-comparison.md).

## Step integrity

The [shard catalog](../examples/bridgedata-v2-shards.tsv) pins each train shard
by size and SHA-256. The reader verifies TFRecord checksums before decoding
each episode. The [item inspector](features/item-inspector.md) reconstructs
canonical step JSON and hashes it with the retained JPEG bytes to check the
raw manifest's aggregate checksum. The opt-in live import test compares
decoded source steps with the raw objects in B2 and the packed readback.
Offline TFRecord fixtures cover placeholder omission and step integrity. See
[Verification](verification.md).

## Training from streamed steps

The model uses the camera image, robot state, and language instruction. The
training loss falls as the model trains on steps streamed from B2. The training
step serves only as a demonstration of streaming from B2.

## Storage attribution

The sample boto3 client and LitData's streaming client send the attribution
token `b2ai-litdata-small-file-packing` in their user agent. The packer writes
chunks locally before their upload. LitData uses the boto3 transport so
streaming requests carry the B2 endpoint and user agent. See the
[LitData storage boundary](../ARCHITECTURE.md#litdata-storage-boundary).
