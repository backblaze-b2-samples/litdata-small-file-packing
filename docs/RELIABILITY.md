# Reliability

- **Transient transfer failures.** Raw file uploads, source downloads during packing, packed chunk uploads, and record writes get up to nine attempts per file with exponential backoff and jitter, in addition to SDK retries. Ctrl-C or another worker's terminal failure wakes workers waiting to retry. Access errors, missing buckets, and detected source changes stop the operation immediately.
- **Interrupted reads.** During a benchmark, comparison, or training run, each raw file and packed chunk read is retried for up to 120 seconds, the time LitData waits for a chunk. The wait counts as time waiting for data.
- **Interrupted upload.** Repeat the same upload with the same unmodified folder. Upload hashes the folder again, reports how many files are stored and how many bytes remain, then checks the stored files before reusing them. Upload progress starts at the verified file and byte counts. If all files are already stored, only the checks and completion record are needed. A completed upload requires a new dataset or deliberate cleanup.
- **Interrupted pack.** A version becomes ready when its index is uploaded. Try the pack again after checking the error. It allocates a new version and keeps previous ready versions available. Use scoped deletion to remove incomplete objects when they are no longer needed.
- **Local space.** Packing requires room for staging and the packed output at the same time. If staging runs out of space, point `TMPDIR` at a local disk with enough room and retry.
- **Source changes.** Keep input files stable during upload and packing. Expected sizes and hashes are checked, and external B2 objects are fetched conditionally on their listed ETags.
- **Delete verification.** If B2 accepts a PUT but the response is lost, a retry can leave multiple versions of the same file. Cleanup removes all owned versions by exact ID and keeps the owner marker until the planned objects have been confirmed deleted. Unowned keys and separately named B2 source prefixes are preserved.
- **Concurrent work.** Use a single writer per dataset. To work in parallel use separate dataset names or isolated roots.

See [Architecture](../ARCHITECTURE.md) for the readiness rules and [B2 troubleshooting](setup-b2.md#if-it-does-not-work) for configuration and access errors.
