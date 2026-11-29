<!-- last_verified: 2026-11-28 -->
# Feature: Item Inspector

## Purpose
Read any single item by index straight from the packed chunks on B2 (LitData random access) and prove it is byte-identical to the raw files.

## Used By
- UI: `/datasets/[id]`, "Item inspector" card
- API: `GET /datasets/{dataset_id}/versions/{version}/items/{index}`
- CLI: `litpack.py inspect --dataset <id> --version <n> --index <i>`

## Core Functions
- `service/streaming.py`: `SensorStreamingDataset.__getitem__`, `read_item`
- `service/explorer.py`: `get_item`
- `service/sensors.py`: `decode_files`, `item_sha256`

## Canonical Files
- Pattern exemplar: `services/api/app/service/streaming.py`

## Inputs
- dataset_id, version, index (path). `index` is LitData's global index (0 to item_count - 1). The response's `index` is the stored item's own generated index, which can differ from the position because `optimize` workers share one work queue and do not preserve input order; label, frame and checksum always belong to that stored item.

## Outputs
- `ItemView`: label, frame PNG (base64), 256 lidar (x, y) points, named telemetry, recomputed sha256, manifest sha256, `checksum_ok`, chunk filename

## Flow
- `StreamingDataset(input_dir=s3://..., storage_options=...)` is opened once per version and kept in a small in-process cache.
- `ds[index]` downloads only the chunk holding that item (boto3 GET with the sample's user agent) into `<cache>/inspect/`.
- The item's three original files are re-hashed and compared with the raw manifest line for that item.

## Edge Cases
- Index out of range: 400.
- Version not ready: 400.
- A second read of the same chunk is served from the local cache (no request).

## UX States (if applicable)
- Empty: "Available once a version is packed."
- Loading: skeleton while the chunk downloads.
- Error: inline `ErrorState`; a checksum mismatch renders a red badge instead of failing silently.

## Verification
- Test files: `services/api/tests/test_litdata_roundtrip.py::test_random_access_returns_item_with_matching_checksum`; live step 3 of `live_tests/test_litdata_b2.py` (20 random indices)
- Required cases: first, middle and last index; checksum match; out of range
- Focused verify command: `cd services/api && .venv/bin/python -m pytest tests/test_litdata_roundtrip.py -k random_access`
- Default pre-PR verify command: `pnpm verify`
- Full local verify command: `pnpm verify:full` when E2E/live prerequisites apply
- Pass criteria: every inspected item reports `checksum_ok: true`

## Related Docs
- [README.md](../../README.md)
- [ARCHITECTURE.md](../../ARCHITECTURE.md)
- [docs/app-workflows.md](../app-workflows.md)
