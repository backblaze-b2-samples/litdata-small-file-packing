<!-- last_verified: 2026-11-28 -->
# Feature: Chunk Explorer

## Purpose
Show what LitData actually wrote for one dataset version, and the raw small files it came from, without browsing the whole bucket.

## Used By
- UI: `/datasets/[id]`, "Chunk explorer" card (Chunks and Raw files tabs)
- API: `GET /datasets/{dataset_id}/versions/{version}/chunks`, `GET /datasets/{dataset_id}/raw`, plus the bucket explorer's `/files-by-key/download` and `/files-by-key/preview`

## Core Functions
- `service/explorer.py`: `list_chunks`, `list_raw`, `_index_chunks`
- `repo/b2_bulk.py`: `list_prefix`, `list_page`

## Canonical Files
- Pattern exemplar: `apps/web/src/components/datasets/chunk-explorer.tsx`

## Inputs
- dataset_id, version (path); cursor, limit (raw files, query)

## Outputs
- `ChunkList`: per chunk the key, size, item count and position range (from `index.json` in order; shown as "Positions"), plus the `index.json` and `version.json` keys
- `RawFileList` returns a page of raw keys with size, modified time, and dataset-relative display path. `next_cursor` is the S3 continuation token.

## Flow
- Read `index.json` once per version (cached in process: a packed version never changes).
- List `optimized/<id>/v<n>/` for real object sizes and join them to the chunk table.
- The Raw files tab pages through the dataset's raw prefix and displays relative paths. JPEG and PNG previews use the full key for the presigned GET.

## Edge Cases
- Version not ready: 400 with its state.
- A synthetic dataset's raw listing filters to its own `<id>-rNN/` robots, so a neighbouring dataset with a longer name never appears.
- Downloads use the kit's presigned GET, so bytes never pass through the API.

## UX States (if applicable)
- Empty: "No packed version is ready yet."
- Loading: skeleton block.
- Error: inline `ErrorState` with retry.

## Verification
- Test files: `services/api/tests/test_datasets_api.py::test_chunk_explorer_ranges`
- Required cases: position ranges, sizes joined from the listing, version not ready
- Focused verify command: `cd services/api && .venv/bin/python -m pytest tests/test_datasets_api.py -k chunk`
- Default pre-PR verify command: `pnpm verify`
- Full local verify command: `pnpm verify:full` when E2E/live prerequisites apply
- Pass criteria: ranges are contiguous from 0 and the last range ends at item_count - 1

## Related Docs
- [README.md](../../README.md)
- [ARCHITECTURE.md](../../ARCHITECTURE.md)
- [docs/app-workflows.md](../app-workflows.md)
