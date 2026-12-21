<!-- last_verified: 2026-11-28 -->
# Feature: Item Inspector

## Purpose
Read the item at any position straight from the packed chunks on B2 (LitData random access) and prove it is byte-identical to the raw files.

## Used By
- UI: `/datasets/[id]`, "Item inspector" card
- API: `GET /datasets/{dataset_id}/versions/{version}/items/{position}`
- CLI: `litpack.py inspect --dataset <id> --version <n> --position <p>` (`--index` still works as an alias); prints `position P -> item I` on stderr and the JSON view on stdout

## Core Functions
- `service/streaming.py`: `BridgeStreamingDataset.__getitem__`, `read_item`
- `service/explorer.py`: `get_item`

## Canonical Files
- Pattern exemplar: `services/api/app/service/streaming.py`

## Inputs
- dataset_id, version, position (path). `position` is LitData's index into the packed chunks (0 to item_count - 1), in packing order. The UI labels it "Position" and rejects a non-integer, negative or out-of-range value inline (`apps/web/src/lib/item-position.ts`).

## Outputs
- `ItemView` returns the requested `position` and the stored item's `index`, a base64 PNG preview per retained camera slot, the recomputed and manifest aggregate SHA-256, and `checksum_ok`.
- Each BridgeData step returns its episode, step, source shard and record, language instruction, seven state values, seven action values, and dataset-relative paths to its JSON, camera objects and packed chunk. The card credits [BridgeData V2](https://rail-berkeley.github.io/bridgedata/) and [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- The position is a location in the pack. The stored index identifies the item in the raw manifest and can differ from its position. The card displays both numbers.

## Flow
- The streaming service retrieves and validates a bounded local index copy before opening LitData. Both the initial construction and later reader loads use that copy. The inspector keeps recently opened dataset objects in an in-process cache.
- LitData 0.2.76 opens a `StreamingDataset` with on-demand bytes on, so `ds[position]` outside an epoch does not download the chunk: it issues two ranged GETs on the chunk in B2 (the item's offset pair from the chunk header, then exactly that item's bytes), with the sample's user agent, and writes nothing to the cache.
- The API reconstructs canonical step JSON from the packed scalars and recomputes the aggregate SHA-256 using that JSON and the original JPEG bytes. The API checks the result against both the packed checksum and the raw manifest. Each preview is decoded separately as RGB with a limit of 2 MiB and 2,048 pixels per side.

## Edge Cases
- Position out of range (including negative): 400.
- Version not ready: 400.
- Reading the same position again repeats the two ranged GETs; random access keeps no chunk cache. Ordered training passes and benchmark epochs download whole chunks into the cache.

## UX States (if applicable)
- Empty: "Available once a version is packed."
- Invalid input: inline error under the field; no request is sent.
- Loading: skeleton while the item's bytes are read.
- Error: inline `ErrorState`; a checksum mismatch renders a red badge instead of failing silently.

## Verification
- Test files: `services/api/tests/test_item_inspector.py` (position differs from index, checksum matches, out-of-range is 400, through `explorer.get_item` and the route); `services/api/tests/test_litdata_roundtrip.py::test_random_access_returns_item_with_matching_checksum`; `apps/web/src/lib/item-position.test.ts`
- Required cases: first, middle and last position; position not equal to index; checksum match; out of range
- Focused verify command: `cd services/api && .venv/bin/python -m pytest tests/test_item_inspector.py tests/test_litdata_roundtrip.py -k "item or random_access"`
- Default pre-PR verify command: `pnpm verify`
- Full local verify command: `pnpm verify:full` when E2E/live prerequisites apply
- Pass criteria: every inspected item reports `checksum_ok: true`

## Related Docs
- [README.md](../../README.md)
- [ARCHITECTURE.md](../../ARCHITECTURE.md)
- [docs/app-workflows.md](../app-workflows.md)
