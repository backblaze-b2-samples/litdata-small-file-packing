<!-- last_verified: 2026-11-28 -->
# App Workflows

User journeys inside the application.

## Create and Pack a Dataset

- User clicks "New dataset" on the dashboard or on `/datasets`
- Fills in a name (2 to 50 characters, lowercased into the dataset ID) and an optional description
- Picks a chunk size (16 MB by default) and packing worker count, then clicks "Create and pack"
- The importer verifies the first three BridgeData V2 RLDS train shards, uploads each step's JPEG and JSON objects, and packs v1
- To try another chunk size, "New version" downloads the raw files already in B2 to local staging with concurrent GETs, then packs `v2` from there, leaving `v1` and its reports untouched
- Name and description stay editable; delete (danger zone, confirm dialog) removes only this dataset's own prefixes
- See: [Datasets](features/datasets.md)

## Chunk Explorer

- On `/datasets/<id>`, the "Chunk explorer" card shows the selected version
- Chunks tab: every `chunk-*.bin` with size, item count and position range (the "Positions" column), then `index.json` and `version.json`; each row downloads through a presigned GET
- Raw files tab: pages through this dataset's JPEG and JSON objects (Previous / Next); a camera image opens in a preview dialog
- The version picker in the page header switches every card to another ready version
- See: [Chunk Explorer](features/chunk-explorer.md)

## Inspect Items by Position

- On `/datasets/<id>`, the "Item inspector" card takes a position (0 to item count - 1) or "Random"; a non-integer, negative or out-of-range value shows an inline error
- The API reads that one item through LitData `StreamingDataset` random access: two ranged GETs fetch only that item's bytes from its chunk on B2, and nothing is cached
- The card shows "Position N → item M": chunks store items in packing order, so the stored item's own index can differ from the position
- The card shows retained cameras by slot, language instruction, state, action, episode, step, source shard and record, and aggregate SHA-256, and a green "Checksum matches the raw manifest" badge (red if the bytes differ)
- See: [Item Inspector](features/item-inspector.md)

## Train from Streamed Batches

- On `/datasets/<id>`, the run panel defaults to "Train"
- User picks the batch size and max steps, or turns on "Full epoch" for one fit pass over the steps with camera 0
- A read-only "Device" field shows what the API host detected (CUDA, MPS or CPU)
- Values saved on the Settings page pre-select these controls; unsaved ones start on their guidance value, so "Start run" works untouched
- "Start run" queues the run and opens `/runs/<run-id>`, which polls "step N/M, loss X" and draws the loss chart, steps, throughput, device and versions while the run trains
- The report shows device, items/s, train and validation loss, split counts, held-out action MSE and gripper accuracy with baselines, and the selected checkpoint epoch and download
- See: [Streaming Training](features/streaming-training.md)

## Compare Packed and Per-File Reads

- In the run panel, user switches the kind to "Benchmark reads" and picks how many items (500, 2,000 or all) and the per-object GET concurrency; the train-only fields (max steps, full epoch) are hidden
- The run streams a cold packed epoch, then fetches the same steps' retained JPEGs and step JSON, one GET per object
- The report shows a bar per method plus items, bytes, requests, read time and items/s, with how each request count was obtained; both full and partial runs yield an exactly-once result
- See: [Read Comparison](features/read-comparison.md)

## Run Reports

- `/runs` lists every run newest first, with status, device, throughput and final loss
- `/runs/<run-id>` shows the report stored at `reports/<run-id>/report.json`, the exactly-once badge, the LitData and PyTorch versions and the host description
- A finished run can be deleted (only `reports/<run-id>/` is removed)
- Runs started from `litpack.py` on another host appear here too, because they write to the same bucket
- See: [Run Reports](features/run-reports.md)

## View Dashboard

- User navigates to `/`
- Stat cards: datasets, items, LitData chunks, bytes stored under the sample root, last run throughput with its device, and the latest packed vs per-file read times
- "Latest training loss" charts the most recent finished training run, linked to its report
- "Recent runs" lists the last six runs
- Empty states point to the Datasets page
- See: [Dashboard](features/dashboard.md)

## Browse the Bucket

- User navigates to `/files` to see every object in the bucket, including other apps' data, raw sensor files, chunks and reports
- Files are shown in a tree; folders auto-expand until most listed files are reachable, and a notice says when the listing was capped
- Clicking a file opens its preview (JPEG frames render; `.npy`, `.json` and `.bin` show size and checksums in the metadata panel) with Download and Delete
- `/files?preview=<key>` opens a specific file directly (used by the command palette)
- See: [File Browser](features/file-browser.md)

## Change Preferences

- User navigates to `/settings`
- **Theme**: Light, Dark or System; applied on save and persisted by `next-themes` (the header toggle drives the same state)
- **Run-form defaults**: batch size, DataLoader workers, max steps, per-object concurrency and benchmark items. Each can stay on "No default (use guidance)". Saved values live in this browser's `localStorage` and pre-select the run panel on dataset pages
- Saving reports honestly: a success toast, or a warning when the browser blocked storage
- See: [Settings](features/settings.md)
