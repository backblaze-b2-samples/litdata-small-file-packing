<!-- last_verified: 2026-11-28 -->
# Feature: Dashboard

## Purpose

The Items card counts dataset items. Throughput uses samples per second for
training and items per second for read comparisons.
Show at a glance how much sensor data is packed, how fast the last run streamed it, and what the latest read comparison measured.

## Used By
- UI: `/` page (dashboard home)
- API: `GET /datasets/stats`, `GET /runs`, `GET /runs/{run_id}`

## Core Functions
- `apps/web/src/components/dashboard/stats-cards.tsx`: six stat cards
- `apps/web/src/components/dashboard/latest-loss-chart.tsx`: loss curve of the latest finished training run
- `apps/web/src/components/dashboard/recent-runs.tsx`: last six runs (reuses `components/runs/runs-table.tsx`)
- `services/api/app/service/explorer.py::get_stats`: totals over datasets, versions, the sample root listing and recent reports
- `apps/web/src/lib/queries.ts`: `useDatasetStats`, `useRuns`, `useRun`

## Canonical Files
- Stats service logic: `services/api/app/service/explorer.py`
- Card layout: `apps/web/src/components/dashboard/stats-cards.tsx`

## Inputs
- None (loads automatically)

## Outputs
- `DatasetStats`: datasets, items, chunks (succeeded versions), bytes under `SAMPLE_ROOT_PREFIX` (null until the first bucket listing has finished), `latest_run` (`RunSummary`), `latest_benchmark` (packed and per-object seconds, items, ratio)

## Flow
- `GET /datasets/stats` lists dataset records, sums items and chunk counts, sums object sizes under the sample root from the kit's shared listing cache without ever waiting on a scan (`b2_bulk.stored_bytes`: the cached listing, else the last completed scan, else null while a background scan runs) and reads the 25 newest run reports
- Cards: datasets, items (with raw file count), LitData chunks, stored bytes, last run throughput and device, latest packed vs per-file read times
- The loss chart picks the newest training run whose status is `succeeded` and loads its report
- The runs table polls every 2 s while any listed run is queued or running

## Edge Cases
- No datasets or runs: zero cards, "No training runs yet", "No runs yet"
- API unavailable: inline `ErrorState` with retry instead of fake zeros
- Bytes include raw files, chunks and reports, so they exceed the packed size shown per version

## UX States
- Loading: skeletons on cards, chart and table, each with visible loading text (`LoadingNotice`, `role="status"`) and `aria-busy` on the container, so the wait reads as loading. The stats endpoint reads dataset records with statuses and recent reports concurrently and never blocks on a full listing: a cold listing took 15-26 seconds on a ~65,000-object bucket and every finished job invalidates it. Until a listing exists the stored-bytes card reads "Counting…" and the query re-polls every 3 seconds
- Empty: empty states pointing at the Datasets page ("Open datasets" in Recent runs); the header's primary "New dataset" button opens the create dialog directly
- Loaded: populated cards, chart and table

## Verification
- Test files: `services/api/tests/test_datasets_api.py::test_stats_totals`, `apps/web/e2e/datasets.spec.ts` (dashboard renders)
- Required cases: totals with one ready dataset, empty bucket
- Focused verify command: `cd services/api && .venv/bin/python -m pytest tests/test_datasets_api.py -k stats`
- Default pre-PR verify command: `pnpm verify`
- Full local verify command: `pnpm verify:full` when the E2E/live prerequisites in [Verification](../verification.md#non-live-verification) are available
- Pass criteria: focused tests and `pnpm verify` green

## Related Docs
- [ARCHITECTURE.md](../../ARCHITECTURE.md)
- [App Workflows](../app-workflows.md)
