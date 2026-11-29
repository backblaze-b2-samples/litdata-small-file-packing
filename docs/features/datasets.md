<!-- last_verified: 2026-11-28 -->
# Feature: Datasets

## Purpose
Turn a small-file sensor corpus (synthetic, or an existing raw prefix in B2) into versioned LitData chunks on B2.

## Used By
- UI: `/datasets` (list and "New dataset" dialog), `/datasets/[id]` (overview, versions, edit, delete)
- API: `GET/POST /datasets`, `GET/PATCH/DELETE /datasets/{dataset_id}`, `POST /datasets/{dataset_id}/versions`
- Job: `service/jobs.py::create_dataset_job`, `new_version_job` (in-process worker thread)
- CLI: `services/api/scripts/litpack.py generate | optimize`

## Core Functions
- `service/datasets.py`: `create_dataset`, `list_datasets`, `update_dataset`, `create_version`, `delete_dataset`
- `service/sensors.py`: `generate_item`, `item_stem`, `item_sha256`
- `service/jobs.py`: `generate_synthetic`, `scan_raw_prefix`
- `service/packing.py`: `pack_item` (LitData `fn`), `optimize_version`

## Canonical Files
- Pattern exemplar: `services/api/app/service/packing.py`
- Form exemplar: `apps/web/src/components/datasets/create-dataset-dialog.tsx`

## Inputs
- `DatasetCreate`: name (2 to 50 chars), description, source (`synthetic` or `b2`), item_count (500, 2,000, 10,000, 50,000), robots (1, 2, 4, 8), sessions_per_robot (1, 2, 4), seed, raw_prefix (b2 only), chunk_bytes (4MB, 16MB, 64MB), optimize_workers (1, 2, 4)
- `DatasetUpdate`: name, description
- `VersionCreate`: chunk_bytes, optimize_workers

## Outputs
- `<root>raw/<dataset_id>-rNN/sNNN/<item>.png|.npy|.json` (synthetic source)
- `<root>optimized/<dataset_id>/dataset.json`, `raw-manifest.jsonl`, `status.json`
- `<root>optimized/<dataset_id>/v<n>/chunk-*.bin`, `index.json`, `version.json`

## Flow
- The API validates the form, writes `dataset.json` with v1 `queued`, and returns 202.
- The job worker generates each item (one PNG, one NPY, one JSON) into local staging and uploads them with 32 parallel `put_object` calls, or scans an existing prefix for complete triplets.
- It writes the raw manifest (index, keys, label, sha256 over the three files).
- LitData `optimize` packs the original bytes into chunks under `v1/` and uploads them through boto3 with the sample's user agent (obstore stays off in every LitData process, see [ARCHITECTURE.md](../../ARCHITECTURE.md#litdata-storage-boundary)), then `version.json` records chunk and item counts.
- A new version re-reads the raw files from B2 (the real "convert a small-file bucket" path).

## Edge Cases
- Duplicate name: 409. Names slugify to the dataset ID used in every key.
- A value outside the offered choices: 422 from the API, blocked earlier by the form selectors.
- `raw_prefix` outside `<root>raw/`: 400.
- Delete or new version while a job runs: 409.
- Delete removes only `optimized/<id>/`, its run reports and, for synthetic datasets, `raw/<id>-rNN/` for its own robots. An adopted raw prefix is never deleted.
- Raw bytes changed since the manifest was written: `pack_item` fails the version instead of packing mismatched data.

## UX States (if applicable)
- Empty: "No datasets yet" with the create dialog.
- Loading: skeleton rows; the detail page polls every 2 s while a job is queued or running.
- Error: inline `ErrorState` with retry; job failures show the message on the overview card.

## Verification
- Test files: `services/api/tests/test_datasets_api.py`, `test_sensors.py`, `test_litdata_roundtrip.py`, `apps/web/src/lib/dataset-schema.test.ts`, live `services/api/live_tests/test_litdata_b2.py`
- Required cases: create, list, patch, duplicate, finite-field rejection, raw-prefix validation, prefix-scoped delete
- Focused verify command: `cd services/api && .venv/bin/python -m pytest tests/test_datasets_api.py tests/test_litdata_roundtrip.py`
- Default pre-PR verify command: `pnpm verify`
- Full local verify command: `pnpm verify:full` when E2E/live prerequisites apply
- Pass criteria: all listed tests green; the live test packs 10,000 items and reads each back exactly once

## Related Docs
- [README.md](../../README.md)
- [ARCHITECTURE.md](../../ARCHITECTURE.md)
- [docs/app-workflows.md](../app-workflows.md)
