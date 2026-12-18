<!-- last_verified: 2026-11-28 -->
# Feature: Datasets

## Purpose
Turn BridgeData V2 JPEGs, synthetic sensor files or an existing raw prefix into versioned LitData chunks on B2.

## Used By
- UI: `/datasets` (list and "New dataset" dialog), `/datasets/[id]` (overview, versions, edit, delete)
- API: `GET/POST /datasets`, `GET/PATCH/DELETE /datasets/{dataset_id}`, `POST /datasets/{dataset_id}/versions`
- `POST /datasets/{dataset_id}/versions` returns 202 after one record read: the queued status is set in memory and the queued version row is written to `dataset.json` on a background thread (`service/datasets.py::_add_queued_version`, idempotent against the job's own row), so the dialog does not wait on B2 writes
- Job: `service/jobs.py::create_dataset_job`, `new_version_job` (in-process worker thread)
- CLI: `services/api/scripts/litpack.py generate | optimize`

## BridgeData V2 import

Send a dataset name and `"source": "bridgedata"` to `POST /datasets` to queue
the pinned `datacol2_robot_desk/fold_cloth/25..30` subset. The job
discovers primary-camera JPEGs in numeric group, trajectory and frame order.
It reads the first line of each episode's `lang.txt` as the task and
verifies the JPEGs against `examples/bridgedata-v2.sha256`.

Each original JPEG is uploaded as `image/jpeg` under
`<root>raw/bridgedata/<dataset_id>/<upstream_path>`. The raw manifest
records the item index, upstream path, episode, step, task, raw key, byte
size and SHA-256. LitData stores each JPEG as bytes with integer and
string metadata. Packing and repacking verify the SHA-256 again. A version
becomes ready after the raw manifest, chunk objects and LitData index are
written. Dataset deletion includes its exact BridgeData raw prefix.

Use `bridge-probe` from the repository root to time downloading, uploading
and packing whole episodes from the pinned subset. Set
`SAMPLE_ROOT_PREFIX` and `ALLOWED_KEY_PREFIX` in the process environment
to the same dedicated, slash-terminated prefix before running the probe.

```bash
services/api/.venv/bin/python services/api/scripts/litpack.py bridge-probe --frames 500 --report bridge-probe.json
```

The frame budget is an upper bound. The report counts bytes and objects
for the original JPEGs in the download and upload stages and for chunk
objects in the pack stage. Throughput uses decimal MB/s. The probe leaves
the dataset under the configured prefix for the caller's scoped cleanup.

## Core Functions
- `service/datasets.py`: `create_dataset`, `list_datasets`, `update_dataset`, `create_version`, `delete_dataset`
- `service/sensors.py`: `generate_item`, `item_stem`, `item_sha256`
- `service/jobs.py`: `generate_synthetic`, `scan_raw_prefix`
- `service/packing.py`: `pack_item` (LitData `fn`), `optimize_version`

## Canonical Files
- Pattern exemplar: `services/api/app/service/packing.py`
- Form exemplar: `apps/web/src/components/datasets/create-dataset-dialog.tsx`

## Inputs
- `DatasetCreate`: name (2 to 50 chars), description, source (`bridgedata`, `synthetic` or `b2`), item_count (500, 2,000, 10,000, 50,000), robots (1, 2, 4, 8), sessions_per_robot (1, 2, 4), seed, raw_prefix (b2 only), chunk_bytes (4MB, 16MB, 64MB), optimize_workers (1, 2, 4)
- `DatasetUpdate`: name, description
- `VersionCreate`: chunk_bytes, optimize_workers

## Outputs
- `<root>raw/<dataset_id>-rNN/sNNN/<item>.png|.npy|.json` (synthetic source)
- `<root>optimized/<dataset_id>/dataset.json`, `raw-manifest.jsonl`, `status.json`
- `<root>optimized/<dataset_id>/v<n>/chunk-*.bin`, `index.json`, `version.json`

## Flow
- The API validates the form, writes `dataset.json` with v1 `queued`, and returns 202.
- The job worker generates each item (one PNG, one NPY, one JSON) into local staging and uploads them with 32 parallel `put_object` calls, or scans an existing prefix for complete triplets.
- It writes the raw manifest (index, keys, label, sha256 over the three files), with its own step "writing the item manifest to B2 (N items)": the single PUT can take seconds after the last upload.
- LitData `optimize` packs the original bytes into chunks under `v1/` and uploads them through boto3 with the sample's user agent (obstore stays off in every LitData process, see [ARCHITECTURE.md](../../ARCHITECTURE.md#litdata-storage-boundary)), then `version.json` records chunk and item counts.
- Progress text carries counts: "generating raw files: N of M items", "uploading raw files to B2: N of M files", "downloading raw files from B2: N of M items" and, while `optimize` runs, "packing vN with LitData optimize: N of M items" (each optimize worker writes its own item count to a temporary file after every item, which the job thread sums once a second; LitData's quiet mode has no progress hook). Once every item is packed the step reads "all M items packed, writing the last chunk and index" while optimize finishes. Generation reports every item and uploads and downloads report every finished file; the polled in-memory status takes each update, and `status.json` in B2 is rewritten at most every 5 seconds (`jobs._Throttle`), so no B2 round trip lands on each item.
- The version row turns `running` as soon as the worker picks the job up, so it never says `queued` while the Overview says `running`.
- A new version re-reads the raw files from B2 (the real "convert a small-file bucket" path): it downloads them to local staging with 32 concurrent GETs per 500-item batch, then packs from staging like v1. Packing straight from B2 fetched one item per optimize-worker call, serially, which took minutes per thousand items with 1 worker.

## Edge Cases
- Duplicate name: 409. Names slugify to the dataset ID used in every key.
- A value outside the offered choices: 422 from the API, blocked earlier by the form selectors.
- If B2 denies an immediate request, the API returns 403 with a `storage_access_denied` code, message, refused key prefix, and selected item count in `detail`. A queued failure exposes the same fields under `status.error`. The count is zero if the operation failed before any items were selected. If B2 also denies the status write, the worker keeps the failure in memory for polling.
- The create dialog and failed-job details link to the [B2 setup guide](../setup-b2.md) so you can check application key permissions for the reported prefix.
- `raw_prefix` outside `<root>raw/`: 400.
- Delete or new version while a job runs: 409.
- Delete removes only `optimized/<id>/`, its run reports and, for synthetic datasets, `raw/<id>-rNN/` for its own robots. An adopted raw prefix is never deleted.
- Raw bytes changed since the manifest was written: `pack_item` fails the version instead of packing mismatched data.

## UX States (if applicable)
- Empty: "No datasets yet" with the create dialog.
- Loading: skeleton rows; the detail page polls every 2 s while a job is queued or running.
- Queued: the Overview names how many jobs are ahead in the single job worker and links the one running now.
- Succeeded: the Overview shows "Train on vN" and "Benchmark vN", which select that tab in the Run panel and scroll to it. With no runs yet, the "Runs on this dataset" card points at that panel.
- Error: inline `ErrorState` with retry; job failures show the message on the overview card.

## Verification
- BridgeData verification uses deterministic JPEG fixtures in `test_bridgedata_source.py`, `test_datasets_api.py`, `test_repack_staging.py` and `test_job_queue.py`. The opt-in `live_tests/test_bridgedata_b2.py` checks actual B2 JPEGs against the official source and pinned digests.
- Test files: `services/api/tests/test_datasets_api.py`, `test_sensors.py`, `test_litdata_roundtrip.py`, `test_repack_staging.py`, `test_job_queue.py`, `apps/web/src/lib/dataset-schema.test.ts`, `apps/web/src/lib/job-queue.test.ts`, live `services/api/live_tests/test_litdata_b2.py`
- Required cases: create, list, patch, duplicate, finite-field rejection, raw-prefix validation, prefix-scoped delete
- Focused verify command: `cd services/api && .venv/bin/python -m pytest tests/test_datasets_api.py tests/test_litdata_roundtrip.py`
- Default pre-PR verify command: `pnpm verify`
- Full local verify command: `pnpm verify:full` when E2E/live prerequisites apply
- Pass criteria: all listed tests green; the live test packs 10,000 items and reads each back exactly once

## Related Docs
- [README.md](../../README.md)
- [ARCHITECTURE.md](../../ARCHITECTURE.md)
- [docs/app-workflows.md](../app-workflows.md)
