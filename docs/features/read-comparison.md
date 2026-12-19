<!-- last_verified: 2026-11-28 -->
# Feature: Read Comparison

## Purpose
Measure, on the same RLDS steps, one cold packed epoch against one GET per retained JPEG and one GET per step JSON, so the cost of the small-file layout is a number instead of a claim.

## Used By
- UI: `/datasets/[id]` run panel (kind "Benchmark reads"), results on `/runs/[id]`, latest result on the dashboard
- API: `POST /runs` with `kind: "benchmark"`
- Job: `service/runs.py::run_job` -> `_benchmark`
- CLI: `litpack.py benchmark --dataset <id> --version <n> --items 2000 --concurrency 32`

## Core Functions
- `service/benchmark.py`: `run_benchmark`, `packed_requests`
- `repo/b2_bulk.py`: `get_many`, `RequestCounter`

## Canonical Files
- Pattern exemplar: `services/api/app/service/benchmark.py`

## Inputs
- `RunCreate`: benchmark_items (500, 2,000, all), per_object_concurrency (8, 32, 64), batch_size, num_workers. The run panel shows and requires the two benchmark fields only for a benchmark and does not send max_steps or full_epoch

## Outputs
- Each side in `report.json` records items, bytes, requests, the counting method, seconds, items per second, a SHA-256 digest and the number of checksum mismatches.
- The packed path hashes the JPEG bytes and reconstructed canonical JSON for each step. The raw path hashes the GET bodies and validates each object digest. Each side reports a digest of its step checksums in stored index order. The exactly-once check validates IDs, counts and step checksums against the manifest for full and partial runs.

## Flow
- Clear `<cache>/bench/<id>/v<n>/`, then stream with `StreamingDataLoader` (no shuffle) until N items are yielded; record which indices came back.
- The packed count combines one logical index GET with an estimate for chunks in the cold cache. The estimate uses one HEAD and one GET per chunk, or one ranged GET per 8 MiB part above 8 MiB. Retries are excluded.
- Per object: fetch exactly the same steps' JPEG and JSON objects, one `get_object` per object, at the chosen concurrency. Requests are counted exactly with a botocore `before-send` hook scoped to the benchmark's own threads.

## Edge Cases
- Prefetched chunks beyond the N items still count on the packed side: that is real cost.
- The numbers are "measured on this run" on this host and network. Nothing in the UI or docs states B2 service limits.

## UX States (if applicable)
- Loading: run page polls a status that advances through "cold packed epoch through LitData: N%" (progress 20% to 60%) and "one GET per raw file: N%" (60% to 95%).
- Device: the benchmark runs no model, so it reads on the CPU; the run panel says so on the Benchmark tab and the report records `cpu`.
- Error: failed status with the message.

## Verification
- Test files: `services/api/tests/test_datasets_api.py::test_packed_request_accounting`, `services/api/tests/test_run_progress.py`; live step 7 (2,000 items)
- Required cases: request accounting for small and multipart chunks, both sides read the same item count
- Focused verify command: `cd services/api && .venv/bin/python -m pytest tests/test_datasets_api.py -k accounting`
- Default pre-PR verify command: `pnpm verify`
- Full local verify command: `pnpm verify:full` when E2E/live prerequisites apply
- On intact BridgeData fixtures, both digests match and the raw path sends one GET per object. Damage to either raw object type or the packed step produces a mismatch in the persisted report.

## Related Docs
- [README.md](../../README.md)
- [ARCHITECTURE.md](../../ARCHITECTURE.md)
- [docs/app-workflows.md](../app-workflows.md)
