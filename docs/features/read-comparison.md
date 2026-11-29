<!-- last_verified: 2026-11-28 -->
# Feature: Read Comparison

## Purpose
Measure, on the same items, one cold packed epoch against one GET per raw file, so the cost of the small-file layout is a number instead of a claim.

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
- `report.json` `packed` and `per_object`: items, bytes, requests, request-count method, seconds, items/s; exactly-once result when all items were read

## Flow
- Clear `<cache>/bench/<id>/v<n>/`, then stream with `StreamingDataLoader` (no shuffle) until N items are yielded; record which indices came back.
- Packed requests: for every file LitData fetched into the cold cache, 1 HEAD + 1 GET (or 1 ranged GET per 8 MiB part above 8 MiB), which is what boto3 `download_file` sends. The report labels this method.
- Per object: fetch exactly the same items' raw files, one `get_object` per file, at the chosen concurrency. Requests are counted exactly with a botocore `before-send` hook scoped to the benchmark's own threads.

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
- Pass criteria: per-object requests are at least 3 per item; packed requests are a small fraction of that

## Related Docs
- [README.md](../../README.md)
- [ARCHITECTURE.md](../../ARCHITECTURE.md)
- [docs/app-workflows.md](../app-workflows.md)
