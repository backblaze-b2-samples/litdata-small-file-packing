<!-- last_verified: 2026-11-28 -->
# Feature: Run Reports

## Purpose
Keep every run's evidence (counts, timings, device, versions, loss, checkpoint, exactly-once result) in the bucket next to the data, so runs from different hosts compare side by side.

## Used By
- UI: `/runs` (all runs), `/runs/[id]` (report, run configuration, loss chart, comparison bars, exactly-once badge, checkpoint download, delete behind a confirmation dialog)
- API: `GET /runs`, `GET /runs/{run_id}`, `GET /runs/{run_id}/checkpoint`, `DELETE /runs/{run_id}`
- CLI: every `litpack.py train | benchmark` writes one (`--no-report` deletes it after printing)

## Core Functions
- `service/reports.py`: `write_report`, `write_metrics`, `upload_checkpoint`, `read_loss`, `to_report`
- `service/runs.py`: `create_run`, `list_runs`, `get_run`, `checkpoint_url`, `delete_run`

## Canonical Files
- Pattern exemplar: `services/api/app/service/reports.py`

## Inputs
- run_id (path); dataset_id (optional list filter)

## Outputs
- `reports/<run-id>/report.json`, `metrics.jsonl`, `checkpoint.pt` (train), `status.json`
- `PresignedUrl` (600 s) for the checkpoint

## Flow
- `POST /runs` writes a skeleton `report.json` (config, host, item and chunk counts) and queues the run.
- The job writes LitData and PyTorch versions as soon as it starts. A training run then rewrites `report.json` (device, steps, items/s, first and last loss) and `metrics.jsonl` at most once a second while it trains, on a background thread. Before the first step the status line names each warm-up stage (loading PyTorch, opening the StreamingDataset with the detected device, waiting for the first batch) and the device shows as soon as it is picked, all in memory only. On each of the first 10 steps, then every 10, the job also mirrors those report fields and the losses in memory (`reports.set_live`), like the job status, so the Steps tile and the loss chart on the run page move with the "step N/M" status line instead of trailing a slow B2 write. The background write never overwrites the newer in-memory status (`set_status(..., mirror=False)`). At the end it fills in timings and results and uploads the checkpoint with the sample's UA-tagged client. Each wrap-up step after the last progress tick gets its own in-memory status line, at the bar's current position, so the line does not sit on "step N/N" or "100%" while they run: for training "all N steps done, stopping the DataLoader workers", "verifying exactly-once over the first epoch" (when a full epoch ran), "saving the checkpoint", "writing the loss metrics to B2", "uploading the checkpoint to B2 (X MB)"; for a benchmark "cold packed epoch through LitData: 100%, stopping the DataLoader workers", then "one GET per raw file: 0%" as soon as the per-file phase starts (its ticks publish on every whole percent); for both "writing the run report to B2" before "report written".
- The run page lists the parameters the run was started with, read from `report.json`'s `config` (`lib/run-config.ts`): dataset version, batch size and DataLoader workers for both kinds, then Max steps or Full epoch for training, or per-object concurrency and benchmark items for a benchmark. A key an older report lacks is left out.
- `GET /runs/{id}` merges the report, the live status and a down-sampled loss curve (at most ~500 points); while this process runs the training, report and loss come from the in-memory mirror.
- `GET /runs` reads each run's report and `status.json` concurrently (`reports.read_summaries`); `GET /datasets` does the same per dataset. Reading the statuses one after another took about 6 seconds with 14 datasets or 25 runs.

## Edge Cases
- `host` is a hardware description (OS, architecture, CPU count), never the machine's hostname.
- No checkpoint (benchmark or unfinished run): 404 on the checkpoint route.
- Delete while running: 409. Delete is scoped to `reports/<run-id>/`.

## UX States (if applicable)
- Empty: "No runs yet" (on `/runs` it links to the datasets; on a dataset page it points at that page's Run panel).
- Queued: the run page names how many jobs are ahead in the single job worker and links the running job; the run turns `running` the moment the worker picks it up.
- Loading: skeleton; active runs poll every 2 s.
- Error: inline `ErrorState`.

## Verification
- Test files: `services/api/tests/test_datasets_api.py::test_runs_need_a_ready_version_and_report_lifecycle`, `apps/web/src/lib/run-config.test.ts`, `services/api/tests/test_run_progress.py`, `services/api/tests/test_job_queue.py`; live steps 5 to 7
- Required cases: run refused on a version that is not ready, report readable before it finishes, delete refused while running
- Focused verify command: `cd services/api && .venv/bin/python -m pytest tests/test_datasets_api.py -k runs`
- Default pre-PR verify command: `pnpm verify`
- Full local verify command: `pnpm verify:full` when E2E/live prerequisites apply
- Pass criteria: the live run's report validates against `RunReport` and its prefix holds report, metrics, checkpoint and status

## Related Docs
- [README.md](../../README.md)
- [ARCHITECTURE.md](../../ARCHITECTURE.md)
- [docs/app-workflows.md](../app-workflows.md)
