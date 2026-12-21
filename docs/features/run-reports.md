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
- Training mirrors optimizer step, fit throughput and loss. The final report identifies the behavior cloning task and its inputs and target. It records fit, validation and held-out episode and eligible step counts, excluded steps, train and validation loss by epoch, and the checkpoint epoch selected by validation loss.
- Held-out evaluation reports overall and per-dimension action MSE in original units and gripper accuracy. It compares them with the fit-set mean action and majority gripper class on the same held-out steps. The checkpoint and loss history are uploaded before the job reports success.
- The run configuration shows the packed dataset version and batch size. Training adds the step limit or full-epoch setting. Benchmarks show DataLoader workers, per-object concurrency and the number of items selected.
- `GET /runs/{id}` merges the report, the live status and a down-sampled loss curve (at most ~500 points); while this process runs the training, report and loss come from the in-memory mirror.
- `GET /runs` reads each run's report and `status.json` concurrently (`reports.read_summaries`); `GET /datasets` does the same per dataset. Reading the statuses one after another took about 6 seconds with 14 datasets or 25 runs.

## Edge Cases
- `host` is a hardware description (OS, architecture, CPU count), never the machine's hostname.
- No checkpoint (benchmark or unfinished run): 404 on the checkpoint route.
- A training report shows the checkpoint's key under its download button, from `reports/<run-id>/` on (without the deployment's root prefix).
- Legacy training runs display a legacy label, optimizer loss and any available checkpoint download. The training throughput card reports steps per second for behavior cloning runs.
- Delete while running: 409. Delete is scoped to `reports/<run-id>/`.

## UX States (if applicable)
- Empty: "No runs yet" (on `/runs` it links to the datasets; on a dataset page it points at that page's Run panel).
- Queued: the run page names how many jobs are ahead in the single job worker and links the running job; the run turns `running` the moment the worker picks it up.
- Loading: skeleton; active runs poll every 2 s.
- Error: inline `ErrorState`.

## Verification
- Test files: `services/api/tests/test_datasets_api.py::test_runs_need_a_ready_version_and_report_lifecycle`, `apps/web/src/lib/run-config.test.ts`, `services/api/tests/test_run_progress.py`, `services/api/tests/test_job_queue.py`
- Required cases: run refused on a version that is not ready, report readable before it finishes, delete refused while running
- Focused verify command: `cd services/api && .venv/bin/python -m pytest tests/test_datasets_api.py -k runs`
- Default pre-PR verify command: `pnpm verify`
- Full local verify command: `pnpm verify:full` when E2E/live prerequisites apply
- Pass criteria: the run's report validates against `RunReport` and its prefix holds report, metrics, checkpoint and status

## Related Docs
- [README.md](../../README.md)
- [ARCHITECTURE.md](../../ARCHITECTURE.md)
- [docs/app-workflows.md](../app-workflows.md)
