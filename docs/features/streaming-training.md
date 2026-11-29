<!-- last_verified: 2026-11-28 -->
# Feature: Streaming Training

## Purpose
Feed shuffled batches from the packed chunks on B2 into a small PyTorch model on whatever device the host has, with no copy step.

## Used By
- UI: `/datasets/[id]` run panel (kind "Train"), results on `/runs/[id]`
- API: `POST /runs` with `kind: "train"`
- Job: `service/runs.py::run_job` -> `_train`
- CLI: `litpack.py train --dataset <id> --version <n> [--max-steps N | --full-epoch]`

## Core Functions
- `service/training.py::train`
- `service/model.py`: `FusedSensorNet`, `pick_device`, `save_checkpoint`, `load_checkpoint`
- `service/streaming.py`: `open_dataset`, `make_loader`, `check_exactly_once`

## Canonical Files
- Pattern exemplar: `services/api/app/service/training.py`

## Inputs
- `RunCreate`: dataset_id, version, batch_size (32, 64, 128), num_workers (0, 2, 4), max_steps (50, 200, 1,000), full_epoch. The run panel shows and requires max_steps (unless Full epoch is on) only for a train run and does not send benchmark fields; the API defaults any omitted field
- `GET /runs/device` returns `pick_device()`'s choice on the API host; the run panel shows it read-only

## Outputs
- `reports/<run-id>/report.json` (device, steps, items/s, epoch time, GPU utilization on CUDA, first and last loss, exactly-once result)
- `reports/<run-id>/metrics.jsonl` (step, loss), `reports/<run-id>/checkpoint.pt` (state dict + config)

## Flow
- `pick_device()` returns CUDA, else Apple MPS, else CPU. CPU is always enough.
- `StreamingDataset(shuffle=True)` + `StreamingDataLoader(batch_size, num_workers)` stream the chunks into a cold cache under `<cache>/train/`.
- `FusedSensorNet` (small CNN on the frame, PointNet-style shared MLP and max-pool on lidar, MLP on telemetry; under 1M parameters) trains with Adam for `max_steps`, or exactly one epoch when `full_epoch` is on.
- During the first epoch every item's (index, sha256) is recorded; a completed epoch is checked for exactly-once delivery.

## Edge Cases
- `num_workers=0` runs the loader in the API process (the safe macOS fallback).
- A run shorter than one epoch reports exactly-once as "not checked" instead of guessing.
- `PYTORCH_ENABLE_MPS_FALLBACK=1` is set so an op without an MPS kernel falls back to CPU.
- GPU utilization is `null` unless CUDA exposes it.

## UX States (if applicable)
- Loading: run page polls every 2 s and shows "step N/M, loss X".
- Error: failed status with the exception message.

## Verification
- Test files: `services/api/tests/test_litdata_roundtrip.py::test_training_loss_decreases_and_checkpoint_loads`; live step 5
- Required cases: loss decreases over 30 CPU steps, checkpoint loads into a fresh model, parameter count under 1M
- Focused verify command: `cd services/api && .venv/bin/python -m pytest tests/test_litdata_roundtrip.py -k training`
- Default pre-PR verify command: `pnpm verify`
- Full local verify command: `pnpm verify:full` when E2E/live prerequisites apply
- Pass criteria: mean loss of the last steps below the first steps; checkpoint and metrics exist in the report prefix

## Related Docs
- [README.md](../../README.md)
- [ARCHITECTURE.md](../../ARCHITECTURE.md)
- [docs/app-workflows.md](../app-workflows.md)
