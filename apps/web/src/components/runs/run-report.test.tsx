import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import type { RunReport } from "@litdata-small-file-packing/shared";
import { expect, it, vi } from "vitest";

import { RunReportView } from "./run-report";

vi.mock("@/lib/queries", () => ({ useCheckpointUrl: () => ({ isPending: false }) }));

const base = {
  run_id: "run-1", dataset_id: "bridge", version: 1, kind: "train", host: "test",
  device: "cpu", created_at: "2026-12-18T12:00:00Z", config: { batch_size: 64 },
  status: { state: "succeeded", step: "report written", progress: 1 },
  report_key: "reports/run-1/report.json", checkpoint_key: "reports/run-1/checkpoint.pt",
  exactly_once: null, gpu_utilization: null, held_out_accuracy: null, loss: [],
};

it("renders held-out action and gripper comparisons, split sizes, and the selected checkpoint", () => {
  const report = {
    ...base,
    task: "behavior_cloning",
    inputs: ["image_0", "state", "instruction"],
    held_out_mse: 0.0123, baseline_mse: 0.0456,
    held_out_gripper_accuracy: 0.95, baseline_gripper_accuracy: 0.55,
    held_out_mse_by_dimension: [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07],
    baseline_mse_by_dimension: [0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.17],
    split_counts: {
      fit: { episodes: 7, eligible_steps: 112 },
      validation: { episodes: 1, eligible_steps: 16 },
      held_out: { episodes: 2, eligible_steps: 32 },
    },
    selected_epoch: 3, excluded_no_primary_view: 10,
    train_loss_curve: [{ epoch: 3, loss: 0.1 }],
    validation_loss_curve: [{ epoch: 3, loss: 0.2 }],
  } as unknown as RunReport;
  const markup = renderToStaticMarkup(createElement(RunReportView, { report }));
  expect(markup).toContain("Held-out action MSE");
  expect(markup).toContain("camera image, robot state, and language instruction");
  for (const text of ["0.0123", "0.0456", "Mean action", "Majority gripper class", "95%", "55%",
    "action_0", "action_6", "0.17", "Selected checkpoint epoch", "Eligible steps", "112", "Validation",
    "Excluded steps without camera 0", "Validation loss"]) {
    expect(markup).toContain(text);
  }
});

it("identifies a legacy training report and keeps its download available", () => {
  const report = { ...base, items_per_second: 64, held_out_accuracy: 0.9, train_samples: 32, held_out_samples: 16 } as unknown as RunReport;
  const markup = renderToStaticMarkup(createElement(RunReportView, { report }));
  expect(markup).toContain("Legacy training run");
  expect(markup).toContain("Download checkpoint.pt");
  expect(markup).not.toContain("Held-out action MSE");
  expect(markup).not.toContain("Training throughput");
});

it("shows where the checkpoint is stored, relative to the sample root", () => {
  const report = {
    ...base, task: "behavior_cloning", inputs: ["image_0", "state"],
    report_key: "litdata/private-root/reports/run-1/report.json",
    checkpoint_key: "litdata/private-root/reports/run-1/checkpoint.pt",
  } as unknown as RunReport;
  const markup = renderToStaticMarkup(createElement(RunReportView, { report }));
  expect(markup).toContain("Download checkpoint.pt");
  expect(markup).toContain("reports/run-1/checkpoint.pt");
  expect(markup).toContain("camera image and robot state");
  expect(markup).not.toContain("private-root/reports/run-1/checkpoint.pt");
});
