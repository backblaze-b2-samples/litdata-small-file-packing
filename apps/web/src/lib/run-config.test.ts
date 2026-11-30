import { describe, expect, it } from "vitest";

import { runConfigRows } from "./run-config";

describe("runConfigRows", () => {
  it("shows a non-default training run's parameters", () => {
    const rows = runConfigRows({
      kind: "train",
      version: 2,
      config: { batch_size: 32, num_workers: 0, max_steps: 1000, full_epoch: true, per_object_concurrency: 32, benchmark_items: "2000" },
    });
    expect(rows).toEqual([
      { label: "Dataset version", value: "v2" },
      { label: "Batch size", value: "32" },
      { label: "DataLoader workers", value: "0" },
      { label: "Length", value: "Full epoch" },
    ]);
  });

  it("shows max steps when full epoch is off", () => {
    const rows = runConfigRows({ kind: "train", version: 1, config: { batch_size: 64, num_workers: 2, max_steps: 1000, full_epoch: false } });
    expect(rows).toContainEqual({ label: "Max steps", value: "1,000" });
  });

  it("shows a benchmark run's parameters and hides training-only ones", () => {
    const rows = runConfigRows({
      kind: "benchmark",
      version: 1,
      config: { batch_size: 128, num_workers: 4, max_steps: 200, full_epoch: false, per_object_concurrency: 8, benchmark_items: "500" },
    });
    expect(rows).toEqual([
      { label: "Dataset version", value: "v1" },
      { label: "Batch size", value: "128" },
      { label: "DataLoader workers", value: "4" },
      { label: "Per-object concurrency", value: "8" },
      { label: "Benchmark items", value: "500" },
    ]);
  });

  it("leaves out keys an older report lacks", () => {
    expect(runConfigRows({ kind: "benchmark", version: 3, config: {} })).toEqual([{ label: "Dataset version", value: "v3" }]);
  });
});
