import { describe, expect, it } from "vitest";

import {
  DEFAULT_DATASET_FORM,
  DEFAULT_VERSION_FORM,
  datasetCreateSchema,
  defaultRunForm,
  runCreateSchema,
  versionCreateSchema,
  toDatasetCreate,
  toRunCreate,
  type DatasetCreateValues,
} from "./dataset-schema";

const filled: DatasetCreateValues = { ...DEFAULT_DATASET_FORM, name: "Warehouse Fleet A" };

describe("datasetCreateSchema", () => {
  it("pre-selects the guidance values, so only the name is left to fill", () => {
    expect(DEFAULT_DATASET_FORM).toMatchObject({
      name: "", item_count: "2000", robots: "2", sessions_per_robot: "2", seed: "7", chunk_bytes: "16MB", optimize_workers: "2",
    });
    const result = datasetCreateSchema.safeParse(DEFAULT_DATASET_FORM);
    expect(result.success).toBe(false);
    expect(new Set(result.error?.issues.map((i) => i.path[0]))).toEqual(new Set(["name"]));
  });

  it("still rejects a finite field that was cleared", () => {
    const result = datasetCreateSchema.safeParse({ ...filled, chunk_bytes: "" });
    expect(result.error?.issues.map((i) => i.path[0])).toEqual(["chunk_bytes"]);
  });

  it("converts a filled form to the API body", () => {
    expect(datasetCreateSchema.safeParse(filled).success).toBe(true);
    expect(toDatasetCreate(filled)).toMatchObject({ item_count: 2000, robots: 2, seed: 7, raw_prefix: null });
  });

  it("requires a raw prefix only for the b2 source", () => {
    expect(datasetCreateSchema.safeParse({ ...filled, source: "b2" }).success).toBe(false);
    expect(
      datasetCreateSchema.safeParse({ ...filled, source: "b2", raw_prefix: "litdata/raw/fleet-r01/" }).success
    ).toBe(true);
  });
});

describe("default form values", () => {
  it("the New version dialog starts on the guidance values and submits as-is", () => {
    expect(DEFAULT_VERSION_FORM).toEqual({ chunk_bytes: "16MB", optimize_workers: "2" });
    expect(versionCreateSchema.safeParse(DEFAULT_VERSION_FORM).success).toBe(true);
  });

  it("the run form uses guidance when nothing is saved and submits untouched for both kinds", () => {
    const v = defaultRunForm({});
    expect(v).toMatchObject({ kind: "train", batch_size: "64", num_workers: "2", max_steps: "200", per_object_concurrency: "32", benchmark_items: "2000" });
    expect(runCreateSchema.safeParse(v).success).toBe(true);
    expect(runCreateSchema.safeParse({ ...v, kind: "benchmark" }).success).toBe(true);
  });

  it("the run form prefers Settings defaults, including 0 workers", () => {
    const v = defaultRunForm({ batch_size: 128, num_workers: 0, max_steps: 1000, per_object_concurrency: 8, benchmark_items: "all" });
    expect(v).toMatchObject({ batch_size: "128", num_workers: "0", max_steps: "1000", per_object_concurrency: "8", benchmark_items: "all" });
    expect(toRunCreate("fleet", 1, v)).toMatchObject({ batch_size: 128, num_workers: 0, max_steps: 1000 });
  });
});

describe("runCreateSchema", () => {
  const base = {
    batch_size: "64",
    num_workers: "0",
    max_steps: "",
    full_epoch: false,
    per_object_concurrency: "",
    benchmark_items: "",
  };
  const issuePaths = (v: unknown) => {
    const r = runCreateSchema.safeParse(v);
    return r.success ? [] : r.error.issues.map((i) => i.path.join("."));
  };

  it("rejects values outside the offered choices and converts numbers", () => {
    const v = { ...base, kind: "benchmark" as const, per_object_concurrency: "32", benchmark_items: "all" };
    expect(runCreateSchema.safeParse(v).success).toBe(true);
    expect(runCreateSchema.safeParse({ ...v, batch_size: "100" }).success).toBe(false);
    expect(toRunCreate("fleet", 2, v)).toMatchObject({ dataset_id: "fleet", version: 2, num_workers: 0 });
  });

  it("benchmark requires its own fields and ignores the train-only ones", () => {
    expect(issuePaths({ ...base, kind: "benchmark" })).toEqual(["per_object_concurrency", "benchmark_items"]);
    const v = { ...base, kind: "benchmark" as const, per_object_concurrency: "8", benchmark_items: "500" };
    expect(issuePaths(v)).toEqual([]);
    const body = toRunCreate("fleet", 1, v);
    expect(body).toEqual({
      dataset_id: "fleet", version: 1, kind: "benchmark", batch_size: 64, num_workers: 0,
      per_object_concurrency: 8, benchmark_items: "500",
    });
    expect(body).not.toHaveProperty("max_steps");
    expect(body).not.toHaveProperty("full_epoch");
  });

  it("train requires max steps unless Full epoch is on, and never sends benchmark fields", () => {
    expect(issuePaths({ ...base, kind: "train" })).toEqual(["max_steps"]);
    expect(issuePaths({ ...base, kind: "train", max_steps: "999" })).toEqual(["max_steps"]);
    const steps = { ...base, kind: "train" as const, max_steps: "200" };
    expect(issuePaths(steps)).toEqual([]);
    expect(toRunCreate("fleet", 1, steps)).toEqual({
      dataset_id: "fleet", version: 1, kind: "train", batch_size: 64, num_workers: 0, full_epoch: false, max_steps: 200,
    });
    const epoch = { ...base, kind: "train" as const, full_epoch: true };
    expect(issuePaths(epoch)).toEqual([]);
    const body = toRunCreate("fleet", 1, epoch);
    expect(body).toMatchObject({ kind: "train", full_epoch: true });
    expect(body).not.toHaveProperty("max_steps");
    expect(body).not.toHaveProperty("per_object_concurrency");
    expect(body).not.toHaveProperty("benchmark_items");
  });
});
