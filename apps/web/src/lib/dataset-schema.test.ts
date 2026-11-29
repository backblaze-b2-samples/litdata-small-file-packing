import { describe, expect, it } from "vitest";

import {
  EMPTY_DATASET_FORM,
  datasetCreateSchema,
  runCreateSchema,
  toDatasetCreate,
  toRunCreate,
  type DatasetCreateValues,
} from "./dataset-schema";

const filled: DatasetCreateValues = {
  ...EMPTY_DATASET_FORM,
  name: "Warehouse Fleet A",
  item_count: "2000",
  robots: "2",
  sessions_per_robot: "2",
  seed: "7",
  chunk_bytes: "16MB",
  optimize_workers: "2",
};

describe("datasetCreateSchema", () => {
  it("does not accept the empty form: every finite field must be picked", () => {
    const result = datasetCreateSchema.safeParse(EMPTY_DATASET_FORM);
    expect(result.success).toBe(false);
    const fields = result.error?.issues.map((i) => i.path[0]);
    expect(fields).toEqual(expect.arrayContaining(["name", "item_count", "chunk_bytes", "seed"]));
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

describe("runCreateSchema", () => {
  it("rejects values outside the offered choices and converts numbers", () => {
    const v = {
      kind: "benchmark" as const,
      batch_size: "64",
      num_workers: "0",
      max_steps: "200",
      full_epoch: false,
      per_object_concurrency: "32",
      benchmark_items: "all",
    };
    expect(runCreateSchema.safeParse(v).success).toBe(true);
    expect(runCreateSchema.safeParse({ ...v, batch_size: "100" }).success).toBe(false);
    expect(toRunCreate("fleet", 2, v)).toMatchObject({ dataset_id: "fleet", version: 2, num_workers: 0 });
  });
});
