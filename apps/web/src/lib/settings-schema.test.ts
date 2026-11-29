import { describe, expect, it } from "vitest";

import { settingsSchema, type SettingsValues } from "@/lib/settings-schema";

const valid: SettingsValues = {
  theme: "dark",
  batch_size: "64",
  num_workers: "none",
  max_steps: "1000",
  per_object_concurrency: "32",
  benchmark_items: "all",
};

describe("settingsSchema", () => {
  it("accepts offered choices and the no-default sentinel", () => {
    expect(settingsSchema.safeParse(valid).success).toBe(true);
  });

  it("rejects values the API would refuse", () => {
    expect(settingsSchema.safeParse({ ...valid, batch_size: "100" }).success).toBe(false);
    expect(settingsSchema.safeParse({ ...valid, benchmark_items: "" }).success).toBe(false);
    expect(settingsSchema.safeParse({ ...valid, theme: "neon" }).success).toBe(false);
  });
});
