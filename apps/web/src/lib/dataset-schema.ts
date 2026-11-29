import { z } from "zod";
import type { DatasetCreate, RunCreate, VersionCreate } from "@litdata-small-file-packing/shared";

import { GUIDANCE } from "@/lib/form-options";
import type { RunDefaults } from "@/lib/run-defaults";

/**
 * Form schemas for the dataset and run forms. Selects bind strings, so every
 * finite field is a string enum here and converted to the API's number on
 * submit. Every form starts on real values (Settings defaults, else the
 * guidance values), so the primary button works untouched; the schema still
 * rejects a field that is empty or outside the offered choices.
 */
const pick = (values: string[], message: string) =>
  z.string().refine((v) => values.includes(v), { message });

export const datasetCreateSchema = z
  .object({
    name: z
      .string()
      .trim()
      .min(2, "Name must be at least 2 characters")
      .max(50, "Name must be 50 characters or fewer")
      .refine((v) => /[a-z0-9].*[a-z0-9]/i.test(v), "Use at least two letters or digits"),
    description: z.string().max(500).optional(),
    source: z.enum(["synthetic", "b2"]),
    item_count: pick(["500", "2000", "10000", "50000"], "Pick an item count"),
    robots: pick(["1", "2", "4", "8"], "Pick a robot count"),
    sessions_per_robot: pick(["1", "2", "4"], "Pick sessions per robot"),
    seed: z.string().regex(/^\d{1,9}$/, "Enter a whole number"),
    raw_prefix: z.string().optional(),
    chunk_bytes: pick(["4MB", "16MB", "64MB"], "Pick a chunk size"),
    optimize_workers: pick(["1", "2", "4"], "Pick a worker count"),
  })
  .refine((v) => v.source !== "b2" || /^\S+$/.test(v.raw_prefix ?? ""), {
    message: "Enter the raw prefix to pack",
    path: ["raw_prefix"],
  });

export type DatasetCreateValues = z.infer<typeof datasetCreateSchema>;

/** The New dataset dialog's starting values: guidance everywhere, the name left for the user. */
export const DEFAULT_DATASET_FORM: DatasetCreateValues = {
  name: "",
  description: "",
  source: "synthetic",
  item_count: String(GUIDANCE.item_count),
  robots: String(GUIDANCE.robots),
  sessions_per_robot: String(GUIDANCE.sessions_per_robot),
  seed: String(GUIDANCE.seed),
  raw_prefix: "",
  chunk_bytes: GUIDANCE.chunk_bytes,
  optimize_workers: String(GUIDANCE.optimize_workers),
};

export function toDatasetCreate(v: DatasetCreateValues): DatasetCreate {
  return {
    name: v.name.trim(),
    description: v.description?.trim() ?? "",
    source: v.source,
    item_count: Number(v.item_count),
    robots: Number(v.robots),
    sessions_per_robot: Number(v.sessions_per_robot),
    seed: Number(v.seed),
    raw_prefix: v.source === "b2" ? v.raw_prefix?.trim() : null,
    chunk_bytes: v.chunk_bytes,
    optimize_workers: Number(v.optimize_workers),
  };
}

export const datasetEditSchema = z.object({
  name: z.string().trim().min(2, "Name must be at least 2 characters").max(50),
  description: z.string().max(500),
});

export const versionCreateSchema = z.object({
  chunk_bytes: pick(["4MB", "16MB", "64MB"], "Pick a chunk size"),
  optimize_workers: pick(["1", "2", "4"], "Pick a worker count"),
});

export const DEFAULT_VERSION_FORM: z.infer<typeof versionCreateSchema> = {
  chunk_bytes: GUIDANCE.chunk_bytes,
  optimize_workers: String(GUIDANCE.optimize_workers),
};

export function toVersionCreate(v: z.infer<typeof versionCreateSchema>): VersionCreate {
  return { chunk_bytes: v.chunk_bytes, optimize_workers: Number(v.optimize_workers) };
}

const RUN_CHOICES = {
  max_steps: { values: ["50", "200", "1000"], message: "Pick a step budget" },
  per_object_concurrency: { values: ["8", "32", "64"], message: "Pick a concurrency" },
  benchmark_items: { values: ["500", "2000", "all"], message: "Pick how many items" },
} as const;

/** Which kind-specific fields a run kind shows and requires. Shared fields apply to both. */
export const RUN_KIND_FIELDS = {
  train: ["max_steps", "full_epoch"],
  benchmark: ["per_object_concurrency", "benchmark_items"],
} as const;

/**
 * One form for both kinds, with conditional refinement: a train run requires
 * a step budget (unless Full epoch is on, which ignores it); a benchmark
 * requires per-object concurrency and an item count. Fields of the other kind
 * are neither validated nor sent, so the API applies its own defaults.
 */
export const runCreateSchema = z
  .object({
    kind: z.enum(["train", "benchmark"]),
    batch_size: pick(["32", "64", "128"], "Pick a batch size"),
    num_workers: pick(["0", "2", "4"], "Pick a worker count"),
    max_steps: z.string(),
    full_epoch: z.boolean(),
    per_object_concurrency: z.string(),
    benchmark_items: z.string(),
  })
  .superRefine((v, ctx) => {
    const required: (keyof typeof RUN_CHOICES)[] =
      v.kind === "train" ? (v.full_epoch ? [] : ["max_steps"]) : ["per_object_concurrency", "benchmark_items"];
    for (const field of required) {
      const { values, message } = RUN_CHOICES[field];
      if (!(values as readonly string[]).includes(v[field])) {
        ctx.addIssue({ code: "custom", message, path: [field] });
      }
    }
  });

export type RunCreateValues = z.infer<typeof runCreateSchema>;

/** The run form's starting values: what the user saved on Settings, else the guidance value. */
export function defaultRunForm(saved: RunDefaults): RunCreateValues {
  return {
    kind: "train",
    batch_size: String(saved.batch_size ?? GUIDANCE.batch_size),
    num_workers: String(saved.num_workers ?? GUIDANCE.num_workers),
    max_steps: String(saved.max_steps ?? GUIDANCE.max_steps),
    full_epoch: false,
    per_object_concurrency: String(saved.per_object_concurrency ?? GUIDANCE.per_object_concurrency),
    benchmark_items: saved.benchmark_items ?? GUIDANCE.benchmark_items,
  };
}

export function toRunCreate(datasetId: string, version: number, v: RunCreateValues): RunCreate {
  const shared = {
    dataset_id: datasetId,
    version,
    kind: v.kind,
    batch_size: Number(v.batch_size),
    num_workers: Number(v.num_workers),
  };
  if (v.kind === "benchmark") {
    return {
      ...shared,
      per_object_concurrency: Number(v.per_object_concurrency),
      benchmark_items: v.benchmark_items,
    };
  }
  return {
    ...shared,
    full_epoch: v.full_epoch,
    ...(v.max_steps ? { max_steps: Number(v.max_steps) } : {}),
  };
}
