import { z } from "zod";
import type { DatasetCreate, RunCreate, VersionCreate } from "@litdata-small-file-packing/shared";

/**
 * Form schemas for the dataset and run forms. Selects bind strings, so every
 * finite field is a string enum here and converted to the API's number on
 * submit. Empty means "not picked yet": the forms show guidance, never a
 * prefilled value, so the user picks each one.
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

export const EMPTY_DATASET_FORM: DatasetCreateValues = {
  name: "",
  description: "",
  source: "synthetic",
  item_count: "",
  robots: "",
  sessions_per_robot: "",
  seed: "",
  raw_prefix: "",
  chunk_bytes: "",
  optimize_workers: "",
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

export function toVersionCreate(v: z.infer<typeof versionCreateSchema>): VersionCreate {
  return { chunk_bytes: v.chunk_bytes, optimize_workers: Number(v.optimize_workers) };
}

export const runCreateSchema = z.object({
  kind: z.enum(["train", "benchmark"]),
  batch_size: pick(["32", "64", "128"], "Pick a batch size"),
  num_workers: pick(["0", "2", "4"], "Pick a worker count"),
  max_steps: pick(["50", "200", "1000"], "Pick a step budget"),
  full_epoch: z.boolean(),
  per_object_concurrency: pick(["8", "32", "64"], "Pick a concurrency"),
  benchmark_items: pick(["500", "2000", "all"], "Pick how many items"),
});

export type RunCreateValues = z.infer<typeof runCreateSchema>;

export function toRunCreate(datasetId: string, version: number, v: RunCreateValues): RunCreate {
  return {
    dataset_id: datasetId,
    version,
    kind: v.kind,
    batch_size: Number(v.batch_size),
    num_workers: Number(v.num_workers),
    max_steps: Number(v.max_steps),
    full_epoch: v.full_epoch,
    per_object_concurrency: Number(v.per_object_concurrency),
    benchmark_items: v.benchmark_items,
  };
}
