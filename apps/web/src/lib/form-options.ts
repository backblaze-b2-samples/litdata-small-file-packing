/**
 * The finite choices every form offers, declared once. They mirror the
 * `Literal[...]` fields on the API's request models (DatasetCreate,
 * VersionCreate, RunCreate), which reject anything else with a 422.
 *
 * `guidance` is the safe starting value. Forms pre-select it (unless a
 * Settings default overrides it) so the primary button works untouched.
 */

export interface Choice<T extends string | number> {
  value: T;
  label: string;
}

export const CHUNK_BYTES: Choice<string>[] = ["4MB", "16MB", "64MB"].map((v) => ({
  value: v,
  label: v,
}));
export const OPTIMIZE_WORKERS: Choice<number>[] = [1, 2, 4].map((n) => ({ value: n, label: `${n}` }));

export const BATCH_SIZES: Choice<number>[] = [32, 64, 128].map((n) => ({ value: n, label: `${n}` }));
export const NUM_WORKERS: Choice<number>[] = [
  { value: 0, label: "0 (main process, safe macOS fallback)" },
  { value: 2, label: "2" },
  { value: 4, label: "4" },
];
export const MAX_STEPS: Choice<number>[] = [50, 200, 1000].map((n) => ({
  value: n,
  label: n.toLocaleString("en-US"),
}));
export const CONCURRENCY: Choice<number>[] = [8, 32, 64].map((n) => ({ value: n, label: `${n}` }));
export const BENCHMARK_ITEMS: Choice<string>[] = [
  { value: "500", label: "500" },
  { value: "2000", label: "2,000" },
  { value: "all", label: "All items" },
];

export const GUIDANCE = {
  chunk_bytes: "16MB",
  optimize_workers: 2,
  batch_size: 64,
  num_workers: 2,
  max_steps: 200,
  per_object_concurrency: 32,
  benchmark_items: "2000",
} as const;

export function labelOf<T extends string | number>(choices: Choice<T>[], value: T): string {
  return choices.find((c) => c.value === value)?.label ?? String(value);
}
