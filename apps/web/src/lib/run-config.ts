/**
 * The parameters a run was started with (the Train / Benchmark tab fields),
 * read back from `report.json`'s `config` so a non-default run is
 * identifiable from its report page. Older or hand-written reports may lack a
 * key; it is then left out rather than shown as a guess.
 */

import type { RunReport } from "@litdata-small-file-packing/shared";

import { BATCH_SIZES, BENCHMARK_ITEMS, CONCURRENCY, MAX_STEPS, labelOf } from "@/lib/form-options";

export interface ConfigRow {
  label: string;
  value: string;
}

type ReportConfig = Pick<RunReport, "kind" | "version" | "config">;

function num(config: RunReport["config"], key: string): number | undefined {
  const v = config[key];
  return typeof v === "number" ? v : undefined;
}

export function runConfigRows({ kind, version, config }: ReportConfig): ConfigRow[] {
  const rows: ConfigRow[] = [{ label: "Dataset version", value: `v${version}` }];
  const batch = num(config, "batch_size");
  if (batch !== undefined) rows.push({ label: "Batch size", value: labelOf(BATCH_SIZES, batch) });
  const workers = num(config, "num_workers");
  // Bare count: the form's NUM_WORKERS labels carry guidance text.
  if (workers !== undefined) rows.push({ label: "DataLoader workers", value: String(workers) });
  if (kind === "train") {
    if (config.full_epoch === true) {
      rows.push({ label: "Length", value: "Full epoch" });
    } else {
      const steps = num(config, "max_steps");
      if (steps !== undefined) rows.push({ label: "Max steps", value: labelOf(MAX_STEPS, steps) });
    }
  } else {
    const conc = num(config, "per_object_concurrency");
    if (conc !== undefined) rows.push({ label: "Per-object concurrency", value: labelOf(CONCURRENCY, conc) });
    const items = config.benchmark_items;
    if (typeof items === "string") rows.push({ label: "Benchmark items", value: labelOf(BENCHMARK_ITEMS, items) });
  }
  return rows;
}

/**
 * A run's object key from `reports/<run-id>/` on, so the page shows where a file
 * sits without the deployment's private root prefix in front of it.
 */
export function runRelativeKey(key: string, runId: string): string {
  const at = key.lastIndexOf(`reports/${runId}/`);
  return at >= 0 ? key.slice(at) : key;
}
