import type { JobStatus } from "@litdata-small-file-packing/shared";

/** Where a queued job stands in the API's single job worker, or null when not known. */
export function queueNote(status: JobStatus): { text: string; behind: { label: string; href: string } | null } | null {
  if (status.state !== "queued" || status.queue_position === null || status.queue_position === undefined) return null;
  const n = status.queue_position;
  const ref = status.waiting_behind;
  return {
    text: `${n} job${n === 1 ? "" : "s"} ahead in the single job worker`,
    behind: ref ? { label: ref.label, href: ref.kind === "run" ? `/runs/${ref.id}` : `/datasets/${ref.id}` } : null,
  };
}

/** The version to offer "Train" / "Benchmark" on once the dataset's job has succeeded. */
export function nextRunVersion(status: JobStatus, readyVersions: number[]): number | null {
  if (status.state !== "succeeded" || readyVersions.length === 0) return null;
  return readyVersions[readyVersions.length - 1];
}

/** Empty-state copy for a runs table: on a dataset page the run panel is right there. */
export function runsEmptyCopy(onDatasetPage: boolean): { description: string; action: { label: string; href: string } | null } {
  return onDatasetPage
    ? { description: "Start a train or benchmark run with the Run panel on this page.", action: null }
    : { description: "Start a train or benchmark run from a dataset page.", action: { label: "Open datasets", href: "/datasets" } };
}
