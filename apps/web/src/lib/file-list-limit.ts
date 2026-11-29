/**
 * How many objects `/files` asks for, and the copy that admits it.
 *
 * `GET /files` returns the newest `limit` objects under a prefix. A bucket with
 * thousands of objects therefore shows a recent slice; older objects are
 * reached by opening folders (`GET /folders`, one level at a time), which
 * narrows the prefix the newest-N list is taken from.
 */
export const FILE_LIST_LIMIT = 100;

function formatCount(value: number): string {
  return new Intl.NumberFormat(undefined).format(value);
}

/**
 * Copy for the truncation notice, or `null` when nothing is being hidden.
 *
 * @param shown  rows currently rendered (the API response length)
 * @param total  bucket-wide object count from `/files/stats`; `undefined` while
 *               that query is still loading or if it failed
 * @param limit  the limit the list was requested with
 */
export function fileListTruncationNotice(
  shown: number,
  total: number | undefined,
  limit: number = FILE_LIST_LIMIT,
  folder = "",
): string | null {
  // Fewer rows than the limit means the API had nothing more to give.
  if (shown < limit) return null;

  const reach = "Open a folder above to reach older objects.";
  // The bucket-wide total says nothing about one folder, so it is left out there.
  if (folder) {
    return `Showing the ${formatCount(shown)} most recent objects in ${folder}. Open a subfolder above to reach older objects.`;
  }

  if (typeof total === "number" && Number.isFinite(total) && total > shown) {
    return `Showing the ${formatCount(shown)} most recent of ${formatCount(
      total,
    )} objects in this bucket. ${reach}`;
  }

  // Hit the limit but the bucket total is unknown (stats still loading, or it
  // disagrees with the list). Still admit the cap rather than implying "all".
  return `Showing the ${formatCount(shown)} most recent objects in this bucket. ${reach}`;
}

export interface FolderCrumb {
  label: string;
  prefix: string;
}

/** Ancestors of a folder prefix, root first: "a/b/" -> [a/, a/b/]. */
export function folderCrumbs(prefix: string): FolderCrumb[] {
  const parts = prefix.split("/").filter(Boolean);
  return parts.map((label, i) => ({ label, prefix: parts.slice(0, i + 1).join("/") + "/" }));
}

/** A folder prefix's own name: "litdata/raw/fleet-r01/" -> "fleet-r01". */
export function folderLabel(prefix: string): string {
  return prefix.split("/").filter(Boolean).pop() ?? prefix;
}
