import type {
  ChunkList,
  DailyUploadCount,
  Dataset,
  DatasetCreate,
  DatasetList,
  DatasetStats,
  DatasetUpdate,
  DatasetVersion,
  DeleteFileResponse,
  DeleteResult,
  FileMetadata,
  FileMetadataDetail,
  FileUrlResponse,
  FolderList,
  HealthStatus,
  DeviceInfo,
  ItemView,
  PresignedUrl,
  RawFileList,
  RunCreate,
  RunList,
  RunReport,
  RunSummary,
  StorageAccessDeniedDetail,
  UploadStats,
  VersionCreate,
} from "@litdata-small-file-packing/shared";

import { API_CLIENT_ROUTES } from "./generated/api-routes";

// The route registry is GENERATED from the API contract (`pnpm gen:api`), so
// it cannot drift from FastAPI. Re-exported from here because this module is
// the frontend's API surface: consumers and the contract test import it from
// `lib/api-client`, and that import path should not change just because the
// registry moved behind a generator.
//
// Everything else in this file is hand-written on purpose — error policy, base
// URL resolution, the legacy-route fallback, the CORS diagnostics and path
// parameter substitution are per-app judgement the contract does not describe. See
// `scripts/gen/api-gen.config.json` (`escapeHatch`).
export { API_CLIENT_ROUTES };

// Single-origin deploys (Vercel `services`: one project serving web + API) put
// the API under /api on the same origin, so no NEXT_PUBLIC_API_URL is needed —
// a production build with it unset defaults to the relative "/api". An explicit
// NEXT_PUBLIC_API_URL still wins (two-project / separate-origin deploys). Local
// dev (NODE_ENV !== "production") falls back to the dev API port.
export const API_BASE =
  process.env.NEXT_PUBLIC_API_URL ||
  (process.env.NODE_ENV === "production" ? "/api" : "http://localhost:8000");

/** Typed API error with HTTP status code for caller-side branching. */
export class ApiError extends Error {
  constructor(
    message: string,
    public readonly status: number,
    public readonly storageError?: StorageAccessDeniedDetail,
  ) {
    super(message);
    this.name = "ApiError";
  }

  /** True for 408, 429, 500, 502, 503, 504 — worth retrying. */
  get isRetryable(): boolean {
    return [408, 429, 500, 502, 503, 504].includes(this.status);
  }

  get isNotFound(): boolean {
    return this.status === 404;
  }

  get isConflict(): boolean {
    return this.status === 409;
  }
}

function isStorageAccessDenied(detail: unknown): detail is StorageAccessDeniedDetail {
  if (typeof detail !== "object" || detail === null) return false;
  const { code, message, prefix, selected_count } = detail as Partial<StorageAccessDeniedDetail>;
  return code === "storage_access_denied" && typeof message === "string" &&
    typeof prefix === "string" && typeof selected_count === "number" &&
    Number.isSafeInteger(selected_count) && selected_count >= 0;
}

/**
 * Build the right status-0 ApiError for a thrown fetch().
 *
 * fetch() rejects with a TypeError for genuinely-offline/DNS failures AND for
 * responses the browser refused to expose — most notably a cross-origin 500
 * that shipped without `Access-Control-Allow-Origin`. We can't tell those apart
 * from the error object, but `navigator.onLine === false` reliably means the
 * device has no connectivity. Anything else reached the network, so the most
 * likely cause is the server erroring with a CORS-blocked response — point the
 * developer at the API logs instead of blaming their connection.
 */
function networkError(): ApiError {
  if (typeof navigator !== "undefined" && navigator.onLine === false) {
    return new ApiError("You appear to be offline — check your connection", 0);
  }
  return new ApiError(
    "Couldn't reach the API, or the server returned an error the browser blocked (CORS). Check the API logs.",
    0,
  );
}

async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, init);
  } catch {
    throw networkError();
  }
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    const detail: unknown = body?.detail;
    if (res.status === 403 && isStorageAccessDenied(detail)) {
      throw new ApiError(detail.message, res.status, detail);
    }
    throw new ApiError(
      typeof detail === "string" && detail ? detail : `API error: ${res.status}`,
      res.status,
    );
  }
  return res.json();
}

function isEndpointUnavailable(error: unknown): error is ApiError {
  return (
    error instanceof ApiError &&
    error.status === 404 &&
    (error.message === "Not Found" || error.message === "API error: 404")
  );
}

async function apiFetchWithLegacyFallback<T>(
  path: string,
  legacyPath: () => string,
  init?: RequestInit
): Promise<T> {
  try {
    return await apiFetch<T>(path, init);
  } catch (error) {
    if (isEndpointUnavailable(error)) {
      return apiFetch<T>(legacyPath(), init);
    }
    throw error;
  }
}

function fileKeyQuery(key: string): string {
  if (key.length === 0) {
    throw new ApiError("File key is required", 400);
  }
  return new URLSearchParams({ key }).toString();
}

function legacyFileKeyPath(
  key: string,
  options: { blockRouteCollisions?: boolean } = {}
): string {
  if (!isLegacyPathFallbackSafe(key, options)) {
    throw new ApiError("Current API version required for this file key", 404);
  }
  return encodeURIComponent(key);
}

/**
 * Substitute a file key into a legacy `{key}` path template. The parameter type
 * requires the literal `{key}` placeholder, so passing a registry path that has
 * no placeholder is a compile error rather than a silent no-op that would send
 * the request to a keyless URL.
 */
function legacyFileKeyRoute(
  path: `${string}{key}${string}`,
  key: string,
  options: { blockRouteCollisions?: boolean } = {}
): string {
  return path.replace("{key}", legacyFileKeyPath(key, options));
}

function isLegacyPathFallbackSafe(
  key: string,
  { blockRouteCollisions = false }: { blockRouteCollisions?: boolean } = {}
): boolean {
  if (/(\.\.\/|\/\.\.|\\|%2e%2e|%00|\x00)/i.test(key)) return false;
  if (!blockRouteCollisions) return true;

  const lowerKey = key.toLowerCase();
  if (lowerKey === "stats" || lowerKey === "stats/activity") return false;
  if (lowerKey.endsWith("/download") || lowerKey.endsWith("/preview")) return false;
  return true;
}

export async function getHealth() {
  return apiFetch<HealthStatus>(API_CLIENT_ROUTES.health.path);
}

export async function getFiles(prefix = "", limit = 100) {
  return apiFetch<FileMetadata[]>(
    `${API_CLIENT_ROUTES.files.path}?prefix=${encodeURIComponent(prefix)}&limit=${limit}`
  );
}

export async function getFolders(prefix = "") {
  return apiFetch<FolderList>(`${API_CLIENT_ROUTES.folders.path}?prefix=${encodeURIComponent(prefix)}`);
}

export async function getFileStats() {
  return apiFetch<UploadStats>(API_CLIENT_ROUTES.fileStats.path);
}

export async function getUploadActivity(days = 7) {
  return apiFetch<DailyUploadCount[]>(
    `${API_CLIENT_ROUTES.uploadActivity.path}?days=${days}`
  );
}

export async function getFile(key: string) {
  return apiFetchWithLegacyFallback<FileMetadata>(
    `${API_CLIENT_ROUTES.fileByKeyMetadata.path}?${fileKeyQuery(key)}`,
    () =>
      legacyFileKeyRoute(API_CLIENT_ROUTES.legacyFileMetadata.path, key, {
        blockRouteCollisions: true,
      })
  );
}

/**
 * Rich metadata (checksums, image/PDF fields) for an already-stored file.
 * The server recomputes this on demand by downloading the object, so it's a
 * heavier call than getFile — fetch it lazily (only when the user asks to see
 * details). No legacy path fallback: this endpoint is new, so an older backend
 * wouldn't serve it under any route.
 */
export async function getFileDetail(key: string) {
  return apiFetch<FileMetadataDetail>(
    `${API_CLIENT_ROUTES.fileByKeyDetail.path}?${fileKeyQuery(key)}`
  );
}

export async function getDownloadUrl(key: string) {
  return apiFetchWithLegacyFallback<FileUrlResponse>(
    `${API_CLIENT_ROUTES.fileByKeyDownload.path}?${fileKeyQuery(key)}`,
    () => legacyFileKeyRoute(API_CLIENT_ROUTES.legacyFileDownload.path, key)
  );
}

/** Preview-only presigned URL — does NOT increment the download counter. */
export async function getPreviewUrl(key: string) {
  return apiFetchWithLegacyFallback<FileUrlResponse>(
    `${API_CLIENT_ROUTES.fileByKeyPreview.path}?${fileKeyQuery(key)}`,
    () => legacyFileKeyRoute(API_CLIENT_ROUTES.legacyFilePreview.path, key)
  );
}

export async function deleteFile(key: string) {
  return apiFetchWithLegacyFallback<DeleteFileResponse>(
    `${API_CLIENT_ROUTES.fileByKeyDelete.path}?${fileKeyQuery(key)}`,
    () => legacyFileKeyRoute(API_CLIENT_ROUTES.legacyFileDelete.path, key),
    {
      // Derived from the registry so the verb the contract test checks is the
      // verb actually sent — a hardcoded "DELETE" could silently disagree.
      method: API_CLIENT_ROUTES.fileByKeyDelete.method.toUpperCase(),
    }
  );
}

/**
 * Fill a registry path template (`/datasets/{dataset_id}`) with encoded values.
 * Throws on a placeholder left unfilled, so a typo can never send a request to
 * a literal `{dataset_id}` URL.
 */
export function routePath(
  template: string,
  params: Record<string, string | number>
): string {
  const path = template.replace(/\{(\w+)\}/g, (_match, name: string) => {
    if (!(name in params)) {
      throw new ApiError(`Missing path parameter: ${name}`, 400);
    }
    return encodeURIComponent(String(params[name]));
  });
  return path;
}

function withQuery(path: string, query: Record<string, string | number | undefined>) {
  const entries = Object.entries(query).filter(
    (entry): entry is [string, string | number] => entry[1] !== undefined && entry[1] !== ""
  );
  if (entries.length === 0) return path;
  return `${path}?${new URLSearchParams(entries.map(([k, v]) => [k, String(v)])).toString()}`;
}

function jsonInit(route: { method: string }, body?: unknown): RequestInit {
  return {
    method: route.method.toUpperCase(),
    headers: body === undefined ? undefined : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  };
}

const R = API_CLIENT_ROUTES;

export async function listDatasets(cursor?: string, limit = 50) {
  return apiFetch<DatasetList>(withQuery(R.datasets.path, { cursor, limit }));
}

export async function createDataset(body: DatasetCreate) {
  return apiFetch<Dataset>(R.datasetCreate.path, jsonInit(R.datasetCreate, body));
}

export async function getDatasetStats() {
  return apiFetch<DatasetStats>(R.datasetStats.path);
}

export async function getDataset(datasetId: string) {
  return apiFetch<Dataset>(routePath(R.dataset.path, { dataset_id: datasetId }));
}

export async function updateDataset(datasetId: string, body: DatasetUpdate) {
  return apiFetch<Dataset>(
    routePath(R.datasetUpdate.path, { dataset_id: datasetId }),
    jsonInit(R.datasetUpdate, body)
  );
}

export async function deleteDataset(datasetId: string) {
  return apiFetch<DeleteResult>(
    routePath(R.datasetDelete.path, { dataset_id: datasetId }),
    jsonInit(R.datasetDelete)
  );
}

export async function createVersion(datasetId: string, body: VersionCreate) {
  return apiFetch<DatasetVersion>(
    routePath(R.versionCreate.path, { dataset_id: datasetId }),
    jsonInit(R.versionCreate, body)
  );
}

export async function getChunks(datasetId: string, version: number) {
  return apiFetch<ChunkList>(
    routePath(R.versionChunks.path, { dataset_id: datasetId, version })
  );
}

export async function getRawFiles(datasetId: string, cursor?: string, limit = 60) {
  return apiFetch<RawFileList>(
    withQuery(routePath(R.datasetRaw.path, { dataset_id: datasetId }), { cursor, limit })
  );
}

/** `ds[position]`: the position is in packing order; the response carries the stored item's own `index` too. */
export async function getItem(datasetId: string, version: number, position: number) {
  return apiFetch<ItemView>(
    routePath(R.datasetItem.path, { dataset_id: datasetId, version, position })
  );
}

/** The device (cuda, mps or cpu) a run started now would use on the API host. */
export async function getRunDevice() {
  return apiFetch<DeviceInfo>(R.runDevice.path);
}

export async function listRuns(datasetId?: string) {
  return apiFetch<RunList>(withQuery(R.runs.path, { dataset_id: datasetId }));
}

export async function createRun(body: RunCreate) {
  return apiFetch<RunSummary>(R.runCreate.path, jsonInit(R.runCreate, body));
}

export async function getRun(runId: string) {
  return apiFetch<RunReport>(routePath(R.run.path, { run_id: runId }));
}

export async function getCheckpointUrl(runId: string) {
  return apiFetch<PresignedUrl>(routePath(R.runCheckpoint.path, { run_id: runId }));
}

export async function deleteRun(runId: string) {
  return apiFetch<DeleteResult>(
    routePath(R.runDelete.path, { run_id: runId }),
    jsonInit(R.runDelete)
  );
}
