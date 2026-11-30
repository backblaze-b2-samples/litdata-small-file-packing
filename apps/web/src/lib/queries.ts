"use client";

import {
  useMutation,
  useQuery,
  useQueryClient,
  type QueryClient,
} from "@tanstack/react-query";
import {
  ApiError,
  createDataset,
  createRun,
  createVersion,
  deleteDataset,
  deleteFile,
  deleteRun,
  getCheckpointUrl,
  getChunks,
  getDataset,
  getDatasetStats,
  getItem,
  getRawFiles,
  getRun,
  getRunDevice,
  listDatasets,
  listRuns,
  updateDataset,
  getDownloadUrl,
  getFileDetail,
  getFiles,
  getFolders,
  getFileStats,
  getHealth,
  getPreviewUrl,
  getUploadActivity,
} from "@/lib/api-client";
import type {
  Dataset,
  DatasetCreate,
  DatasetUpdate,
  FileMetadata,
  FolderList,
  FileMetadataDetail,
  FileUrlResponse,
  JobStatus,
  RunCreate,
  RunReport,
  RunSummary,
  VersionCreate,
} from "@litdata-small-file-packing/shared";
import { qk } from "@/lib/generated/query-keys";

// Query keys are GENERATED from the API contract (`pnpm gen:api`) and their
// hierarchy is declared in `scripts/gen/api-gen.config.json`, so invalidating
// a parent key still reaches its children and no hook can invent a key the API
// cannot answer. Re-exported here because this module is the data layer's
// public surface: components and tests import `qk` from `@/lib/queries`.
//
// The caching policy below — staleTime, refetchInterval, retry, `enabled`
// gating, the query-vs-mutation choice, and the cache surgery in
// `dropDeletedFileFromCache` — is hand-written on purpose and is never
// generated.
export { qk };

export type Health = Awaited<ReturnType<typeof getHealth>>;

/**
 * Gate a query on something being open/visible. Deliberately the only option we
 * expose, so callers can't drift the caching policy per call site — the ⌘K
 * palette reuses `useFiles`' key (and therefore its cache) instead of fetching
 * its own private, smaller list.
 */
export interface QueryGate {
  enabled?: boolean;
}

export function useFiles(prefix = "", limit = 100, { enabled = true }: QueryGate = {}) {
  return useQuery<FileMetadata[], ApiError>({
    queryKey: qk.files(prefix, limit),
    queryFn: () => getFiles(prefix, limit),
    enabled,
  });
}

/** One folder level under `prefix` (File Browser navigation). */
export function useFolders(prefix = "") {
  return useQuery<FolderList, ApiError>({
    queryKey: qk.folders(prefix),
    queryFn: () => getFolders(prefix),
  });
}

export function useFileStats({ enabled = true }: QueryGate = {}) {
  return useQuery({
    queryKey: qk.stats(),
    queryFn: getFileStats,
    enabled,
  });
}

export function useUploadActivity(days = 7) {
  return useQuery({
    queryKey: qk.uploadActivity(days),
    queryFn: () => getUploadActivity(days),
  });
}

// Presigned preview URL — only fetched when `enabled` is true (e.g., when
// the dialog opens for a specific file). Kept short-lived (60s) because
// the URL itself has a presigned expiry and is cheap to regenerate.
export function usePreviewUrl(key: string | undefined, enabled: boolean) {
  return useQuery({
    queryKey: qk.preview(key ?? ""),
    queryFn: () => getPreviewUrl(key as string),
    enabled: enabled && !!key,
    staleTime: 60_000,
  });
}

// Rich metadata for an already-stored file. The server recomputes it on demand
// (a full object download), so it's only fetched when `enabled` — i.e. the
// preview dialog is open AND the user expands "Detailed metadata". Kept
// short-lived like the preview URL; cheap correctness under key overwrites.
export function useFileDetail(key: string | undefined, enabled: boolean) {
  return useQuery<FileMetadataDetail, ApiError>({
    queryKey: qk.detail(key ?? ""),
    queryFn: () => getFileDetail(key as string),
    enabled: enabled && !!key,
    staleTime: 60_000,
  });
}

// Health poll for the top-of-app B2 banner. `retry: false` and letting a
// failed fetch leave `data` undefined keeps a down API silent (the
// per-component ErrorState covers that); the banner only reacts to an up API
// reporting b2_connected: false. Polls every 60s and on window focus.
export function useHealth() {
  return useQuery<Health>({
    queryKey: qk.health(),
    queryFn: getHealth,
    refetchInterval: 60_000,
    staleTime: 30_000,
    retry: false,
  });
}

/**
 * Drop a deleted object from every cached file list, plus its own cached
 * preview/detail entries.
 *
 * Invalidation alone is not enough: the refetch re-lists the whole bucket and
 * took 5-6s in practice, so the success toast fired while the row was still
 * listed — and using that stale row's Preview 404'd. Editing the cache makes
 * the row disappear with the toast; the invalidation that follows still
 * reconciles against the server.
 *
 * Exported for tests — the mutation below is its only production caller.
 */
export function dropDeletedFileFromCache(qc: QueryClient, fileKey: string) {
  qc.setQueriesData<FileMetadata[]>(
    // Partial key: matches qk.files(prefix, limit) for every prefix/limit.
    { queryKey: [...qk.all, "files"] },
    (previous) =>
      previous ? previous.filter((file) => file.key !== fileKey) : previous,
  );
  // A presigned URL for a deleted key can only 404 now.
  qc.removeQueries({ queryKey: qk.preview(fileKey) });
  qc.removeQueries({ queryKey: qk.detail(fileKey) });
}

/**
 * Fetch a download URL for one file.
 *
 * A mutation, not a query: it has a server side effect (it bumps the download
 * counter) and it must never be cached or replayed. Being a mutation is also
 * what gives the UI an honest pending state — the old code awaited the presign
 * inside a plain click handler, so a slow round trip left the screen completely
 * unchanged and a user could not tell a working download from a dead button.
 *
 * The caller performs the navigation (see `lib/browser-download.ts`) and gets
 * `isPending` / `variables` for the pending row.
 */
export function useDownloadUrl() {
  const qc = useQueryClient();
  return useMutation<FileUrlResponse, ApiError, FileMetadata>({
    mutationFn: (file) => getDownloadUrl(file.key),
    // The server counted a download, so the dashboard's "Total Downloads" is
    // now stale. Cheap: /files/stats reads a cached bucket listing.
    onSuccess: () => qc.invalidateQueries({ queryKey: qk.stats() }),
  });
}

export function useDeleteFile() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (fileKey: string) => deleteFile(fileKey),
    onSuccess: (_data, fileKey) => {
      // Remove the row immediately, then reconcile everything (lists, stats,
      // activity) against the server in the background.
      dropDeletedFileFromCache(qc, fileKey);
      qc.invalidateQueries({ queryKey: qk.all });
    },
  });
}

// --- Datasets and runs ------------------------------------------------------
//
// Long work (generate + pack, re-pack, train, benchmark) runs in the API's job
// worker and reports progress in `status`. Detail queries poll every 2s while
// that status is queued/running and stop by themselves once it settles, so an
// idle page costs nothing.

const ACTIVE_POLL_MS = 2_000;

export function isActive(status: JobStatus | undefined): boolean {
  return status?.state === "queued" || status?.state === "running";
}

export function useDatasets() {
  return useQuery({
    queryKey: qk.datasets(),
    queryFn: () => listDatasets(),
    refetchInterval: (q) =>
      q.state.data?.items.some((d) => isActive(d.status)) ? ACTIVE_POLL_MS : false,
  });
}

/** Re-poll while `bytes` is null: the API is still listing the bucket in the background. */
export const STATS_PENDING_POLL_MS = 3_000;

export function useDatasetStats() {
  return useQuery({
    queryKey: qk.datasetStats(),
    queryFn: getDatasetStats,
    refetchInterval: (q) => (q.state.data && typeof q.state.data.bytes !== "number" ? STATS_PENDING_POLL_MS : false),
  });
}

export function useDataset(datasetId: string) {
  return useQuery<Dataset, ApiError>({
    queryKey: qk.dataset(datasetId),
    queryFn: () => getDataset(datasetId),
    enabled: !!datasetId,
    refetchInterval: (q) => (isActive(q.state.data?.status) ? ACTIVE_POLL_MS : false),
  });
}

export function useChunks(datasetId: string, version: number | undefined) {
  return useQuery({
    queryKey: qk.chunks(datasetId, version ?? 0),
    queryFn: () => getChunks(datasetId, version as number),
    enabled: !!datasetId && !!version,
    staleTime: Infinity, // a packed version is immutable
  });
}

export function useRawFiles(datasetId: string, cursor: string | undefined) {
  return useQuery({
    queryKey: qk.rawFiles(datasetId, cursor),
    queryFn: () => getRawFiles(datasetId, cursor),
    enabled: !!datasetId,
  });
}

export function useItem(datasetId: string, version: number | undefined, position: number | undefined) {
  return useQuery({
    queryKey: qk.item(datasetId, version ?? 0, position ?? -1),
    queryFn: () => getItem(datasetId, version as number, position as number),
    enabled: !!datasetId && !!version && position !== undefined && position >= 0,
    staleTime: Infinity,
    retry: false,
  });
}

export function useRuns(datasetId?: string) {
  return useQuery({
    queryKey: qk.runs(datasetId),
    queryFn: () => listRuns(datasetId),
    refetchInterval: (q) =>
      q.state.data?.items.some((r) => isActive(r.status)) ? ACTIVE_POLL_MS : false,
  });
}

export function useRun(runId: string) {
  return useQuery<RunReport, ApiError>({
    queryKey: qk.run(runId),
    queryFn: () => getRun(runId),
    enabled: !!runId,
    refetchInterval: (q) => (isActive(q.state.data?.status) ? ACTIVE_POLL_MS : false),
  });
}

function invalidateDatasets(qc: QueryClient) {
  qc.invalidateQueries({ queryKey: [...qk.all, "datasets"] });
}

export function useCreateDataset() {
  const qc = useQueryClient();
  return useMutation<Dataset, ApiError, DatasetCreate>({
    mutationFn: createDataset,
    onSuccess: () => invalidateDatasets(qc),
  });
}

export function useUpdateDataset(datasetId: string) {
  const qc = useQueryClient();
  return useMutation<Dataset, ApiError, DatasetUpdate>({
    mutationFn: (body) => updateDataset(datasetId, body),
    onSuccess: (data) => {
      qc.setQueryData(qk.dataset(datasetId), data);
      invalidateDatasets(qc);
    },
  });
}

export function useDeleteDataset() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (datasetId: string) => deleteDataset(datasetId),
    onSuccess: (_data, datasetId) => {
      qc.removeQueries({ queryKey: qk.dataset(datasetId) });
      // Deleting a dataset also deleted its raw files, versions and runs.
      qc.invalidateQueries({ queryKey: qk.all });
    },
  });
}

export function useCreateVersion(datasetId: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: VersionCreate) => createVersion(datasetId, body),
    onSuccess: () => qc.invalidateQueries({ queryKey: qk.dataset(datasetId) }),
  });
}

export function useCreateRun() {
  const qc = useQueryClient();
  return useMutation<RunSummary, ApiError, RunCreate>({
    mutationFn: createRun,
    onSuccess: () => qc.invalidateQueries({ queryKey: [...qk.all, "runs"] }),
  });
}

export function useDeleteRun() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (runId: string) => deleteRun(runId),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: [...qk.all, "runs"] });
      qc.invalidateQueries({ queryKey: qk.datasetStats() });
    },
  });
}

/** A mutation, not a query: each click signs a fresh short-lived URL. */
export function useCheckpointUrl() {
  return useMutation({ mutationFn: (runId: string) => getCheckpointUrl(runId) });
}

/**
 * Download one object by key (a chunk, index.json, version.json). Same
 * presigned-GET endpoint as the bucket explorer, so it also counts as a download.
 */
export function useKeyDownload() {
  const qc = useQueryClient();
  return useMutation<FileUrlResponse, ApiError, string>({
    mutationFn: (key) => getDownloadUrl(key),
    onSuccess: () => qc.invalidateQueries({ queryKey: qk.stats() }),
  });
}

/** The API host's device never changes while it runs, so it is read once per session. */
export function useRunDevice() {
  return useQuery({
    queryKey: qk.runDevice(),
    queryFn: getRunDevice,
    staleTime: Infinity,
    retry: false,
  });
}
