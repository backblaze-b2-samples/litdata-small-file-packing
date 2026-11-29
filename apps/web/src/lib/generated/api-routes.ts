// GENERATED FILE — DO NOT EDIT.
//
// Written by `pnpm gen:api` from:
//   docs/api/openapi.json
//   scripts/gen/api-gen.config.json
//
// Hand edits are discarded by the next `pnpm gen:api`. `pnpm gen:check`
// (part of `pnpm verify:web`) fails while this file disagrees with the
// contract. To change what is here, change the FastAPI route or Pydantic
// model and re-run `pnpm contract:export && pnpm gen:api`.

/** The verbs this app's routes actually use, narrowed from the contract. */
export type ApiClientRoute = {
  method: "delete" | "get" | "patch" | "post";
  path: string;
};

/**
 * Every frontend-callable operation in the contract, keyed by the name
 * `scripts/gen/api-gen.config.json` gives it. `as const` keeps each path and
 * verb a literal type, so a template-literal parameter can require a `{…}`
 * placeholder and a `.method.toUpperCase()` stays exact.
 */
export const API_CLIENT_ROUTES = {
  datasetDelete: { method: "delete", path: "/datasets/{dataset_id}" },
  fileByKeyDelete: { method: "delete", path: "/files-by-key" },
  legacyFileDelete: { method: "delete", path: "/files/{key}" },
  runDelete: { method: "delete", path: "/runs/{run_id}" },
  datasets: { method: "get", path: "/datasets" },
  dataset: { method: "get", path: "/datasets/{dataset_id}" },
  datasetRaw: { method: "get", path: "/datasets/{dataset_id}/raw" },
  versionChunks: { method: "get", path: "/datasets/{dataset_id}/versions/{version}/chunks" },
  datasetItem: { method: "get", path: "/datasets/{dataset_id}/versions/{version}/items/{position}" },
  datasetStats: { method: "get", path: "/datasets/stats" },
  files: { method: "get", path: "/files" },
  fileByKeyDetail: { method: "get", path: "/files-by-key/detail" },
  fileByKeyDownload: { method: "get", path: "/files-by-key/download" },
  fileByKeyMetadata: { method: "get", path: "/files-by-key/metadata" },
  fileByKeyPreview: { method: "get", path: "/files-by-key/preview" },
  legacyFileMetadata: { method: "get", path: "/files/{key}" },
  legacyFileDownload: { method: "get", path: "/files/{key}/download" },
  legacyFilePreview: { method: "get", path: "/files/{key}/preview" },
  fileStats: { method: "get", path: "/files/stats" },
  uploadActivity: { method: "get", path: "/files/stats/activity" },
  folders: { method: "get", path: "/folders" },
  health: { method: "get", path: "/health" },
  runs: { method: "get", path: "/runs" },
  run: { method: "get", path: "/runs/{run_id}" },
  runCheckpoint: { method: "get", path: "/runs/{run_id}/checkpoint" },
  runDevice: { method: "get", path: "/runs/device" },
  datasetUpdate: { method: "patch", path: "/datasets/{dataset_id}" },
  datasetCreate: { method: "post", path: "/datasets" },
  versionCreate: { method: "post", path: "/datasets/{dataset_id}/versions" },
  runCreate: { method: "post", path: "/runs" },
} as const satisfies Record<string, ApiClientRoute>;
