// GENERATED FILE — DO NOT EDIT.
//
// Written by `pnpm gen:api` from:
//   docs/api/openapi.json
//
// Hand edits are discarded by the next `pnpm gen:api`. `pnpm gen:check`
// (part of `pnpm verify:web`) fails while this file disagrees with the
// contract. To change what is here, change the FastAPI route or Pydantic
// model and re-run `pnpm contract:export && pnpm gen:api`.

export interface BenchmarkSummary {
  dataset_id: string;
  items: number;
  packed_seconds: number;
  per_object_seconds: number;
  run_id: string;
  speedup: number;
  version: number;
}

export interface CameraView {
  frame_png_base64: string;
  raw_uri: string | null;
  slot: number;
}

/**
 * One LitData chunk file and the global item range it holds (from
 * index.json).
 */
export interface ChunkInfo {
  filename: string;
  first_item: number;
  item_count: number;
  key: string;
  last_item: number;
  size_bytes: number;
}

export interface ChunkList {
  chunks: ChunkInfo[];
  index_key: string;
  index_size_bytes: number;
  version: number;
  version_key: string;
}

/** One day's upload count, for the dashboard activity chart. */
export interface DailyUploadCount {
  date: string;
  uploads: number;
}

/**
 * The Dataset record (`optimized/<id>/dataset.json`) plus its current job
 * status.
 */
export interface Dataset {
  created_at: string;
  dataset_id: string;
  description: string;
  item_count: number;
  name: string;
  /** Key prefix holding this dataset's raw small files. */
  raw_prefix: string;
  source: string;
  status: JobStatus;
  versions: DatasetVersion[];
}

/**
 * Import leading BridgeData V2 RLDS train shards and pack their steps into
 * LitData chunks.
 */
export interface DatasetCreate {
  chunk_bytes?: string;
  description?: string;
  name: string;
  optimize_workers?: number;
  /** Number of leading catalog shards. */
  shard_count?: number;
  source: string;
}

export interface DatasetList {
  items: Dataset[];
  next_cursor: string | null;
}

/** Totals behind the dashboard cards, scoped to the sample root prefix. */
export interface DatasetStats {
  bytes: number | null;
  chunks: number;
  datasets: number;
  items: number;
  latest_benchmark: BenchmarkSummary | null;
  latest_run: RunSummary | null;
}

/**
 * Editable dataset fields. Packed data is immutable; a new chunk size is a
 * new version.
 */
export interface DatasetUpdate {
  description?: string | null;
  name?: string | null;
}

/** One LitData-optimized version of a dataset. */
export interface DatasetVersion {
  bytes: number | null;
  chunk_bytes: string;
  chunk_count: number | null;
  created_at: string;
  item_count: number | null;
  litdata_version: string | null;
  optimize_seconds: number | null;
  status: string;
  /** s3:// URI LitData reads, e.g. s3://bucket/litdata/optimized/<id>/v1 */
  uri: string;
  version: number;
}

/** Acknowledgement that one object was removed from the bucket. */
export interface DeleteFileResponse {
  deleted: boolean;
  key: string;
}

export interface DeleteResult {
  deleted_objects: number;
}

/**
 * The torch device a run started now would use on the API host (CUDA, then
 * MPS, then CPU).
 */
export interface DeviceInfo {
  device: string;
}

export interface EpochLoss {
  epoch: number;
  loss: number;
}

/** Result of hashing every streamed item over one full epoch. */
export interface ExactlyOnce {
  checked: boolean;
  checksum_mismatches: number;
  expected: number;
  note: string | null;
  passed: boolean;
  unique: number;
  yielded: number;
}

/** One stored object as the file list and the by-key metadata route see it. */
export interface FileMetadata {
  content_type: string;
  filename: string;
  folder: string;
  key: string;
  size_bytes: number;
  size_human: string;
  uploaded_at: string;
  /**
   * Public object URL, set only when B2_PUBLIC_URL_BASE is configured and
   * the bucket is public. Null otherwise — the UI asks for a presigned URL
   * instead.
   */
  url: string | null;
}

/** Rich metadata recomputed on demand by re-reading the stored object. */
export interface FileMetadataDetail {
  /** Audio/video: bits per second. */
  bitrate: number | null;
  /** Audio/video: codec name. */
  codec: string | null;
  /** Audio/video: duration in seconds. */
  duration_seconds: number | null;
  /**
   * Image-specific: EXIF tags, values stringified. Null for non-images or
   * when no EXIF block was present.
   */
  exif: Record<string, string> | null;
  extension: string;
  filename: string;
  /** Image-specific: pixel height. Null for non-images. */
  image_height: number | null;
  /** Image-specific: pixel width. Null for non-images. */
  image_width: number | null;
  md5: string;
  /**
   * Set when a format-specific extractor was skipped or failed (e.g. an
   * image above Pillow's decompression-bomb limit). The core fields are
   * always exact, so the UI shows this instead of silently dropping the
   * Image / PDF section.
   */
  metadata_warning: string | null;
  mime_type: string;
  /** PDF-specific: author. */
  pdf_author: string | null;
  /** PDF-specific: page count. Null for non-PDFs. */
  pdf_pages: number | null;
  /** PDF-specific: title. */
  pdf_title: string | null;
  sha256: string;
  size_bytes: number;
  size_human: string;
  uploaded_at: string;
}

/** A short-lived presigned GET for downloading or previewing one object. */
export interface FileUrlResponse {
  /**
   * Presigned GET URL. Download URLs force an attachment disposition;
   * preview URLs are signed inline so a PDF renders in place.
   */
  url: string;
}

/**
 * One level of the bucket's folder tree (S3 common prefixes) for the File
 * Browser.
 */
export interface FolderList {
  /** Full child prefixes, each ending in '/'. */
  folders: string[];
  /** The prefix actually listed, after ALLOWED_KEY_PREFIX scoping. */
  prefix: string;
}

export interface HTTPValidationError {
  detail?: ValidationError[];
}

/**
 * Liveness plus B2 reachability. The route answers HTTP 200 even when B2
 * is unreachable, so a caller must read `b2_connected` rather than
 * trusting the status code.
 */
export interface HealthStatus {
  /** True when the bucket answered a cheap head request. */
  b2_connected: boolean;
  /** "healthy" when B2 answered, else "degraded". */
  status: string;
}

/** One RLDS step read by position through StreamingDataset random access. */
export interface ItemView {
  action: number[];
  cameras: CameraView[];
  checksum_ok: boolean;
  chunk_filename: string | null;
  episode: string;
  /**
   * The stored step manifest index, which can differ from packing
   * position.
   */
  index: number;
  instruction: string;
  license_url: string;
  manifest_sha256: string;
  packed_uri: string | null;
  /**
   * The requested LitData position (0 to item_count - 1), in packing
   * order.
   */
  position: number;
  raw_uri: string | null;
  record: number;
  /** Aggregate SHA-256 recomputed from packed metadata and camera bytes. */
  sha256: string;
  shard: string;
  source_url: string;
  state: number[];
  step: number;
}

/**
 * A job in the single worker's queue, named for the UI (links to
 * /datasets/<id> or /runs/<id>).
 */
export interface JobRef {
  id: string;
  kind: string;
  /** e.g. 'train run on fleet v1' or 'pack fleet v2'. */
  label: string;
}

/** Progress of the background job that last touched a dataset or run. */
export interface JobStatus {
  error: StorageAccessDeniedDetail | null;
  message: string | null;
  /** 0..1 fraction of the current job. */
  progress: number;
  /**
   * Queued jobs only: jobs ahead of this one in the single worker (running
   * one included).
   */
  queue_position: number | null;
  state: string;
  /** Human-readable current step, e.g. 'uploading raw files'. */
  step: string;
  updated_at: string;
  /** Queued jobs only: the job the worker is running now. */
  waiting_behind: JobRef | null;
}

export interface LossPoint {
  loss: number;
  step: number;
}

export interface PresignedUrl {
  expires_in: number;
  url: string;
}

export interface RawFile {
  key: string;
  last_modified: string;
  relative_path: string;
  size_bytes: number;
}

export interface RawFileList {
  items: RawFile[];
  next_cursor: string | null;
}

/** One side of the read comparison, measured on this run. */
export interface ReadSide {
  bytes: number;
  checksum_mismatches: number | null;
  items: number;
  items_per_second: number;
  method: string;
  request_count_method: string;
  requests: number;
  seconds: number;
  /** SHA-256 of the binary item digests in stored item-index order. */
  sha256: string | null;
}

/** Start a training or benchmark run against one dataset version. */
export interface RunCreate {
  batch_size?: number;
  benchmark_items?: string;
  dataset_id: string;
  full_epoch?: boolean;
  kind?: string;
  max_steps?: number;
  num_workers?: number;
  per_object_concurrency?: number;
  version: number;
}

export interface RunList {
  items: RunSummary[];
}

/** `reports/<run-id>/report.json` plus live status and the loss curve. */
export interface RunReport {
  baseline_gripper_accuracy: number | null;
  baseline_mse: number | null;
  baseline_mse_by_dimension: number[] | null;
  checkpoint_key: string | null;
  chunk_count: number | null;
  config: Record<string, number | boolean | string>;
  created_at: string;
  dataset_id: string;
  device: string | null;
  epoch_read_seconds: number | null;
  exactly_once: ExactlyOnce | null;
  excluded_no_primary_view: number | null;
  gpu_utilization: number | null;
  held_out_gripper_accuracy: number | null;
  held_out_mse: number | null;
  held_out_mse_by_dimension: number[] | null;
  host: string;
  inputs: string[] | null;
  item_count: number | null;
  items_per_second: number | null;
  kind: string;
  litdata_version: string | null;
  loss: LossPoint[];
  loss_first: number | null;
  loss_last: number | null;
  packed: ReadSide | null;
  per_object: ReadSide | null;
  report_key: string;
  run_id: string;
  selected_epoch: number | null;
  split_counts: TrainingSplits | null;
  status: JobStatus;
  steps: number | null;
  target: string | null;
  task: string | null;
  torch_version: string | null;
  train_loss_curve: EpochLoss[];
  training_epoch_seconds: number | null;
  validation_loss_curve: EpochLoss[];
  version: number;
}

export interface RunSummary {
  created_at: string;
  dataset_id: string;
  device: string | null;
  final_loss: number | null;
  host: string;
  items_per_second: number | null;
  kind: string;
  run_id: string;
  status: JobStatus;
  version: number;
}

export interface SplitSize {
  eligible_steps: number;
  episodes: number;
}

export interface StorageAccessDeniedDetail {
  code: string;
  message: string;
  prefix: string;
  /** Items selected before storage refused the operation. */
  selected_count: number;
}

export interface StorageAccessDeniedResponse {
  detail: StorageAccessDeniedDetail;
}

export interface TrainingSplits {
  fit: SplitSize;
  held_out: SplitSize;
  validation: SplitSize;
}

/** Aggregate bucket figures behind the dashboard stat cards. */
export interface UploadStats {
  total_downloads: number;
  total_files: number;
  total_size_bytes: number;
  total_size_human: string;
  uploads_today: number;
}

export interface ValidationError {
  ctx?: Record<string, unknown>;
  input?: unknown;
  loc: (string | number)[];
  msg: string;
  type: string;
}

/** Re-pack the dataset's raw files into a new LitData version. */
export interface VersionCreate {
  chunk_bytes?: string;
  optimize_workers?: number;
}
