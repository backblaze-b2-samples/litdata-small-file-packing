<!-- last_verified: 2026-11-28 -->
# Reliability

Reliability expectations and practices for this project.

## Health Checks

- `GET /health` verifies B2 connectivity and returns `healthy` or `degraded`
- Health endpoint is always available, even when B2 is down
- The B2 client bounds connection attempts to 5 seconds, socket reads to 30
  seconds, and standard retries to 3 total attempts. Normal tests mock this
  boundary and deny network access; real connectivity is opt-in through
  `RUN_LIVE_B2_TESTS=1 pnpm test:live:b2`.

## Error Handling

- HTTP handlers return structured error responses with appropriate status codes
- External service failures (B2) are caught and surfaced as 500/503 responses
- No unhandled exceptions leak stack traces to clients
- Uncaught exceptions are converted to a typed JSON 500 (`{"detail": "Internal server error"}`, modeled by `app.types.ErrorResponse`) by the catch-all in `timing_middleware`
- **Error responses carry CORS headers.** `CORSMiddleware` is registered LAST in `main.py` so it is the outermost middleware and wraps every response — including uncaught-exception 500s produced by the inner catch-all. This is intentional and load-bearing: if a 500 shipped without `Access-Control-Allow-Origin`, the browser would block it and the frontend would surface only an opaque "network error", hiding the real server bug. Regression-guarded by `tests/test_error_handling.py::test_unhandled_exception_500_carries_cors_headers`.

## Logging

- Structured JSON logging via Python stdlib
- Every request gets a `request_id` for tracing
- Log levels: ERROR for failures, WARNING for degraded state, INFO for requests

## Observability

- Request timing middleware logs duration for every request
- `/metrics` endpoint exposes basic Prometheus-format request counters
- Every long job writes progress to `status.json` (dataset or run prefix) and logs one line when it finishes or fails

## Background jobs and the single-process assumption

- Dataset creation (generate + upload + `optimize`), new versions, training and
  benchmarks run on **one in-process worker thread** (`service/jobs.py`), in
  the order they were queued. Two heavy jobs never overlap: two LitData or
  PyTorch jobs at once would compete for CPU, memory and the network and make
  every timing meaningless. A queued status reports its queue position and
  the running job (in memory only, never persisted), and a job's status turns
  `running` as soon as the worker picks it up.
- LitData `optimize` and `StreamingDataLoader` start their own processes with
  the `spawn` start method from that worker. A crash inside them fails the job
  (status `failed` with the message); the API keeps serving.
- Status is mirrored in memory for fast polling and persisted to B2. If the
  process restarts mid-job, the job does not resume: its `status.json` stays at
  the last `running` step. Delete the dataset or run (or the stale
  `status.json`) and start again. Delete and new-version are refused with 409
  while a status says queued or running.
- **Run the API as exactly one process and one replica** (local, or Railway
  with one replica). A second replica would not see the first one's in-memory
  status or job queue. Serverless platforms are unsupported for the API (see
  [ARCHITECTURE.md](../ARCHITECTURE.md#deployment)).

## LitData cache: cold and warm reads

- `StreamingDataLoader` epochs (training, benchmark) download whole chunks into
  a local cache before yielding items. Random access outside an epoch (the item
  inspector) does not: LitData 0.2.76 reads only that item's bytes with two
  ranged GETs and caches nothing.
  The cache lives under `LITDATA_CACHE_DIR` (default `.local/litdata-cache/` in
  the repo, gitignored), in one subdirectory per purpose: `inspect/`, `train/`,
  `bench/`, plus `staging/` for raw files waiting to be packed.
- Training and benchmark runs **clear their own subdirectory first**, so every
  reported epoch time is a cold read from B2. Every item inspector read goes
  to B2 (two ranged GETs), even for a chunk read before.
- Give the cache room for one version's chunks (about the size shown on the
  versions table). `staging/` is removed after each dataset is packed.
- A packed version is immutable: chunk tables and items are cached in process
  without expiry.

## Stateful Counters — durability caveats

The download counter and the `/metrics` counters are **in-process, per replica**. Consequences to plan for before scaling:

- **Download counter** (`app/repo/counter.py`) persists to a JSON file at `DOWNLOAD_COUNT_FILE` (default `.data/download_count.json`, resolved from the repo root: deliberately outside `services/api/`, which `uvicorn --reload` watches, so a download never writes into the dev reloader's watch tree). On an ephemeral filesystem (Railway without a mounted volume) it **resets to 0 on every redeploy**. With multiple replicas each keeps its own file/count. For durable, shared counts: mount a persistent volume or swap the adapter for Redis/DB.
- **`/metrics` counters** live in process memory and reset on restart. Behind a load balancer, each replica reports only its own slice — scrape with an instance label and aggregate, or push to a shared collector.

## Rate Limiting

- Per-IP fixed-window limiter (`app/runtime/ratelimit.py`); `RATE_LIMIT_PER_MINUTE` / `RATE_LIMIT_WRITE_PER_MINUTE` are the budgets. Rejected requests get `429` with a `Retry-After` header.
- Counters are in-process per replica; horizontal scaling needs a shared store (e.g. Redis) for a global limit.

## Graceful Degradation

- File listing returns empty list (not error) when B2 has no objects
- Metadata extraction failures in the bucket explorer return partial metadata with a warning
- A raw file that changed after its manifest line was written fails the version (sha256 mismatch) instead of packing different bytes
- Frontend shows skeleton states while loading, error states on failure — and, for the bucket-listing waits that can run for seconds, on-screen copy that escalates instead of silent skeletons (`lib/loading-progress.ts`)
- A full bucket listing (needed by both `/files` and `/files/stats`) is cached, warmed at startup, and served **stale-while-revalidate**: after the first scan, an expired entry is returned immediately while a background thread refreshes it, so a slow or failing B2 list never turns into a user-visible 8-20s wait. `LIST_CACHE_TTL_SECONDS` (default 300) bounds staleness for changes made outside this app; the app's own writes and deletes invalidate the cache outright. A failed background refresh keeps serving the previous snapshot and is logged
- `WARM_LIST_CACHE_ON_STARTUP=false` skips the startup scan (offline dev, or when startup must not touch B2)

## Deployment

- The API contracts check `/health`; it confirms process readiness, but the
  response is still HTTP 200 when B2 is degraded. Promotion therefore also
  requires `b2_connected: true` and an affected-flow smoke test.
- Railway uses a persistent service model, which fits the job worker. Size the
  API service for PyTorch (a few hundred MB of RSS on CPU) plus the LitData
  cache on its disk.
- See [infra/railway/README.md](../infra/railway/README.md) for the versioned
  configuration, approval, rollback, and cleanup procedure.
- Environment-specific configuration uses platform variables; no environment
  values are committed to the repository.
