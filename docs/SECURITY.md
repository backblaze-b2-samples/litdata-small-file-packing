<!-- last_verified: 2026-11-28 -->
# Security

Security principles and implementation for LitData Small File Packing.

## Trust Boundaries

- **Frontend -> API**: CORS-restricted to configured origins, scoped to `GET/POST/PATCH/DELETE/OPTIONS`. `allow_credentials` is `False` (no cookie/session auth today); enable it only alongside real auth and a tightened origin allowlist.
- **API and LitData workers -> B2**: Authenticated via `B2_APPLICATION_KEY_ID` + `B2_APPLICATION_KEY`, signature v4. LitData receives the credentials only through `repo/litdata_storage.py::storage_options()`; they are passed to its spawned workers in memory, never written to disk.
- The inspector, benchmark, and training open LitData through a shared guard. It bounds index reads to 32 MiB and checks the writer's field order, tree layout, chunk metadata and exact `bytes`, `int` and `str` serializer identifiers. The downloader requires that same read-only snapshot when workers open the index.
- **Client -> B2**: Presigned GETs only: downloads (10-min expiry, `Content-Disposition: attachment`), inline previews, and the checkpoint download (10-min expiry). The browser never writes to B2.

## Authentication & Multi-Tenancy

- **No auth by design.** The file, dataset and run APIs are unauthenticated and bucket-wide: any client that reaches the API can list, download and delete objects, create datasets (which write up to 150,000 small objects) and start CPU- or GPU-heavy runs. Acceptable for a single-tenant local demo; the rate limiter guards the open endpoints. Do not expose the API publicly without adding auth.
- **Adding auth to a clone does not close this automatically.** A login screen alone leaves an open, cross-user API. Require auth on every route and scope listings, reads and deletes to the caller's own prefixes. See the co-located notes in `runtime/files.py` and `service/files.py`.

## Scoped B2 application key

Everything the sample writes sits under one root prefix (`SAMPLE_ROOT_PREFIX`,
default `litdata/`): `raw/`, `optimized/` and `reports/`. Create the
application key restricted to the bucket **and** to the name prefix
`litdata/`, with read and write capabilities. A leaked key then cannot touch
anything else in the bucket. If you set `ALLOWED_KEY_PREFIX` for the bucket
explorer, the API refuses to start unless `SAMPLE_ROOT_PREFIX` sits inside it.

A prefix-scoped key cannot list the bucket root: B2 answers `AccessDenied`. Set
`ALLOWED_KEY_PREFIX=litdata/` with such a key, so the explorer (`/files`,
`/files/stats`) lists only under that prefix, in addition to confining key reads
and deletes. Without it those two routes fail.

The SDK adapters translate access denials before they reach dataset and job
responses. Public error details use the key prefix from the app's request.
Storage failure logs include the operation, a recognized error code, and the
same prefix. The app discards the provider's diagnostic message and metadata.

## Prefix-scoped deletes

- `repo/b2_bulk.py::delete_prefix` refuses an empty prefix, a prefix outside
  the sample root, and the sample root itself.
- Deleting a dataset removes exactly `optimized/<id>/`, each of its runs'
  `reports/<run-id>/`, its BridgeData prefix `raw/bridgedata/<id>/`, or for legacy synthetic datasets `raw/<id>-rNN/` for each of
  its own robots (trailing slash included, so a dataset named `fleet` never
  deletes `fleet-rover-r01/`). An adopted raw prefix (source `b2`) is never
  deleted.
- Deleting a run removes exactly `reports/<run-id>/`.
- Tested in `tests/test_datasets_api.py::test_delete_is_prefix_scoped`.

## Input validation

- Every finite form field is a `Literal` on the request model (item count,
  robots, sessions, chunk size, workers, batch size, steps, concurrency), so
  the API cannot be asked for an unbounded corpus or an arbitrary worker count.
- Dataset IDs are slugified names matching `^[a-z0-9][a-z0-9-]{0,48}[a-z0-9]$`;
  run IDs are server-generated. Both are checked before any key is built.
- BridgeData raw keys are derived from the dataset ID and validated shard, record, step and camera slot ordinals.
- Packing re-hashes every raw item against its manifest line and fails the
  version on a mismatch.
- Run reports record a hardware description (OS, architecture, CPU count),
  never the hostname or user name.

## Rate Limiting

- Per-IP fixed-window limiter (`app/runtime/ratelimit.py`), configurable via `RATE_LIMIT_PER_MINUTE` (reads) and `RATE_LIMIT_WRITE_PER_MINUTE` (every POST, PATCH and DELETE, plus downloads, previews and detail reads). Guards against DoS and Backblaze transaction/egress cost amplification on the unauthenticated endpoints.
- In-process, per replica. Horizontal scaling needs a shared store (e.g. Redis) — see [RELIABILITY.md](RELIABILITY.md).

## File Key Validation

- Empty keys rejected
- Path traversal patterns rejected (`../`, `%2e%2e`, backslashes, null bytes)
- Optional prefix confinement: set `ALLOWED_KEY_PREFIX` (e.g. `litdata/`) to restrict key-addressed reads/deletes and the explorer's listings when the bucket is shared with other workloads or the key is prefix-restricted. A missing trailing slash is added. Empty by default: the by-key routes otherwise accept arbitrary folder and reserved-word keys by design.

## Download Safety

- Presigned URLs force `Content-Disposition: attachment`
- Prevents inline rendering of stored content (XSS mitigation); the frame preview uses an inline-signed URL for PNGs only
- Checkpoints use PyTorch weights-only loading, and the sensor decoder disables pickle for NumPy arrays. Offline regression tests verify that neither loader executes pickle payloads.

## Response Hardening

- Baseline headers on every API response: `X-Content-Type-Options: nosniff` and `Referrer-Policy: no-referrer`
- Interactive API docs (`/docs`, `/redoc`, `/openapi.json`) are on by default but can be disabled with `ENABLE_DOCS=false` to hide the API surface in production

## CI Permissions

- `.github/workflows/ci.yml` sets `permissions: contents: read` at the workflow level, so `GITHUB_TOKEN` is read-only in every job. Without an explicit block the token inherits the repository default, which can be read/write — a compromised dependency or action could then push commits or edit issues.
- Widen per job, never at the top level: a job that must write (annotations, PR comments, releases) gets its own `permissions` block scoped to just that need.

## Secrets Management

- All secrets loaded via environment variables (pydantic-settings)
- Never committed to source control
- `.env.example` documents required variables without values

## Dependency and Secret Detection

- [`.github/dependabot.yml`](../.github/dependabot.yml) opens weekly update
  PRs for the root pnpm workspace and `services/api` Python dependencies. Review
  each dependency and lockfile change before merging.
- [`.pre-commit-config.yaml`](../.pre-commit-config.yaml) runs a pinned
  `detect-secrets` hook against staged changes. It is a lightweight local guard,
  not a reason to commit a secret baseline or scan findings. The generated pnpm
  lockfile is excluded because its integrity hashes are not credentials.
- GitHub secret scanning and push protection are provider-level settings. A
  repository or organization administrator should enable them when available;
  their state cannot be enforced by repository files. Do not represent those
  settings as enabled until an administrator confirms them.

## Deployment Configuration

The [Railway](../infra/railway/README.md) delivery contract is the canonical
location for production variable classification and environment access rules.
In particular, `B2_APPLICATION_KEY_ID` and `B2_APPLICATION_KEY` are secrets; the web
service's `NEXT_PUBLIC_API_URL` is intentionally public build-time
configuration and must never contain a credential. Keep production variables,
logs, and metrics restricted to authorized operators.

## Agent Security Rules

- Never commit `.env`, credentials, or API keys
- Never print them either — the canonical rule lives in
  [AGENTS.md §12 — Secret Handling](../AGENTS.md#12-secret-handling) (agents
  read AGENTS.md first); don't restate it here, it only drifts. The link is
  anchored and `pnpm check:agent-docs` verifies that it still resolves, so
  renumbering that section fails the build instead of silently dropping the
  reader at the top of the file
- The user request and trusted repository instructions are authoritative; see
  [AGENTS.md — Instruction Authority](../AGENTS.md#instruction-authority).
- Never weaken validation without explicit instruction
- Never bypass CORS, auth, or input sanitization
- Always validate at system boundaries
