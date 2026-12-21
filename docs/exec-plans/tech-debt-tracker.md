<!-- last_verified: 2026-11-28 -->
# Tech Debt Tracker

Known tech debt items. Agents update this when they discover or create tech debt.

## Open

| Description | Impact | Proposed Resolution | Priority |
|---|---|---|---|
| LitData transport switch and SIGINT shim reach into private LitData globals (`downloader._OBSTORE_AVAILABLE`, `data_processor.signal`) | A LitData upgrade can rename them; the obstore switch failing would silently drop the custom user agent | Pinned in the lock; `tests/test_litdata_storage.py` fails if either stops working. Replace with a public LitData option once one exists (upstream issue candidate) | Medium |
| Jobs are in-process and not resumable | A restart mid-job leaves `status.json` at `running`; the dataset or run must be deleted and recreated, and only one API replica can run | Persist a job queue (or move jobs to a worker service) and mark orphaned `running` statuses `failed` at startup | Medium |
| Packed request count is derived from the files in LitData's cache, not counted on the wire | The per-object side is exact, the packed side assumes boto3 `download_file` defaults (1 HEAD + 1 GET per 8 MiB part) | Count LitData requests exactly with a botocore hook installed in every DataLoader worker (aggregate through a file or queue) | Low |
| The run panel cannot show the detected device before a run | The panel says how the device is picked and which device the last run used, but there is no endpoint that reports CUDA/MPS/CPU up front | Add a small `/runtime` (device, LitData and torch versions) route if users need it before starting a run | Low |
| Download counter & `/metrics` not durable across restart/replicas | Counter resets on redeploy (ephemeral FS); both fragment across replicas | Back the counter with a shared store (Redis/DB); label/aggregate metrics per instance. Relocated to `repo/counter.py` and documented in RELIABILITY.md | Medium |
| `GET /files-by-key/detail` re-downloads the whole object to recompute metadata | Rich metadata for stored files costs a full download + in-memory hash per preview; large objects are slow/expensive and buffer in API memory | Persist `FileMetadataDetail` at upload (S3 user-metadata, mind the ~2KB cap, or a sidecar/object store) and serve it without re-downloading; add a size ceiling above which detail is skipped | Medium |
| Audio/Video metadata fields declared but never extracted | `duration_seconds`/`codec`/`bitrate` always null; real extraction needs a system dependency (ffmpeg/ffprobe or libmediainfo), not a pip-only lib | Add an audio/video extractor in `service/metadata.py`, or drop the fields from `FileMetadataDetail` | Low |
| `get_upload_activity` re-materializes `FileMetadata` for every object just to bucket dates | Wasted O(n) CPU per `/files/stats/activity` (scan is cached; materialization is not) | Aggregate from raw listing dicts like `get_upload_stats` does | Low |
| Frontend has no component/render tests; e2e only checks routing and the create dialog | UI states (loading/error/empty) and the create -> pack -> inspect journey are verified only by the live API test | Add jsdom + @testing-library/react render tests; a fixture-driven datasets e2e against a stubbed API | Medium |
| No auth layer or placeholder | Every consumer designs auth from scratch; unclear where it plugs in | Add example middleware (API-key or JWT) + docs for the seam | Low |
| No `docker-compose.yaml` | Manual venv + dual-process startup slows first run | Add compose with `web` + `api` services and Dockerfiles | Low |
| No dedicated connection-status banner | Offline only surfaced reactively per failed query | Add a global connectivity banner (route + global error boundaries already exist) | Low |
| `e2e/**` and `playwright.config.ts` are excluded from `apps/web/tsconfig.json` | Neither `pnpm typecheck` nor `next build` typechecks the E2E specs, and `pnpm test:e2e` is not in CI - type errors there can sit undetected indefinitely | Add a dedicated `tsconfig.e2e.json` and typecheck it in `pnpm verify:web`, or drop the exclude | Low |
| No tests for the ~545 lines of enforcement logic in `scripts/check-agent-docs.mjs` + `scripts/agent-docs/*.mjs`, against AGENTS.md §4 ("tests for every behavior change") | Seven AGENTS.md §5 rules now name this script as their enforcer, and its own comments record six fixed false-greens (`env-ignore.mjs:6`, `:11`, `check-agent-docs.mjs:63`, `:127`, `:213`, plus folded `run: >` scalars in `workflow.mjs:22`) - the next regression is silent again | Decide the harness: no precedent exists for testing `scripts/` (`doctor.mjs`, `pick-port.mjs` are untested), so this needs a small `node:test` runner over fixture repos, wired into `pnpm verify` as its own gate | Medium |
| `scripts/agent-docs/workflow.mjs:17,128` - `RUN_KEY` matches `run:` at any indentation (including under `with:`), and `readBlockScalar` does not advance the loop index, so block content is re-scanned as top-level lines | Non-executing text can satisfy "CI runs X". Verified with the real `run: pnpm verify:web` step deleted: both a heredoc containing `run: pnpm verify:web` and a `with:` input named `run` pass at exit 0 / 74 checks. Medium only because plain deletion of the job *is* caught | Anchor `run:` to step-level indentation (a `-` list item under `steps:`) and return the consumed line count from `readBlockScalar` so the loop skips past it | Medium |
| `scripts/agent-docs/env-ignore.mjs:36` - `isRepoIgnoreSource` validates the path *shape*, not that the `.gitignore` is tracked, while every message says "repo-tracked" | Verified both directions with an untracked `services/api/.gitignore` containing `.env.*`: false failure (`services/api/.env.example remains trackable - actual ignored`), and, with the root env section deleted, a false pass that is green locally and broken in a fresh clone | Confirm the matching source with `git ls-files --error-unmatch <source>`, or drop "repo-tracked" from the wording | Medium |
| `scripts/agent-docs/workflow.mjs:173` (`checkGateClaims`) - the package.json and CI-claims assertions are presence-only, so a neutered gate still satisfies them | A job disabled with `if: false` still satisfies "declares job X" / "runs X", and `"verify": "pnpm check:agent-docs && pnpm verify:api \|\| true && pnpm verify:web"` still satisfies every composition assertion - both verified at exit 0 / 74 checks. Needs deliberate neutering rather than deletion | Reject `if: false` (and equivalent always-false conditions) on the asserted jobs, and reject short-circuit operators (`\|\|`, `;`, `& `) inside the verify chains | Medium |
| `.github/workflows/ci.yml:4-5` - the header comment holds the only verbatim copy of the verify chain, and `scripts/agent-docs/workflow.mjs` strips comments before parsing by design | `docs/verification.md` makes `package.json` the single source of truth for the literal chain, so this last hand-maintained copy is permanently invisible to the guard and has already needed a hand edit once | Drop the `=` expansion from the comment and point at `package.json` instead | Low |
| The API contract check covers routes only; request/response *shapes* and the hand-written mirrors of the Pydantic models in `packages/shared/src/types.ts` are still hand-synced | Renaming or retyping a response field passes every gate - `docs/api/openapi.json` updates, the route set is unchanged, and the frontend keeps reading the old field as `undefined`. This is the half of "`api-client.ts` hand-synced to FastAPI" that the contract workflow did not close | Generate the shared TS types from `docs/api/openapi.json` (`openapi-typescript` emits types only, no client), or assert the schema of each client-consumed operation against `packages/shared` | Medium |

## Resolved

| Description | Resolution |
|---|---|
| `GET /files` showed only the newest 100 objects, so older keys were unreachable from `/files` | `GET /folders?prefix=` lists one folder level (S3 `Delimiter="/"`, scoped to `ALLOWED_KEY_PREFIX`); the File Browser's folder bar opens any prefix and re-runs the newest-100 list there |
| `api-client.ts` hand-synced to FastAPI (route drift only) | Added deterministic OpenAPI workflow: `docs/api/openapi.json`, `pnpm contract:export`, `pnpm contract:check`, backend freshness coverage in `test_openapi_contract.py`, and frontend route drift coverage in `api-contract.test.ts`. Full codegen remains a future option only if this lightweight check proves insufficient. **Payload/type drift is not covered** - see the open row on `packages/shared/src/types.ts` |
| Byte-exact OpenAPI comparison against floating Python dependencies | Added `services/api/requirements.lock`, a complete Python 3.12 resolution installed by setup and CI. Intentional dependency refreshes now update the lock and `docs/api/openapi.json` together, so routine verification does not absorb upstream schema churn. |
| Rich metadata (checksums/EXIF/PDF) unavailable for already-stored files | `GET /files-by-key/detail` recomputes `FileMetadataDetail` on demand from the object bytes; `FileMetadataPanel` mounted in the Files preview dialog behind a lazy "Detailed metadata" disclosure |
| Blocking boto3 in `async def` handlers froze the single event loop | B2 handlers are sync `def` (Starlette threadpool); upload offloads via `run_in_threadpool` |
| Full-bucket scan on every list/stats/activity request, uncached | Short-TTL cache in `repo/b2_client._list_all_objects`, invalidated on upload/delete |
| No CI - quality gates ran only when a human remembered | `.github/workflows/ci.yml` runs all three `pnpm verify` gates - `check:agent-docs`, `verify:api`, `verify:web` - as parallel jobs on PR and push to `main` |
| README called AGENTS.md a "~100 line" entry point and concurrent `pnpm verify` shared Next.js's build lock | Replaced the stale size claims with bounded wording; the workflow supports one verification per worktree, documents the narrow `.next/lock` recovery, pre-commit use, timing, and separate E2E prerequisites |
| SVG stored-XSS; declared MIME trusted; unused `python-magic` dep | Dropped SVG from allow-list; added magic-byte signature check; removed dead `python-magic` |
| No rate limiting → DoS + B2 cost amplification | Per-IP fixed-window limiter (`runtime/ratelimit.py`), read/write budgets |
| Counter persistence lived in the service layer (layering violation) | Moved file I/O to `repo/counter.py` behind `get/increment_download_count` |
| CORS `allow_credentials=True` with no auth + regex escape hatch | Default `allow_credentials=False`; empty origins filtered |
| No security headers on API responses | `X-Content-Type-Options: nosniff` + `Referrer-Policy: no-referrer` on every response |
| Key-addressed ops could target any bucket object | Opt-in `ALLOWED_KEY_PREFIX` confinement (off by default, preserves arbitrary-key routes) |
| Redundant triple-scan + double sort per dashboard mount | TTL cache + single-flight collapse the concurrent empty-prefix scans; dropped the repo-layer sort so `get_files` owns newest-first ordering once |
| Unguarded `int(content-length)`; public `/docs`; uncached `/health` B2 call | Content-Length parse guarded; `ENABLE_DOCS` toggle; connectivity cached ~5s |
| Upload validation sad-paths (413/415) + sanitizer untested | `tests/test_upload_validation.py` covers the rejection matrix, signature, `uploads_total` |
| FastAPI `/docs` & `/redoc` undocumented | Documented in README; `ENABLE_DOCS` toggle added |
| `NEXT_PUBLIC_API_URL` missing from `.env.example` | Added with guidance |
| `get_upload_stats()` / `list_files()` object listing capped at 1000 | Shared `_list_all_objects()` paginator follows `ContinuationToken` |
| `datetime.utcnow()` deprecated in Python 3.12+ | Replaced with `datetime.now(UTC)` |
| S3 client recreated on every API call | Cached module-level singleton via `lru_cache` |
| `record_upload()` never called | Called from `runtime/upload.py` after upload |
| Metrics counters not thread-safe | Guarded by `threading.Lock` |
| `_humanize_bytes` duplicated in Python | Extracted to `app/types/formatting.py` |
| `humanizeBytes` / `formatDate` duplicated in TypeScript | Extracted to `lib/utils.ts` (tested) |
| Custom `FileNotFoundError` shadowed the built-in | Renamed to `FileNotFoundServiceError` |
| Dropzone accepted any file type client-side | `accept` allow-list mirroring backend `ALLOWED_TYPES` (tested for drift) |
| No test harness for feature specs | pytest suite across upload, files, activity, errors, validation, rate limit, pagination |

## UI and workflow observations
- Dashboard / - stat cards, latest loss and recent runs sit on "Loading ..." for a long time (/ ~20 s fully loaded after a job clears the listing cache) → first screen looks half-empty (.local/verify/A-r3/01-dashboard-first-visit.png)
- /runs/[id] finished - header offers only "Delete run"; the "Dataset: ... v1" link is styled as plain text → no visible forward or back step after the last stage (.local/verify/A-r3/24-run-page-done-wayfinding.png)
- dataset page - pack, train and benchmark need manual hand-offs and the default 200-step train runs several minutes with no time estimate → long unexplained wait (.local/verify/A-r3/13-train-midwait-135s.png)
- Run form default - batch 64 / DataLoader workers 2 on macOS MPS ran ~45 items/s (299 s for 200 steps) vs ~28 s with workers 0, while the form says "0 is the safe macOS fallback" → default path is ~10x slower than needed (.local/verify/B-r3/19-train-done.png)
- "Pack a new version" dialog - only a disabled "Queuing..." button for 3-9+ s while the page still reads the previous "vN ready" → no spinner or stage text during the POST (.local/verify/B-r3/29-v3-after-click-3s.png)
- /files - "Still loading files..." >20 s on the default view and folder views still scan the bucket (litdata/raw/ lists ~43k objects) → slow browsing on a bucket with history (.local/verify/B-r3/28-files-nav-failed.png)
- Run page (queued) - header "LitData ?, PyTorch ?" and Device "N/A" vs "n/a" on other tiles → placeholder text on a queued run (.local/verify/B-r3/15-bench-queued.png)
- Run page loss chart - y-axis tick 0.35 renders as ").35" → clipped axis label (.local/verify/B-r3/14-train-midwait.png)
- Benchmark report - "Packed vs per-object reads" bar axis has no unit (seconds) → unlabeled axis (.local/verify/C-r2/15-bench-report.png)
- Finished train run - "Exactly-once not checked" keeps a dashed progress icon; "Training epoch" label reads like total run time → misleading report labels (.local/verify/A-r3/14-train-done.png)
- Every job progress bar - role=progressbar without aria-valuenow (shadcn Progress wrapper does not pass value) → percentage not exposed to assistive tech (.local/verify/B-r2/21-long-train-midwait.png)
- Dataset overview - "v1 ready: 1 chunks" → pluralization (.local/verify/C-r2/27-packB-done.png)
- New dataset dialog - size helper reads "2,000 items = 6,000 small files..." while 500 items is selected → stale helper text (.local/verify/A-r1/05-dialog-filled.png)
- Dataset page Danger zone - wrapped line starts with ", every run report of this dataset..." → stray leading comma (.local/verify/A-r1/12-run-start-no-picks.png)
- Dataset page after pack - train and benchmark are one click away via "Next step" but not auto-chained (.local/verify/A-r2/08-dataset-packed.png)

### Additional observations

- Dataset page after pack - "Next step: Train on v1 / Benchmark v1", nothing auto-starts → train and benchmark need Next step + "Start run" each (.local/verify/A-rv3/06-pack-done.png)
- Run progress (pack/train/benchmark) - bar has no role="progressbar"/aria-valuenow; train and benchmark show no bar, only stage text → progress not exposed to assistive tech or automation (.local/verify/B-rv3/a01-pack-midwait.png)
- Not-found dataset/run pages - "Not found … not found" with only "Retry"; missing run still shows "Delete run" → add Back to Datasets/Runs, drop Retry/Delete on 404 (.local/verify/A-rv3/15-missing-dataset.png)
- Finished run report - only "Delete run" / "Download checkpoint.pt"; dataset name looks like plain text → no signposted way back or "benchmark next" (.local/verify/A-rv3/10-train-report.png)
- Dataset Overview - "v1 ready: 1 chunks" → singular for one chunk (.local/verify/C-rv3/b03-packB-done.png)
- Train tab device hint - "The last run on this dataset used CPU" while Device shows MPS → hint counts benchmark runs; scope it to train runs (.local/verify/C-rv0/c04-device-hint-train-tab.png)
- Benchmark run detail - Device "N/A" and Throughput "n/a" mid-run though device is known → show device early, unify spelling (.local/verify/C-rv2/a11-benchA-midwait.png)
- Benchmark chart - x axis 0–80 with no unit → label seconds (.local/verify/C-rv2/b12-benchB-terminal-noreload.png)
- Benchmark progress - "cold packed epoch through LitData: 0%" ~7 s then jumps to 100% → report intermediate progress (.local/verify/B-rv3/bench-01-midwait.png)
- Train/benchmark wrap-up - "stopping the DataLoader workers" ~9 s static → borderline dwell, consider faster worker shutdown (.local/verify/B-rv3/train-09-terminal-no-reload.png)
- Loss chart - y tick "0.35" clipped to ")35" → widen left margin (.local/verify/B-rv3/train-09-terminal-no-reload.png)
- Train progress - step text/bar update only every 10 steps (up to ~25 s static) → finer updates (.local/verify/B-rv1/b02-train-midwait.png)
- Item inspector - "Read item" ~2.5 s with skeleton only → add "Reading item…" text (.local/verify/A-rv1/06-item-read.png)
- Dashboard first load - cards "Still loading…" several seconds on a shared bucket → faster summary or cached first paint (.local/verify/A-rv3/01-dashboard.png)
- Dashboard Recent runs - table clipped at 1440 px (Device, Throughput, Final loss, Started cut) without scroll cue (.local/verify/A-rv0/23-dashboard-loaded.png)
- Breadcrumb - title-cases IDs ("Lens Arv0 Fleet 215636") unlike the literal IDs in headings (.local/verify/A-rv0/08-dataset-packed.png)
- Datasets list during a running job - "Loading datasets…" still at 2 s (1.6 s idle) (.local/verify/B-rv0/b16-during-train-datasets.png)
- Failed create - after a transient B2 put_object InternalError the Overview showed "Failed / create failed" but the Versions table kept v1 "Running" and offered no retry → mark the version failed and offer retry (.local/verify/A-rv3/A-rv3.attempt1.log)

## 2026-12-21: verify

- friction (unresolved after 3 rounds): Datasets list (empty) - "Loading datasets…" then "Still loading datasets…" for about 7.7 s on every load → the first screen looks stalled before the empty state and New dataset feel usable (.local/verify/A/r3-21-datasets-loading.png)
- friction (unresolved after 3 rounds): New dataset dialog - Name holds only the placeholder "bridge-rlds"; an empty submit shows "Name must be at least 2 characters" → creating with defaults still needs a typed name (.local/verify/A/r3-24-create-dialog-settled.png)
- friction (unresolved after 3 rounds): Import upload stage - bar moves about 45% to 60% across the whole upload while the counter goes from a few hundred to 17,224 objects, then jumps to 95% → the bar under-reports the longest stage; only the counter shows live progress (.local/verify/B/r3-09-wait-01.png)
- friction (unresolved after 3 rounds): Benchmark run - "cold packed epoch through LitData: 0%" with the bar at 20% for about 25 s → the headline stage of the comparison shows no live progress (.local/verify/B/r3-14-bench-running.png)
- friction (unresolved after 3 rounds): Delete dataset dialog - "Deleting this dataset's objects from B2…" unchanged for about 30 s with no count or bar → a long wait with nothing advancing (.local/verify/B/r3-21-delete-in-flight.png)
- friction (unresolved after 3 rounds): Files tree - v1 labelled "10 files" and optimized "94 files" under "Showing the 100 most recent" while Versions lists 19 chunks for v1 → per-folder counts read as totals (.local/verify/C/r3-23c-files-before-delete.png)
- Run panel - after Next step, Start run lands flush with the bottom edge of a 900 px viewport → land the panel higher (.local/verify/A/r3-17b-next-step-train.png)
- Empty states and dashboard copy - "generate small sensor files" / "generate raw sensor files" → the app imports BridgeData V2 RLDS shards; say so (.local/verify/A/r3-22-datasets-empty-settled.png)
- Files page - "17,336 objects in this bucket" and "This bucket is empty" while only the app prefix is listed → scope the wording to the prefix (.local/verify/C/r3-27-files-after-delete.png)
- Item inspector - tall blank card until "Read item" is clicked → auto-read position 0 or show an intentional empty state (.local/verify/A/r3-07-dataset-ready.png)
- Danger zone - the code path sits on its own line so the next line starts with a comma → keep the sentence together (.local/verify/B/r3-07b-danger-zone-midimport.png)
- Throughput unit - "samples/s" on the Runs list, dataset runs table and Dashboard, "items/s" on the run report → one unit name (.local/verify/C/r3-14-runs-list.png)
- Runs list - "Final loss 0.562" (last step) has no matching number on the saved report, which lists epoch losses → label it last-step loss or show it on the report (.local/verify/C/r3-14-runs-list.png)
- Run report - report.json path shown with the full root prefix while the checkpoint path is run-relative → show both the same way (.local/verify/C/r2-15-train-report-saved.png)
- Dashboard - "Stored under sample root 0 B" right after repacks, correct only on a later visit → refresh the storage total when versions change (.local/verify/C/r2-22-dashboard-after-repack.png)
- Dataset page - version picker on v2 while the Overview reads "v3 ready" and offers Train on v3 → two version labels on one screen (.local/verify/C/r2-20-explorer-v2.png)
- Datasets list - Source "Bridgedata" vs "BridgeData V2" on the Overview → one display name (.local/verify/C/r2-23b-datasets-list-loaded.png)
- Benchmark table - packed reads move 289.3 MB for 2,000 items vs 98.0 MB per file → explain that whole chunks are read (.local/verify/C/11-bench-table.png)
- Chunk explorer - Positions "0 to 1471" while Items shows "1,472" → thousands separators (.local/verify/C/19-versions-table.png)
- Global footer - unlabelled red dot beside "Built on Backblaze B2" reads as a status indicator (.local/verify/A/r2-18-footer-dot.png)
- After delete - one console 404 as the deleted dataset is refetched → cancel the dataset query on delete (.local/verify/B/r3-22-after-delete.png)
