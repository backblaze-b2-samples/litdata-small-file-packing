<!-- last_verified: 2026-11-28 -->
# Feature: File Upload (not part of this sample)

This sample removed the starter kit's browser upload (`/upload`, `POST /upload/presign`,
`POST /upload/verify`). Sensor data arrives from the synthetic generator or from an
existing raw prefix in B2, so a browser drop zone would be a dead end in this workflow.

This page stays only because the kit-owned Vercel runbook
([infra/vercel/README.md](../../infra/vercel/README.md)) links to it. Vercel is not a
deployment target for this sample (see [ARCHITECTURE.md](../../ARCHITECTURE.md#deployment)).

Where data comes from instead:
- [Datasets](datasets.md): generate raw files or adopt an existing raw prefix, then pack them
- [File Browser](file-browser.md): browse, preview, download and delete any object in the bucket
