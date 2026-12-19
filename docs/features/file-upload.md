<!-- last_verified: 2026-11-28 -->
# Feature: File Upload (not part of this sample)

This sample removed the starter kit's browser upload (`/upload`, `POST /upload/presign`,
`POST /upload/verify`). The dataset importer downloads verified BridgeData V2 RLDS train shards.

This page stays only because the kit-owned Vercel runbook
([infra/vercel/README.md](../../infra/vercel/README.md)) links to it. Vercel is not a
deployment target for this sample (see [ARCHITECTURE.md](../../ARCHITECTURE.md#deployment)).

Where data comes from instead:
- [Datasets](datasets.md): import the default BridgeData V2 RLDS shards and pack it
- [File Browser](file-browser.md): browse, preview, download and delete any object in the bucket
