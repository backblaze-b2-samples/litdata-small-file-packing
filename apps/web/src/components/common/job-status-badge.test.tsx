import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import type { JobStatus } from "@litdata-small-file-packing/shared";
import { expect, it } from "vitest";

import { JobStatusBadge } from "./job-status-badge";

it("exposes a running job's progress as a determinate value", () => {
  const status = { state: "running", step: "packing", progress: 0.43 } as JobStatus;
  const markup = renderToStaticMarkup(createElement(JobStatusBadge, { status, detailed: true }));
  const root = markup.match(/<div[^>]*role="progressbar"[^>]*>/)?.[0] ?? "";
  expect(root).toContain('aria-valuenow="43"');
  expect(root).toContain('aria-valuetext="43%"');
  expect(root).toContain('data-state="loading"');
});
