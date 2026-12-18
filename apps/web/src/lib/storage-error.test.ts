// @vitest-environment jsdom

import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { expect, it, vi } from "vitest";

import { ApiError, createDataset } from "./api-client";
import { B2_SETUP_GUIDE_URL, StorageErrorDescription } from "./storage-error";

it("renders a 403 storage response with a fixed setup link and a literal prefix", async () => {
  const prefix = "litdata/raw/<img src=x>&/";
  const detail = {
    code: "storage_access_denied",
    message: `B2 access denied for prefix "${prefix}". See docs/setup-b2.md.`,
    prefix,
    selected_count: 500,
  };
  const fetch = vi.spyOn(globalThis, "fetch").mockResolvedValue(
    Response.json({ detail }, { status: 403 }),
  );
  let error: unknown;
  try {
    await createDataset({ name: "Access test", source: "bridgedata" });
  } catch (cause) {
    error = cause;
  } finally {
    fetch.mockRestore();
  }

  expect(error).toBeInstanceOf(ApiError);
  if (!(error instanceof ApiError)) throw new Error("Expected an API error");
  expect(error.status).toBe(403);
  expect(error.message).toBe(detail.message);
  expect(error.storageError).toEqual(detail);

  const markup = renderToStaticMarkup(createElement(StorageErrorDescription, {
    message: error.message,
    storageError: error.storageError,
  }));
  const container = new DOMParser().parseFromString(markup, "text/html");
  expect(container.querySelector("a")?.getAttribute("href")).toBe(B2_SETUP_GUIDE_URL);
  expect(B2_SETUP_GUIDE_URL).toBe(
    "https://github.com/backblaze-b2-samples/litdata-small-file-packing/blob/main/docs/setup-b2.md",
  );
  expect(container.body.textContent).toContain(prefix);
  expect(container.querySelector("img")).toBeNull();
});
