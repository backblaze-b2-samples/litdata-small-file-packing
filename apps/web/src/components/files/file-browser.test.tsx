import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { expect, it, vi } from "vitest";

import { FileBrowser } from "./file-browser";

vi.mock("./file-preview", () => ({ FilePreview: () => null }));
const folders = vi.hoisted(() => ({ list: [] as string[], loading: false }));
vi.mock("@/lib/queries", () => ({
  // The newest-N list can still be the cached listing from before an import started.
  useFiles: () => ({ data: [], isLoading: false, isFetching: false, error: null, refetch: vi.fn() }),
  useFileStats: () => ({ data: undefined }),
  useDeleteFile: () => ({ mutate: vi.fn(), isPending: false }),
  useDownloadUrl: () => ({ mutate: vi.fn(), isPending: false }),
  useFolders: () => folders.loading
    ? { data: undefined, isLoading: true, error: null }
    : { data: { prefix: "", folders: folders.list }, isLoading: false, error: null },
}));

it("does not call the bucket empty while folder chips list objects under it", () => {
  folders.list = ["optimized/", "raw/"];
  const markup = renderToStaticMarkup(createElement(FileBrowser));
  expect(markup).toContain("optimized");
  expect(markup).not.toContain("This bucket is empty");
  expect(markup).not.toContain("Create a dataset");
  expect(markup).toContain("Open a folder above");
});

it("does not call the bucket empty while the folder listing is still loading", () => {
  folders.list = [];
  folders.loading = true;
  const markup = renderToStaticMarkup(createElement(FileBrowser));
  folders.loading = false;
  expect(markup).toContain("Loading folders");
  expect(markup).not.toContain("This bucket is empty");
  expect(markup).not.toContain("Create a dataset");
});

it("still shows the empty-bucket state when nothing is listed at all", () => {
  folders.list = [];
  const markup = renderToStaticMarkup(createElement(FileBrowser));
  expect(markup).toContain("This bucket is empty");
});
