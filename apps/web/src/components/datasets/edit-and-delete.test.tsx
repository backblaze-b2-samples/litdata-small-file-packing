// @vitest-environment jsdom

import { act } from "react";
import { createRoot } from "react-dom/client";
import { QueryClient, QueryClientProvider, useMutation } from "@tanstack/react-query";
import type { Dataset } from "@litdata-small-file-packing/shared";
import { afterEach, expect, it, vi } from "vitest";

import { DatasetDangerZone } from "./edit-and-delete";

vi.mock("next/navigation", () => ({ useRouter: () => ({ push: vi.fn() }) }));
vi.mock("@/lib/queries", () => ({
  isActive: (status?: { state: string }) => status?.state === "queued" || status?.state === "running",
  useUpdateDataset: () => ({ mutate: vi.fn(), isPending: false }),
  // A delete that is still running on the API.
  useDeleteDataset: () => useMutation({ mutationFn: () => new Promise(() => {}) }),
}));

afterEach(() => vi.unstubAllGlobals());

function button(label: string): HTMLButtonElement {
  const match = Array.from(document.querySelectorAll("button")).find((b) => b.textContent?.trim() === label);
  if (!match) throw new Error(`Button not found: ${label}`);
  return match;
}

it("keeps the confirmation open with a visible deleting state until the delete settles", async () => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  const container = document.createElement("div");
  document.body.append(container);
  const root = createRoot(container);
  const dataset = { dataset_id: "bridge", name: "Bridge", source: "bridgedata", status: { state: "succeeded" } } as Dataset;
  await act(() => root.render(
    <QueryClientProvider client={new QueryClient()}><DatasetDangerZone dataset={dataset} /></QueryClientProvider>,
  ));
  await act(async () => button("Delete dataset").click());
  await act(async () => {
    button("Delete").click();
    await new Promise((resolve) => setTimeout(resolve, 0)); // let the mutation report pending
  });

  const dialog = document.querySelector('[role="alertdialog"]');
  expect(dialog).not.toBeNull();
  expect(dialog?.querySelector('[role="status"]')?.textContent).toMatch(/Deleting/);
  expect(button("Deleting...").disabled).toBe(true);
  await act(() => root.unmount());
  container.remove();
});

it("says why Delete dataset is disabled while an import runs, and when it becomes available", async () => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  const container = document.createElement("div");
  document.body.append(container);
  const root = createRoot(container);
  const dataset = { dataset_id: "bridge", name: "Bridge", source: "bridgedata", status: { state: "running" } } as Dataset;
  await act(() => root.render(
    <QueryClientProvider client={new QueryClient()}><DatasetDangerZone dataset={dataset} /></QueryClientProvider>,
  ));
  const remove = button("Delete dataset");
  expect(remove.disabled).toBe(true);
  const reason = document.getElementById(remove.getAttribute("aria-describedby") ?? "");
  expect(reason?.textContent).toMatch(/import or new version is queued or running/);
  expect(reason?.textContent).toMatch(/available as soon as that job finishes or fails/);
  await act(() => root.unmount());
  container.remove();
});
