// @vitest-environment jsdom

import { act } from "react";
import { createRoot } from "react-dom/client";
import type { Dataset } from "@litdata-small-file-packing/shared";
import { afterEach, expect, it, vi } from "vitest";

import { RunPanel } from "./run-panel";

vi.mock("next/navigation", () => ({ useRouter: () => ({ push: vi.fn() }) }));
vi.mock("@/lib/queries", () => ({
  useCreateRun: () => ({ mutate: vi.fn(), isPending: false }),
  useRunDevice: () => ({ data: { device: "cpu" }, isError: false }),
}));

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

it("brings itself and its Start run button into view when the Overview's next step asks for a run", async () => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
  const scrolled: Element[] = [];
  Element.prototype.scrollIntoView = vi.fn(function (this: Element) {
    scrolled.push(this);
  });
  const container = document.createElement("div");
  document.body.append(container);
  const root = createRoot(container);
  const dataset = { dataset_id: "bridge" } as Dataset;
  await act(() => root.render(<RunPanel dataset={dataset} version={1} lastDevice={null} request={null} />));
  expect(scrolled).toEqual([]);

  await act(() => root.render(
    <RunPanel dataset={dataset} version={1} lastDevice={null} request={{ kind: "train", at: 1 }} />,
  ));
  const panel = container.querySelector("#run-panel");
  const start = Array.from(container.querySelectorAll("button")).find((b) => b.textContent === "Start run");
  expect(scrolled[0]).toBe(panel);
  // Focus moves to the primary action, which the browser keeps in the viewport.
  expect(document.activeElement).toBe(start);
  await act(() => root.unmount());
  container.remove();
});

it("lands on the panel again when content above it finishes loading, until the user scrolls", async () => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  const layoutChanged: (() => void)[] = [];
  vi.stubGlobal("ResizeObserver", class {
    constructor(cb: () => void) { layoutChanged.push(cb); }
    observe() {} unobserve() {} disconnect() {}
  });
  const scrolled: Element[] = [];
  Element.prototype.scrollIntoView = vi.fn(function (this: Element) {
    scrolled.push(this);
  });
  const container = document.createElement("div");
  document.body.append(container);
  const root = createRoot(container);
  const dataset = { dataset_id: "bridge" } as Dataset;
  await act(() => root.render(
    <RunPanel dataset={dataset} version={1} lastDevice={null} request={{ kind: "benchmark", at: 1 }} />,
  ));
  const panel = container.querySelector("#run-panel");
  const landings = () => scrolled.filter((el) => el === panel).length;
  expect(landings()).toBe(1);

  // The chunk table above renders its rows and pushes the panel down.
  layoutChanged.forEach((cb) => cb());
  expect(landings()).toBe(2);

  // Once the user scrolls, the page is theirs again.
  window.dispatchEvent(new Event("wheel"));
  layoutChanged.forEach((cb) => cb());
  expect(landings()).toBe(2);
  await act(() => root.unmount());
  container.remove();
});
