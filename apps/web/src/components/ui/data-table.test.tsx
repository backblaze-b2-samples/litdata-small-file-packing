// @vitest-environment jsdom

import { act } from "react";
import { createRoot } from "react-dom/client";
import { expect, it, vi } from "vitest";

import { DataTable } from "./data-table";

it("sorts all rows before paginating at the supplied page size", async () => {
  const container = document.createElement("div");
  const root = createRoot(container);
  const data = [{ name: "charlie" }, { name: "bravo" }, { name: "alpha" }];
  const visibleNames = () =>
    Array.from(container.querySelectorAll("tbody td"), (cell) => cell.textContent);
  const button = (label: string) => {
    const match = Array.from(container.querySelectorAll("button")).find(
      (element) => element.textContent === label,
    );
    if (!match) throw new Error(`Button not found: ${label}`);
    return match;
  };

  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  try {
    await act(() => {
      root.render(
        <DataTable
          columns={[{ accessorKey: "name", header: "Filename" }]}
          data={data}
          pageSize={2}
        />,
      );
    });
    expect(visibleNames()).toEqual(["charlie", "bravo"]);
    expect(button("Previous").disabled).toBe(true);
    expect(button("Next").disabled).toBe(false);

    await act(() => button("Filename").click());
    expect(visibleNames()).toEqual(["alpha", "bravo"]);

    await act(() => button("Next").click());
    expect(visibleNames()).toEqual(["charlie"]);
    expect(button("Next").disabled).toBe(true);
    expect(button("Previous").disabled).toBe(false);

    await act(() => button("Previous").click());
    expect(visibleNames()).toEqual(["alpha", "bravo"]);
  } finally {
    await act(() => root.unmount());
    vi.unstubAllGlobals();
  }
});
