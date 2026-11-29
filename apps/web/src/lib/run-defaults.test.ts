import { afterEach, describe, expect, it, vi } from "vitest";

import { loadRunDefaults, RUN_DEFAULTS_STORAGE_KEY, saveRunDefaults } from "./run-defaults";

function installStorage(): Record<string, string> {
  const store: Record<string, string> = {};
  vi.stubGlobal("window", {
    localStorage: {
      getItem: (k: string) => (k in store ? store[k] : null),
      setItem: (k: string, v: string) => {
        store[k] = v;
      },
    },
  });
  return store;
}

afterEach(() => vi.unstubAllGlobals());

describe("run defaults", () => {
  it("returns nothing when nothing was saved, so the form falls back to guidance", () => {
    installStorage();
    expect(loadRunDefaults()).toEqual({});
  });

  it("round-trips saved values", () => {
    installStorage();
    expect(saveRunDefaults({ batch_size: 128, benchmark_items: "all" })).toBe(true);
    expect(loadRunDefaults()).toEqual({ batch_size: 128, benchmark_items: "all" });
  });

  it("drops values the forms no longer offer and tolerates corrupt storage", () => {
    const store = installStorage();
    store[RUN_DEFAULTS_STORAGE_KEY] = JSON.stringify({ batch_size: 999, num_workers: 0 });
    expect(loadRunDefaults()).toEqual({ num_workers: 0 });
    store[RUN_DEFAULTS_STORAGE_KEY] = "{not json";
    expect(loadRunDefaults()).toEqual({});
  });
});
