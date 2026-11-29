/**
 * Run-form defaults the user chose on the Settings page, kept in this
 * browser's localStorage (the app has no account system).
 *
 * Only values the user actually saved are returned. A field never saved
 * stays unset, so the run form shows the guidance hint instead of silently
 * pre-filling a value nobody picked.
 */

import { APP_SLUG } from "@/lib/app-config";
import { BATCH_SIZES, BENCHMARK_ITEMS, CONCURRENCY, MAX_STEPS, NUM_WORKERS } from "@/lib/form-options";

export interface RunDefaults {
  batch_size?: number;
  num_workers?: number;
  max_steps?: number;
  per_object_concurrency?: number;
  benchmark_items?: string;
}

export const RUN_DEFAULTS_STORAGE_KEY = `${APP_SLUG}-run-defaults`;

const ALLOWED: Record<keyof RunDefaults, readonly (string | number)[]> = {
  batch_size: BATCH_SIZES.map((c) => c.value),
  num_workers: NUM_WORKERS.map((c) => c.value),
  max_steps: MAX_STEPS.map((c) => c.value),
  per_object_concurrency: CONCURRENCY.map((c) => c.value),
  benchmark_items: BENCHMARK_ITEMS.map((c) => c.value),
};

/** Read saved defaults, dropping anything missing, corrupt or no longer offered. SSR-safe. */
export function loadRunDefaults(): RunDefaults {
  if (typeof window === "undefined") return {};
  let stored: unknown;
  try {
    const raw = window.localStorage.getItem(RUN_DEFAULTS_STORAGE_KEY);
    if (!raw) return {};
    stored = JSON.parse(raw);
  } catch {
    return {};
  }
  if (typeof stored !== "object" || stored === null) return {};
  const out: Record<string, string | number> = {};
  for (const [key, allowed] of Object.entries(ALLOWED)) {
    const value = (stored as Record<string, unknown>)[key];
    if ((typeof value === "string" || typeof value === "number") && allowed.includes(value)) {
      out[key] = value;
    }
  }
  return out as RunDefaults;
}

/** Persist defaults. Returns false when storage is unavailable, so callers never claim a save that failed. */
export function saveRunDefaults(values: RunDefaults): boolean {
  if (typeof window === "undefined") return false;
  try {
    window.localStorage.setItem(RUN_DEFAULTS_STORAGE_KEY, JSON.stringify(values));
    return true;
  } catch {
    return false;
  }
}
