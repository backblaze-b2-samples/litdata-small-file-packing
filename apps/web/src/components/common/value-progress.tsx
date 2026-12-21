"use client";

import type { ComponentProps } from "react";

import { Progress } from "@/components/ui/progress";

/**
 * A determinate progress bar (0-100). The generated `Progress` keeps `value` for
 * the fill width and never hands it to the Radix root, so the root announced an
 * indeterminate bar with no `aria-valuenow`. The root spreads its own props last,
 * so passing the value attributes here restores them without editing `ui/`.
 */
export function ValueProgress({ value, ...props }: Omit<ComponentProps<typeof Progress>, "value"> & { value: number }) {
  const now = Math.min(100, Math.max(0, Math.round(value)));
  return (
    <Progress
      value={now}
      aria-valuenow={now}
      aria-valuetext={`${now}%`}
      data-state={now === 100 ? "complete" : "loading"}
      data-value={now}
      {...props}
    />
  );
}
