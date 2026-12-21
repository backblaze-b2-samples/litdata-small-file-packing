"use client";

import Link from "next/link";
import { Loader2 } from "lucide-react";
import type { JobStatus } from "@litdata-small-file-packing/shared";

import { Badge } from "@/components/ui/badge";
import { ValueProgress } from "@/components/common/value-progress";
import { queueNote } from "@/lib/job-queue";
import { StorageErrorDescription } from "@/lib/storage-error";

const VARIANT = {
  queued: "secondary",
  running: "default",
  succeeded: "outline",
  failed: "destructive",
} as const;

/** Compact state badge; `detailed` adds the current step, progress bar and failure message. */
export function JobStatusBadge({ status, detailed = false }: { status: JobStatus; detailed?: boolean }) {
  const active = status.state === "queued" || status.state === "running";
  const badge = (
    <Badge variant={VARIANT[status.state as keyof typeof VARIANT] ?? "secondary"} className="gap-1 capitalize">
      {active && <Loader2 aria-hidden className="h-3 w-3 animate-spin motion-reduce:animate-none" />}
      {status.state}
    </Badge>
  );
  if (!detailed) return badge;
  const queue = queueNote(status);
  return (
    <div className="space-y-2" aria-live="polite">
      <div className="flex flex-wrap items-center gap-2 text-sm">
        {badge}
        <span className="text-muted-foreground">{status.step}</span>
      </div>
      {queue && (
        <p className="text-sm text-muted-foreground">
          {queue.text}
          {queue.behind && (
            <>
              ; running now:{" "}
              <Link href={queue.behind.href} className="underline underline-offset-4 hover:text-foreground">
                {queue.behind.label}
              </Link>
            </>
          )}
          .
        </p>
      )}
      {active && <ValueProgress value={Math.round(status.progress * 100)} aria-label="Job progress" />}
      {status.state === "failed" && status.message && (
        <p className="text-sm text-destructive break-words">
          <StorageErrorDescription message={status.message} storageError={status.error} />
        </p>
      )}
    </div>
  );
}

/** Seconds as "850 ms", "12.4 s" or "3 min 05 s". */
export function formatSeconds(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined) return "n/a";
  if (seconds < 1) return `${Math.round(seconds * 1000)} ms`;
  if (seconds < 120) return `${seconds.toFixed(1)} s`;
  const m = Math.floor(seconds / 60);
  return `${m} min ${String(Math.round(seconds - m * 60)).padStart(2, "0")} s`;
}

export function formatRate(value: number | null | undefined, unit = "items/s"): string {
  if (value === null || value === undefined) return "n/a";
  return `${value.toLocaleString("en-US", { maximumFractionDigits: value < 100 ? 1 : 0 })} ${unit}`;
}
