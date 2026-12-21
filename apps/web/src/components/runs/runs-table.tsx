"use client";

import Link from "next/link";
import { Activity } from "lucide-react";
import type { RunSummary } from "@litdata-small-file-packing/shared";

import { Button } from "@/components/ui/button";
import { EmptyState } from "@/components/ui/empty-state";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { JobStatusBadge, formatRate } from "@/components/common/job-status-badge";
import { runsEmptyCopy } from "@/lib/job-queue";
import { formatDate } from "@/lib/utils";

export function RunsTable({ runs, showDataset = true }: { runs: RunSummary[]; showDataset?: boolean }) {
  if (runs.length === 0) {
    // Only the dataset page hides the dataset column, and its Run panel sits beside this table.
    const empty = runsEmptyCopy(!showDataset);
    return (
      <EmptyState
        icon={Activity}
        title="No runs yet"
        description={empty.description}
        action={
          empty.action && (
            <Button asChild size="sm" variant="outline" className="h-8">
              <Link href={empty.action.href}>{empty.action.label}</Link>
            </Button>
          )
        }
      />
    );
  }
  return (
    <Table>
      <TableHeader>
        <TableRow>
          <TableHead>Run</TableHead>
          {showDataset && <TableHead>Dataset</TableHead>}
          <TableHead>Kind</TableHead>
          <TableHead>Status</TableHead>
          <TableHead>Device</TableHead>
          <TableHead className="text-right">Throughput</TableHead>
          <TableHead className="text-right">Final loss</TableHead>
          <TableHead>Started</TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {runs.map((r) => (
          <TableRow key={r.run_id}>
            <TableCell className="font-mono text-xs">
              <Link href={`/runs/${r.run_id}`} className="underline-offset-4 hover:underline">
                {r.run_id}
              </Link>
            </TableCell>
            {showDataset && (
              <TableCell>
                <Link href={`/datasets/${r.dataset_id}`} className="underline-offset-4 hover:underline">
                  {r.dataset_id}
                </Link>{" "}
                <span className="text-muted-foreground">v{r.version}</span>
              </TableCell>
            )}
            <TableCell className="capitalize">{r.kind}</TableCell>
            <TableCell>
              <JobStatusBadge status={r.status} />
            </TableCell>
            <TableCell className="uppercase text-xs">{r.device ?? "n/a"}</TableCell>
            <TableCell className="text-right tabular-nums">{formatRate(r.items_per_second, r.kind === "train" ? "samples/s" : "items/s")}</TableCell>
            <TableCell className="text-right tabular-nums">
              {r.final_loss === null ? "n/a" : r.final_loss.toFixed(3)}
            </TableCell>
            <TableCell className="text-xs text-muted-foreground">{formatDate(r.created_at)}</TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
  );
}
