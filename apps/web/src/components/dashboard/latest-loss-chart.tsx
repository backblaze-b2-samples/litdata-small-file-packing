"use client";

import Link from "next/link";
import { LineChart as LineIcon } from "lucide-react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { EmptyState } from "@/components/ui/empty-state";
import { Skeleton } from "@/components/ui/skeleton";
import { LossChart } from "@/components/runs/loss-chart";
import { useRun, useRuns } from "@/lib/queries";

/** Loss curve of the most recent finished training run. */
export function LatestLossChart() {
  const runs = useRuns();
  const latest = runs.data?.items.find((r) => r.kind === "train" && r.status.state === "succeeded");
  const report = useRun(latest?.run_id ?? "");

  return (
    <Card>
      <CardHeader className="border-b border-border py-4 px-5">
        <CardTitle className="card-title">Latest training loss</CardTitle>
        {latest && (
          <CardDescription>
            <Link href={`/runs/${latest.run_id}`} className="underline-offset-4 hover:underline font-mono text-xs">
              {latest.run_id}
            </Link>{" "}
            on {latest.dataset_id} v{latest.version}, {(latest.device ?? "n/a").toUpperCase()}
          </CardDescription>
        )}
      </CardHeader>
      <CardContent className="p-5">
        {runs.isLoading || (latest && report.isLoading) ? (
          <Skeleton className="h-[240px] w-full" />
        ) : latest && report.data ? (
          <LossChart points={report.data.loss} />
        ) : (
          <EmptyState icon={LineIcon} title="No training runs yet" description="Train from a dataset page to see the loss curve here." />
        )}
      </CardContent>
    </Card>
  );
}
