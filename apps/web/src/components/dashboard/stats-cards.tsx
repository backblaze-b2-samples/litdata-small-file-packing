"use client";

import { Boxes, Database, Gauge, HardDrive, Layers, Timer } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { LoadingNotice } from "@/components/common/loading-notice";
import { ErrorState } from "@/components/ui/error-state";
import { formatRate, formatSeconds } from "@/components/common/job-status-badge";
import { useDatasetStats } from "@/lib/queries";
import { humanizeBytes } from "@/lib/utils";

export function StatsCards() {
  const { data: stats, isLoading, error, refetch } = useDatasetStats();

  if (error) {
    return (
      <Card>
        <CardContent className="p-0">
          <ErrorState error={error} onRetry={() => refetch()} />
        </CardContent>
      </Card>
    );
  }

  const run = stats?.latest_run;
  const bench = stats?.latest_benchmark;
  const counting = stats !== undefined && typeof stats.bytes !== "number";
  const cards = [
    { title: "Datasets", value: stats?.datasets.toLocaleString("en-US") ?? "0", icon: Database },
    { title: "Items", value: stats?.items.toLocaleString("en-US") ?? "0", icon: Boxes, hint: stats ? `${(stats.items * 3).toLocaleString("en-US")} raw files` : undefined },
    { title: "LitData chunks", value: stats?.chunks.toLocaleString("en-US") ?? "0", icon: Layers },
    {
      title: "Stored under sample root",
      // null until the API's first full bucket listing finishes; the query re-polls until it lands.
      value: counting ? "Counting…" : humanizeBytes(stats?.bytes ?? 0),
      icon: HardDrive,
      hint: counting ? "listing the bucket in the background" : undefined,
    },
    {
      title: "Last run throughput",
      value: formatRate(run?.items_per_second),
      icon: Gauge,
      hint: run ? `${run.kind} on ${(run.device ?? "n/a").toUpperCase()}` : "no runs yet",
    },
    {
      title: "Latest read comparison",
      value: bench ? `${formatSeconds(bench.packed_seconds)} vs ${formatSeconds(bench.per_object_seconds)}` : "n/a",
      icon: Timer,
      hint: bench ? `packed vs one GET per file, ${bench.items.toLocaleString("en-US")} items` : "run a benchmark",
    },
  ];

  return (
    <div className="space-y-3">
      {/* Stored bytes come from a cached listing and never block this read (null until it is ready). */}
      {isLoading && <LoadingNotice subject="dashboard totals" bucketListing={false} />}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3" aria-busy={isLoading}>
        {cards.map((card, i) => (
          <Card key={card.title} className={`card-hover animate-fade-in-up stagger-${Math.min(i + 1, 4)}`}>
            <CardHeader className="flex flex-row items-center justify-between pt-4 pb-2 px-4 space-y-0">
              <CardTitle className="text-xs font-semibold text-muted-foreground">{card.title}</CardTitle>
              <div className="stat-icon-wrap">
                <card.icon className="h-4 w-4" />
              </div>
            </CardHeader>
            <CardContent className="pb-5 px-4">
              {isLoading ? <Skeleton className="h-8 w-24" /> : <div className="stat-value">{card.value}</div>}
              {card.hint && !isLoading && <p className="mt-1 text-xs text-muted-foreground">{card.hint}</p>}
            </CardContent>
          </Card>
        ))}
      </div>
    </div>
  );
}
