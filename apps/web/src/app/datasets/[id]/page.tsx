"use client";

import { useState } from "react";
import { useParams } from "next/navigation";

import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { ErrorState } from "@/components/ui/error-state";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import { JobStatusBadge } from "@/components/common/job-status-badge";
import { LoadingNotice } from "@/components/common/loading-notice";
import { ChunkExplorer } from "@/components/datasets/chunk-explorer";
import { DatasetDangerZone, EditDatasetForm } from "@/components/datasets/edit-and-delete";
import { ItemInspector } from "@/components/datasets/item-inspector";
import { Activity, Gauge } from "lucide-react";

import { Button } from "@/components/ui/button";
import { RunPanel, type RunKindRequest } from "@/components/datasets/run-panel";
import { VersionsCard } from "@/components/datasets/versions-card";
import { RunsTable } from "@/components/runs/runs-table";
import { nextRunVersion } from "@/lib/job-queue";
import { useDataset, useRuns } from "@/lib/queries";
import { formatDate } from "@/lib/utils";

export default function DatasetPage() {
  const { id } = useParams<{ id: string }>();
  const { data: dataset, isLoading, error, refetch } = useDataset(id);
  const runs = useRuns(id);
  const [picked, setPicked] = useState<number | undefined>(undefined);
  const [runRequest, setRunRequest] = useState<RunKindRequest | null>(null);

  if (error) return <ErrorState error={error} onRetry={() => refetch()} />;
  if (isLoading || !dataset) return <Skeleton className="h-96 w-full" />;

  const ready = dataset.versions.filter((v) => v.status === "succeeded").map((v) => v.version);
  const version = picked !== undefined && ready.includes(picked) ? picked : ready[ready.length - 1];
  const readyItems = dataset.versions.find((v) => v.version === version)?.item_count ?? dataset.item_count;
  const lastDevice = runs.data?.items.find((r) => r.device)?.device ?? null;
  const nextVersion = nextRunVersion(dataset.status, ready);

  const startRun = (kind: RunKindRequest["kind"]) => {
    if (nextVersion !== null) setPicked(nextVersion);
    setRunRequest({ kind, at: Date.now() });
    const panel = document.getElementById("run-panel");
    panel?.scrollIntoView({ behavior: "smooth", block: "start" });
    panel?.focus({ preventScroll: true });
  };

  return (
    <div className="space-y-6">
      <div className="animate-fade-in flex flex-wrap items-start justify-between gap-4 border-b border-border pb-5">
        <div className="min-w-0">
          <h1 className="page-title">{dataset.name}</h1>
          <p className="font-mono text-xs text-muted-foreground mt-1">{dataset.dataset_id}</p>
          {dataset.description && <p className="text-sm text-muted-foreground mt-1.5 max-w-prose">{dataset.description}</p>}
        </div>
        {ready.length > 0 && (
          <div className="space-y-1.5">
            <Label htmlFor="version-picker">Version</Label>
            <Select value={String(version)} onValueChange={(v) => setPicked(Number(v))}>
              <SelectTrigger id="version-picker" className="w-28"><SelectValue /></SelectTrigger>
              <SelectContent>
                {ready.map((v) => <SelectItem key={v} value={String(v)}>v{v}</SelectItem>)}
              </SelectContent>
            </Select>
          </div>
        )}
      </div>

      <Card>
        <CardHeader className="border-b border-border py-4 px-5">
          <CardTitle className="card-title">Overview</CardTitle>
        </CardHeader>
        <CardContent className="p-5 space-y-4">
          <JobStatusBadge status={dataset.status} detailed />
          {nextVersion !== null && (
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-sm text-muted-foreground">Next step:</span>
              <Button size="sm" onClick={() => startRun("train")}>
                <Activity aria-hidden className="h-3.5 w-3.5" />
                Train on v{nextVersion}
              </Button>
              <Button size="sm" variant="outline" onClick={() => startRun("benchmark")}>
                <Gauge aria-hidden className="h-3.5 w-3.5" />
                Benchmark v{nextVersion}
              </Button>
            </div>
          )}
          <dl className="grid gap-x-6 gap-y-2 text-sm sm:grid-cols-3">
            <div><dt className="text-muted-foreground">Source</dt><dd className="capitalize">{dataset.source}</dd></div>
            <div><dt className="text-muted-foreground">Items</dt><dd className="tabular-nums">{dataset.item_count.toLocaleString("en-US")} ({(dataset.item_count * 3).toLocaleString("en-US")} files)</dd></div>
            <div><dt className="text-muted-foreground">Robots x sessions</dt><dd>{dataset.robots} x {dataset.sessions_per_robot}</dd></div>
            <div><dt className="text-muted-foreground">Seed</dt><dd className="font-mono">{dataset.seed}</dd></div>
            <div><dt className="text-muted-foreground">Labels</dt><dd>{dataset.labels.join(", ")}</dd></div>
            <div><dt className="text-muted-foreground">Created</dt><dd>{formatDate(dataset.created_at)}</dd></div>
            <div className="sm:col-span-3"><dt className="text-muted-foreground">Raw prefix</dt><dd className="font-mono text-xs break-all">{dataset.raw_prefix}</dd></div>
          </dl>
        </CardContent>
      </Card>

      <VersionsCard dataset={dataset} />

      <div className="grid gap-6 xl:grid-cols-2">
        <ChunkExplorer dataset={dataset} version={version} />
        <ItemInspector datasetId={dataset.dataset_id} version={version} itemCount={readyItems} />
      </div>

      <div className="grid gap-6 xl:grid-cols-2">
        <RunPanel dataset={dataset} version={version} lastDevice={lastDevice} request={runRequest} />
        <Card>
          <CardHeader className="border-b border-border py-4 px-5">
            <CardTitle className="card-title">Runs on this dataset</CardTitle>
          </CardHeader>
          <CardContent className="p-0">
            {runs.error ? (
              <ErrorState error={runs.error} onRetry={() => runs.refetch()} />
            ) : runs.isPending ? (
              // Not the empty state: "No runs yet" before the query resolves would be a false claim.
              <div className="p-5 space-y-2" aria-busy="true">
                <LoadingNotice subject="runs on this dataset" bucketListing={false} />
                <Skeleton className="h-24" />
              </div>
            ) : (
              <RunsTable runs={runs.data.items} showDataset={false} />
            )}
          </CardContent>
        </Card>
      </div>

      <div className="grid gap-6 xl:grid-cols-2">
        <EditDatasetForm dataset={dataset} />
        <DatasetDangerZone dataset={dataset} />
      </div>
    </div>
  );
}
