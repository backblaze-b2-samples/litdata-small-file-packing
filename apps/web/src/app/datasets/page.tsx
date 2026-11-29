"use client";

import Link from "next/link";
import { Database } from "lucide-react";

import { Card, CardContent } from "@/components/ui/card";
import { EmptyState } from "@/components/ui/empty-state";
import { ErrorState } from "@/components/ui/error-state";
import { Skeleton } from "@/components/ui/skeleton";
import { LoadingNotice } from "@/components/common/loading-notice";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { JobStatusBadge } from "@/components/common/job-status-badge";
import { CreateDatasetDialog } from "@/components/datasets/create-dataset-dialog";
import { useDatasets } from "@/lib/queries";
import { formatDate } from "@/lib/utils";

export default function DatasetsPage() {
  const { data, isLoading, error, refetch } = useDatasets();
  const items = data?.items ?? [];
  return (
    <div className="space-y-8">
      <div className="animate-fade-in flex flex-wrap items-start justify-between gap-4 border-b border-border pb-5">
        <div className="min-w-0">
          <h1 className="page-title">Datasets</h1>
          <p className="text-sm text-muted-foreground mt-1.5 max-w-prose">
            Each dataset is a corpus of small camera, lidar and telemetry files plus its LitData-packed versions,
            all stored in B2.
          </p>
        </div>
        <CreateDatasetDialog />
      </div>
      <Card className="animate-fade-in-up stagger-2">
        <CardContent className="p-0">
          {error ? (
            <ErrorState error={error} onRetry={() => refetch()} />
          ) : isLoading ? (
            <div className="p-5 space-y-2" aria-busy="true">
              <LoadingNotice subject="datasets" bucketListing={false} />
              {[0, 1, 2].map((i) => <Skeleton key={i} className="h-8 w-full" />)}
            </div>
          ) : items.length === 0 ? (
            <EmptyState icon={Database} title="No datasets yet" description="Create one to generate small sensor files and pack them with LitData." />
          ) : (
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Dataset</TableHead>
                  <TableHead>Source</TableHead>
                  <TableHead className="text-right">Items</TableHead>
                  <TableHead className="text-right">Versions</TableHead>
                  <TableHead>Status</TableHead>
                  <TableHead>Created</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {items.map((d) => (
                  <TableRow key={d.dataset_id}>
                    <TableCell>
                      <Link href={`/datasets/${d.dataset_id}`} className="font-medium underline-offset-4 hover:underline">
                        {d.name}
                      </Link>
                      <div className="font-mono text-xs text-muted-foreground">{d.dataset_id}</div>
                    </TableCell>
                    <TableCell className="capitalize">{d.source}</TableCell>
                    <TableCell className="text-right tabular-nums">{d.item_count.toLocaleString("en-US")}</TableCell>
                    <TableCell className="text-right tabular-nums">{d.versions.length}</TableCell>
                    <TableCell><JobStatusBadge status={d.status} /></TableCell>
                    <TableCell className="text-xs text-muted-foreground">{formatDate(d.created_at)}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
