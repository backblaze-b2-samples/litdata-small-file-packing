"use client";

import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { ErrorState } from "@/components/ui/error-state";
import { Skeleton } from "@/components/ui/skeleton";
import { LoadingNotice } from "@/components/common/loading-notice";
import { RunsTable } from "@/components/runs/runs-table";
import { useRuns } from "@/lib/queries";

export function RecentRuns() {
  const { data, isLoading, error, refetch } = useRuns();
  return (
    <Card>
      <CardHeader className="border-b border-border py-4 px-5">
        <CardTitle className="card-title">Recent runs</CardTitle>
      </CardHeader>
      <CardContent className="p-0">
        {error ? (
          <ErrorState error={error} onRetry={() => refetch()} />
        ) : isLoading ? (
          <div className="p-5 space-y-2" aria-busy="true">
            <LoadingNotice subject="recent runs" bucketListing={false} />
            <Skeleton className="h-32" />
          </div>
        ) : (
          <RunsTable runs={(data?.items ?? []).slice(0, 6)} />
        )}
      </CardContent>
    </Card>
  );
}
