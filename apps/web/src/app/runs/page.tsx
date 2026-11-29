"use client";

import { Card, CardContent } from "@/components/ui/card";
import { ErrorState } from "@/components/ui/error-state";
import { Skeleton } from "@/components/ui/skeleton";
import { LoadingNotice } from "@/components/common/loading-notice";
import { RunsTable } from "@/components/runs/runs-table";
import { useRuns } from "@/lib/queries";

export default function RunsPage() {
  const { data, isLoading, error, refetch } = useRuns();
  return (
    <div className="space-y-8">
      <div className="animate-fade-in border-b border-border pb-5">
        <h1 className="page-title">Runs</h1>
        <p className="text-sm text-muted-foreground mt-1.5 max-w-prose">
          Every training and read-comparison run, newest first. Each one wrote a report to{" "}
          <code>reports/&lt;run-id&gt;/</code> in your bucket.
        </p>
      </div>
      <Card className="animate-fade-in-up stagger-2">
        <CardContent className="p-0">
          {error ? (
            <ErrorState error={error} onRetry={() => refetch()} />
          ) : isLoading ? (
            <div className="p-5 space-y-2" aria-busy="true">
              <LoadingNotice subject="runs" bucketListing={false} />
              {[0, 1, 2].map((i) => (
                <Skeleton key={i} className="h-8 w-full" />
              ))}
            </div>
          ) : (
            <RunsTable runs={data?.items ?? []} />
          )}
        </CardContent>
      </Card>
    </div>
  );
}
