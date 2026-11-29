import Link from "next/link";
import { Database } from "lucide-react";

import { Button } from "@/components/ui/button";
import { StatsCards } from "@/components/dashboard/stats-cards";
import { LatestLossChart } from "@/components/dashboard/latest-loss-chart";
import { RecentRuns } from "@/components/dashboard/recent-runs";

export default function DashboardPage() {
  return (
    <div className="space-y-8">
      <div className="animate-fade-in border-b border-border pb-5 flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="page-title">Dashboard</h1>
          <p className="text-sm text-muted-foreground mt-1.5 max-w-prose">
            Small sensor files packed into LitData chunks on Backblaze B2: totals, the latest throughput and the latest
            read comparison.
          </p>
        </div>
        <Button asChild size="sm" className="h-8">
          <Link href="/datasets">
            <Database className="h-3.5 w-3.5" />
            Datasets
          </Link>
        </Button>
      </div>
      <StatsCards />
      <div className="grid gap-6 lg:grid-cols-2">
        <div className="animate-fade-in-up stagger-3">
          <LatestLossChart />
        </div>
        <div className="animate-fade-in-up stagger-4 min-w-0">
          <RecentRuns />
        </div>
      </div>
    </div>
  );
}
