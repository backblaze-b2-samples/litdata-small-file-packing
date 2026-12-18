"use client";

import Link from "next/link";
import { CheckCircle2, Download, XCircle, CircleDashed } from "lucide-react";
import { toast } from "sonner";
import type { ExactlyOnce, RunReport } from "@litdata-small-file-packing/shared";

import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { JobStatusBadge, formatRate, formatSeconds } from "@/components/common/job-status-badge";
import { ComparisonBars } from "@/components/runs/comparison-bars";
import { LossChart } from "@/components/runs/loss-chart";
import { startBrowserDownload } from "@/lib/browser-download";
import { useCheckpointUrl } from "@/lib/queries";
import { runConfigRows } from "@/lib/run-config";
import { formatDate } from "@/lib/utils";

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <Card>
      <CardHeader className="pt-4 pb-1 px-4">
        <CardTitle className="text-xs font-semibold text-muted-foreground">{label}</CardTitle>
      </CardHeader>
      <CardContent className="pb-4 px-4">
        <div className="stat-value text-xl">{value}</div>
      </CardContent>
    </Card>
  );
}

export function ExactlyOnceBadge({ result }: { result: ExactlyOnce | null }) {
  if (!result || !result.checked) {
    return (
      <span className="inline-flex items-center gap-1.5 text-sm text-muted-foreground">
        <CircleDashed aria-hidden className="h-4 w-4" />
        Exactly-once not checked{result?.note ? `: ${result.note}` : ""}
      </span>
    );
  }
  const Icon = result.passed ? CheckCircle2 : XCircle;
  return (
    <span className={`inline-flex items-center gap-1.5 text-sm ${result.passed ? "text-success" : "text-destructive"}`}>
      <Icon aria-hidden className="h-4 w-4" />
      {result.passed ? "Exactly once" : "Exactly-once FAILED"}: {result.yielded.toLocaleString("en-US")} read,{" "}
      {result.unique.toLocaleString("en-US")} unique of {result.expected.toLocaleString("en-US")}, {result.checksum_mismatches} checksum mismatches
    </span>
  );
}

export function RunReportView({ report }: { report: RunReport }) {
  const checkpoint = useCheckpointUrl();
  const download = () =>
    checkpoint.mutate(report.run_id, {
      onSuccess: (r) => startBrowserDownload(r.url),
      onError: (e) => toast.error("Couldn't sign the checkpoint download", { description: String(e) }),
    });

  return (
    <div className="space-y-6">
      <Card>
        <CardContent className="p-5 space-y-3">
          <JobStatusBadge status={report.status} detailed />
          <div className="grid gap-1 text-sm sm:grid-cols-2">
            <p>
              Dataset:{" "}
              <Link className="underline-offset-4 hover:underline" href={`/datasets/${report.dataset_id}`}>
                {report.dataset_id}
              </Link>{" "}
              v{report.version}
            </p>
            <p>Host: {report.host}</p>
            <p>Started: {formatDate(report.created_at)}</p>
            <p>
              LitData {report.litdata_version ?? "?"}, PyTorch {report.torch_version ?? "?"}
            </p>
            <p className="sm:col-span-2 font-mono text-xs text-muted-foreground">{report.report_key}</p>
          </div>
          <dl aria-label="Run configuration" className="flex flex-wrap gap-x-6 gap-y-1 text-sm">
            {runConfigRows(report).map((row) => (
              <div key={row.label} className="flex gap-1.5">
                <dt className="text-muted-foreground">{row.label}:</dt>
                <dd className="font-medium">{row.value}</dd>
              </div>
            ))}
          </dl>
          <ExactlyOnceBadge result={report.exactly_once} />
        </CardContent>
      </Card>

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Metric label="Device" value={(report.device ?? "n/a").toUpperCase()} />
        <Metric label={report.kind === "train" ? "Training throughput" : "Throughput"} value={formatRate(report.items_per_second, report.train_samples !== null ? "pairs/s" : "items/s")} />
        <Metric
          label={report.kind === "train" ? "Training epoch" : "Packed epoch read"}
          value={formatSeconds(report.kind === "train" ? report.training_epoch_seconds : report.epoch_read_seconds)}
        />
        <Metric
          label={report.kind === "train" ? "Steps" : "Items"}
          value={(report.kind === "train" ? report.steps : report.packed?.items)?.toLocaleString("en-US") ?? "n/a"}
        />
      </div>

      {report.kind === "train" && (
        <Card>
          <CardHeader className="border-b border-border py-4 px-5 flex flex-row items-center justify-between">
            <CardTitle className="card-title">Training loss</CardTitle>
            <span className="text-xs text-muted-foreground">
              GPU utilization: {report.gpu_utilization === null ? "n/a (CUDA only)" : `${report.gpu_utilization}%`}
            </span>
          </CardHeader>
          <CardContent className="p-5 space-y-4">
            {report.held_out_accuracy !== null && (
              <dl className="grid gap-3 text-sm sm:grid-cols-3">
                <div>
                  <dt className="text-muted-foreground">Held-out accuracy</dt>
                  <dd className="font-medium">{report.held_out_accuracy.toLocaleString("en-US", { style: "percent", maximumFractionDigits: 1 })}</dd>
                </div>
                <div>
                  <dt className="text-muted-foreground">Training pairs processed</dt>
                  <dd className="font-medium">{report.train_samples?.toLocaleString("en-US")}</dd>
                </div>
                <div>
                  <dt className="text-muted-foreground">Held-out pairs</dt>
                  <dd className="font-medium">{report.held_out_samples?.toLocaleString("en-US")}</dd>
                </div>
              </dl>
            )}
            {report.loss.length > 0 ? <LossChart points={report.loss} /> : <p className="text-sm text-muted-foreground">No steps yet.</p>}
            <Button size="sm" variant="outline" disabled={!report.checkpoint_key || checkpoint.isPending} onClick={download}>
              <Download aria-hidden className="h-3.5 w-3.5" />
              {checkpoint.isPending ? "Signing..." : "Download checkpoint.pt"}
            </Button>
          </CardContent>
        </Card>
      )}

      {report.packed && report.per_object && (
        <Card>
          <CardHeader className="border-b border-border py-4 px-5">
            <CardTitle className="card-title">Packed vs per-object reads</CardTitle>
          </CardHeader>
          <CardContent className="p-5">
            <ComparisonBars packed={report.packed} perObject={report.per_object} />
          </CardContent>
        </Card>
      )}
    </div>
  );
}
