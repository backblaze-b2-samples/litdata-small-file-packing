"use client";

import Link from "next/link";
import { CheckCircle2, Download, XCircle, CircleDashed } from "lucide-react";
import { toast } from "sonner";
import type { ExactlyOnce, RunReport } from "@litdata-small-file-packing/shared";

import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { JobStatusBadge, formatRate, formatSeconds } from "@/components/common/job-status-badge";
import { ComparisonBars } from "@/components/runs/comparison-bars";
import { LossChart } from "@/components/runs/loss-chart";
import { startBrowserDownload } from "@/lib/browser-download";
import { useCheckpointUrl } from "@/lib/queries";
import { runConfigRows, runRelativeKey } from "@/lib/run-config";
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

const splitLabels = { fit: "Fit", validation: "Validation", held_out: "Held-out" } as const;

function errorValue(value: number | null | undefined) {
  return value?.toLocaleString("en-US", { maximumSignificantDigits: 4 }) ?? "n/a";
}

function accuracyValue(value: number | null) {
  return value?.toLocaleString("en-US", { style: "percent", maximumFractionDigits: 1 }) ?? "n/a";
}

function BehaviorCloningResults({ report }: { report: RunReport }) {
  const splits = report.split_counts;
  return (
    <Card>
      <CardHeader className="border-b border-border py-4 px-5">
        <h2 className="card-title">Held-out evaluation</h2>
      </CardHeader>
      <CardContent className="space-y-5 p-5">
        <dl className="grid gap-4 text-sm sm:grid-cols-2">
          <div>
            <dt className="font-medium">Held-out action MSE</dt>
            <dd className="tabular-nums">{errorValue(report.held_out_mse)}</dd>
            <dd className="text-muted-foreground">Mean action baseline {errorValue(report.baseline_mse)}</dd>
          </div>
          <div>
            <dt className="font-medium">Held-out gripper accuracy</dt>
            <dd className="tabular-nums">{accuracyValue(report.held_out_gripper_accuracy)}</dd>
            <dd className="text-muted-foreground">Majority gripper class baseline {accuracyValue(report.baseline_gripper_accuracy)}</dd>
          </div>
          <div>
            <dt className="font-medium">Selected checkpoint epoch</dt>
            <dd className="tabular-nums">{report.selected_epoch}</dd>
          </div>
          <div>
            <dt className="font-medium">Excluded steps without camera 0</dt>
            <dd className="tabular-nums">{report.excluded_no_primary_view?.toLocaleString("en-US")}</dd>
          </div>
        </dl>
        {splits && (
          <Table aria-label="Episode splits" className="tabular-nums">
            <TableHeader><TableRow>
              <TableHead scope="col">Split</TableHead>
              <TableHead scope="col" className="text-right">Episodes</TableHead>
              <TableHead scope="col" className="text-right">Eligible steps</TableHead>
            </TableRow></TableHeader>
            <TableBody>
              {(Object.keys(splitLabels) as (keyof typeof splitLabels)[]).map((split) => (
                <TableRow key={split}>
                  <TableHead scope="row">{splitLabels[split]}</TableHead>
                  <TableCell className="text-right">{splits[split].episodes.toLocaleString("en-US")}</TableCell>
                  <TableCell className="text-right">{splits[split].eligible_steps.toLocaleString("en-US")}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        )}
        {report.held_out_mse_by_dimension && (
          <Table aria-label="Held-out action errors in original units" className="tabular-nums">
            <TableHeader><TableRow>
              <TableHead scope="col">Action dimension</TableHead>
              <TableHead scope="col" className="text-right">Model MSE</TableHead>
              <TableHead scope="col" className="text-right">Baseline MSE</TableHead>
            </TableRow></TableHeader>
            <TableBody>
              {report.held_out_mse_by_dimension.map((value, index) => (
                <TableRow key={index}>
                  <TableHead scope="row">{`action_${index}`}{index === 6 && " (gripper)"}</TableHead>
                  <TableCell className="text-right">{errorValue(value)}</TableCell>
                  <TableCell className="text-right">{errorValue(report.baseline_mse_by_dimension?.[index])}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        )}
      </CardContent>
    </Card>
  );
}

export function RunReportView({ report }: { report: RunReport }) {
  const checkpoint = useCheckpointUrl();
  const isBehaviorCloning = report.task === "behavior_cloning";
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
        {(report.kind !== "train" || isBehaviorCloning) && (
          <Metric
            label={report.kind === "train" ? "Training throughput" : "Throughput"}
            value={formatRate(report.items_per_second, "items/s")}
          />
        )}
        <Metric
          label={report.kind === "train" ? "Training epoch" : "Packed epoch read"}
          value={formatSeconds(report.kind === "train" ? report.training_epoch_seconds : report.epoch_read_seconds)}
        />
        <Metric
          label={report.kind === "train" ? "Steps" : "Items"}
          value={(report.kind === "train" ? report.steps : report.packed?.items)?.toLocaleString("en-US") ?? "n/a"}
        />
      </div>

      {isBehaviorCloning && typeof report.held_out_mse === "number" && <BehaviorCloningResults report={report} />}

      {report.kind === "train" && (
        <Card>
          <CardHeader className="border-b border-border py-4 px-5 flex flex-row items-center justify-between">
            <h2 className="card-title">Training loss</h2>
            <span className="text-xs text-muted-foreground">
              GPU utilization: {report.gpu_utilization === null ? "n/a (CUDA only)" : `${report.gpu_utilization}%`}
            </span>
          </CardHeader>
          <CardContent className="p-5 space-y-4">
            {isBehaviorCloning ? (
              <p className="text-sm text-muted-foreground">
                {report.inputs?.includes("instruction")
                  ? "Predicts robot actions from the camera image, robot state, and language instruction."
                  : "Predicts robot actions from the camera image and robot state."}
              </p>
            ) : (
              <p className="text-sm text-muted-foreground">Legacy training run</p>
            )}
            {report.loss.length > 0 ? <LossChart points={report.loss} /> : <p className="text-sm text-muted-foreground">No steps yet.</p>}
            {report.train_loss_curve?.length > 0 && (
              <Table aria-label="Standardized action loss by epoch" className="tabular-nums">
                <TableHeader><TableRow>
                  <TableHead scope="col">Epoch</TableHead>
                  <TableHead scope="col" className="text-right">Train loss</TableHead>
                  <TableHead scope="col" className="text-right">Validation loss</TableHead>
                </TableRow></TableHeader>
                <TableBody>
                  {report.train_loss_curve.map(({ epoch, loss }, index) => (
                    <TableRow key={epoch}>
                      <TableHead scope="row">{epoch}{epoch === report.selected_epoch && " (selected)"}</TableHead>
                      <TableCell className="text-right">{errorValue(loss)}</TableCell>
                      <TableCell className="text-right">{errorValue(report.validation_loss_curve[index]?.loss)}</TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            )}
            <Button size="sm" variant="outline" disabled={!report.checkpoint_key || checkpoint.isPending} onClick={download}>
              <Download aria-hidden className="h-3.5 w-3.5" />
              {checkpoint.isPending ? "Signing..." : "Download checkpoint.pt"}
            </Button>
            {report.checkpoint_key && (
              <p className="font-mono text-xs text-muted-foreground break-all">
                {runRelativeKey(report.checkpoint_key, report.run_id)}
              </p>
            )}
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
