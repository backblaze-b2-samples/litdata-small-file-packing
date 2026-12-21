"use client";

import { Bar, BarChart, CartesianGrid, XAxis, YAxis } from "recharts";
import type { ReadSide } from "@litdata-small-file-packing/shared";

import { type ChartConfig, ChartContainer, ChartTooltip, ChartTooltipContent } from "@/components/ui/chart";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { formatRate, formatSeconds } from "@/components/common/job-status-badge";
import { humanizeBytes } from "@/lib/utils";

const chartConfig = {
  seconds: { label: "Read time (s)", color: "var(--chart-2)" },
} satisfies ChartConfig;

const LABEL: Record<string, string> = { packed: "Packed (LitData chunks)", per_object: "One GET per file" };

/** Packed vs per-object read of the same items, measured on this run. */
export function ComparisonBars({ packed, perObject }: { packed: ReadSide; perObject: ReadSide }) {
  const sides = [packed, perObject];
  const data = sides.map((s) => ({ side: LABEL[s.method] ?? s.method, seconds: s.seconds }));
  return (
    <div className="space-y-4">
      <ChartContainer config={chartConfig} className="h-[180px] w-full">
        <BarChart data={data} layout="vertical" margin={{ top: 4, right: 16, left: 8, bottom: 0 }}>
          <CartesianGrid horizontal={false} strokeDasharray="3 3" stroke="var(--border)" />
          <XAxis type="number" tickLine={false} axisLine={false} fontSize={11} />
          <YAxis type="category" dataKey="side" tickLine={false} axisLine={false} width={170} fontSize={12} />
          <ChartTooltip content={<ChartTooltipContent />} />
          <Bar dataKey="seconds" fill="var(--color-seconds)" radius={[0, 4, 4, 0]} isAnimationActive={false} />
        </BarChart>
      </ChartContainer>
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead>Method</TableHead>
            <TableHead className="text-right">Items</TableHead>
            <TableHead className="text-right">Bytes</TableHead>
            <TableHead className="text-right">Requests</TableHead>
            <TableHead className="text-right">Read time</TableHead>
            <TableHead className="text-right">Throughput</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {sides.map((s) => (
            <TableRow key={s.method}>
              <TableCell>{LABEL[s.method] ?? s.method}</TableCell>
              <TableCell className="text-right tabular-nums">{s.items.toLocaleString("en-US")}</TableCell>
              <TableCell className="text-right tabular-nums">{humanizeBytes(s.bytes)}</TableCell>
              <TableCell className="text-right tabular-nums">{s.requests.toLocaleString("en-US")}</TableCell>
              <TableCell className="text-right tabular-nums">{formatSeconds(s.seconds)}</TableCell>
              <TableCell className="text-right tabular-nums">{formatRate(s.items_per_second)}</TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
      {sides.some((side) => side.sha256) && (
        <dl className="space-y-2 text-xs">
          {sides.map((side) => (
            <div key={side.method}>
              <dt>{LABEL[side.method] ?? side.method} SHA-256 ({side.checksum_mismatches} checksum mismatches)</dt>
              <dd className="break-all font-mono text-muted-foreground">{side.sha256}</dd>
            </div>
          ))}
        </dl>
      )}
      <ul className="space-y-1 text-xs text-muted-foreground">
        {sides.map((s) => (
          <li key={s.method}>
            <span className="font-medium">{LABEL[s.method] ?? s.method} request count:</span> {s.request_count_method}
          </li>
        ))}
        <li>Measured on this run, on this host and network. Not a statement about service limits.</li>
      </ul>
    </div>
  );
}
