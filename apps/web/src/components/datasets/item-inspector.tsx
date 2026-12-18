"use client";

import { useState } from "react";
import { CheckCircle2, Shuffle, XCircle } from "lucide-react";
import { CartesianGrid, Scatter, ScatterChart, XAxis, YAxis, ZAxis } from "recharts";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { type ChartConfig, ChartContainer } from "@/components/ui/chart";
import { ErrorState } from "@/components/ui/error-state";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Skeleton } from "@/components/ui/skeleton";
import { parsePosition } from "@/lib/item-position";
import { useItem } from "@/lib/queries";

const lidarConfig = { points: { label: "Lidar points", color: "var(--chart-1)" } } satisfies ChartConfig;

/**
 * Reads the item at any position through StreamingDataset random access and
 * checks it against the raw manifest. Shows both numbers: the position asked
 * for and the stored item's own index, which can differ.
 */
export function ItemInspector({ datasetId, version, itemCount }: { datasetId: string; version: number | undefined; itemCount: number }) {
  const [draft, setDraft] = useState("0");
  const [position, setPosition] = useState<number | undefined>(undefined);
  const [inputError, setInputError] = useState<string | null>(null);
  const max = Math.max(itemCount - 1, 0);
  const { data, isFetching, error, refetch } = useItem(datasetId, version, position);

  const submit = (text: string) => {
    const parsed = parsePosition(text, max);
    if (!parsed.ok) {
      setInputError(parsed.error);
      return;
    }
    setInputError(null);
    setDraft(String(parsed.position));
    setPosition(parsed.position);
  };

  return (
    <Card>
      <CardHeader className="border-b border-border py-4 px-5">
        <CardTitle className="card-title">Item inspector</CardTitle>
      </CardHeader>
      <CardContent className="p-5 space-y-4">
        <form
          className="flex flex-wrap items-end gap-2"
          onSubmit={(e) => {
            e.preventDefault();
            submit(draft);
          }}
        >
          <div className="space-y-1.5">
            <Label htmlFor="item-position">Position (0 to {max.toLocaleString("en-US")})</Label>
            <Input id="item-position" inputMode="numeric" value={draft}
              onChange={(e) => { setDraft(e.target.value); setInputError(null); }}
              aria-invalid={inputError ? true : undefined}
              aria-describedby={inputError ? "item-position-help item-position-error" : "item-position-help"}
              className="w-36 font-mono tabular-nums" />
          </div>
          <Button type="submit" size="sm" disabled={!version || isFetching}>Read item</Button>
          <Button type="button" size="sm" variant="outline" disabled={!version || isFetching} onClick={() => submit(String(Math.floor(Math.random() * (max + 1))))}>
            <Shuffle aria-hidden className="h-3.5 w-3.5" />
            Random
          </Button>
        </form>
        <p id="item-position-help" className="text-xs text-muted-foreground">
          Chunks store items in packing order, which can differ from item index.
        </p>
        {inputError && <p id="item-position-error" role="alert" className="text-sm text-destructive">{inputError}</p>}
        {!version && <p className="text-sm text-muted-foreground">Available once a version is packed.</p>}
        {error && <ErrorState error={error} onRetry={() => refetch()} />}
        {isFetching && <Skeleton className="h-48 w-full" />}
        {data && !isFetching && (
          <div className="grid gap-4 sm:grid-cols-[160px_1fr]">
            <p className="sm:col-span-2 font-mono text-sm tabular-nums" data-testid="item-position-line">
              Position {data.position.toLocaleString("en-US")} → item {data.index.toLocaleString("en-US")}
            </p>
            <div className="space-y-2">
              {/* eslint-disable-next-line @next/next/no-img-element -- inline preview from the packed frame */}
              <img src={`data:image/png;base64,${data.frame_png_base64}`} alt={`Camera frame of item ${data.index} at position ${data.position}`}
                className="h-auto w-full rounded-md border border-border" />
              {data.label && <Badge variant="secondary">{data.label}</Badge>}
            </div>
            <div className="space-y-3 min-w-0">
              {data.episode ? (
                <>
                  <dl className="space-y-2 text-sm">
                    <div>
                      <dt className="text-muted-foreground">Episode</dt>
                      <dd className="break-all font-mono text-xs">{data.episode}</dd>
                    </div>
                    <div><dt className="text-muted-foreground">Step</dt><dd>{data.step}</dd></div>
                    <div><dt className="text-muted-foreground">Task</dt><dd>{data.task}</dd></div>
                  </dl>
                  {data.source_url && data.license_url && (
                    <p className="flex flex-wrap gap-x-3 text-xs">
                      <a className="underline underline-offset-2" href={data.source_url}>BridgeData V2</a>
                      <a className="underline underline-offset-2" href={data.license_url}>CC BY 4.0</a>
                    </p>
                  )}
                </>
              ) : (
                <>
                  <ChartContainer config={lidarConfig} className="h-48 w-full" aria-label="Top-down lidar scatter">
                    <ScatterChart margin={{ top: 4, right: 8, left: -12, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                      <XAxis type="number" dataKey="x" domain={[-16, 16]} fontSize={10} tickLine={false} />
                      <YAxis type="number" dataKey="y" domain={[-16, 16]} fontSize={10} tickLine={false} />
                      <ZAxis range={[12, 12]} />
                      <Scatter data={data.lidar_xy.map(([x, y]) => ({ x, y }))} fill="var(--color-points)" isAnimationActive={false} />
                    </ScatterChart>
                  </ChartContainer>
                  <dl className="grid grid-cols-2 gap-x-4 gap-y-1 text-xs sm:grid-cols-3">
                    {Object.entries(data.telemetry).map(([k, v]) => (
                      <div key={k} className="flex justify-between gap-2">
                        <dt className="text-muted-foreground">{k}</dt>
                        <dd className="font-mono tabular-nums">{v.toFixed(3)}</dd>
                      </div>
                    ))}
                  </dl>
                </>
              )}
              <p className={`flex items-center gap-1.5 text-sm ${data.checksum_ok ? "text-success" : "text-destructive"}`}>
                {data.checksum_ok ? <CheckCircle2 aria-hidden className="h-4 w-4" /> : <XCircle aria-hidden className="h-4 w-4" />}
                {data.checksum_ok ? "Checksum matches the raw manifest" : "Checksum does NOT match the raw manifest"}
              </p>
              <p className="font-mono text-[11px] text-muted-foreground break-all">
                SHA-256 {data.sha256}
              </p>
              {(data.packed_uri || data.raw_uri) && (
                <dl className="space-y-1 text-xs">
                  {data.packed_uri && (
                    <div><dt className="text-muted-foreground">Packed object</dt><dd className="break-all font-mono">{data.packed_uri}</dd></div>
                  )}
                  {data.raw_uri && (
                    <div><dt className="text-muted-foreground">Raw object</dt><dd className="break-all font-mono">{data.raw_uri}</dd></div>
                  )}
                </dl>
              )}
            </div>
          </div>
        )}
      </CardContent>
    </Card>
  );
}
