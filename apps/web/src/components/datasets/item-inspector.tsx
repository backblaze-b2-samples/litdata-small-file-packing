"use client";

import { useState } from "react";
import { CheckCircle2, Shuffle, XCircle } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { ErrorState } from "@/components/ui/error-state";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Skeleton } from "@/components/ui/skeleton";
import { parsePosition } from "@/lib/item-position";
import { useItem } from "@/lib/queries";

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
          <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
            <p className="lg:col-span-2 font-mono text-sm tabular-nums" data-testid="item-position-line">
              Position {data.position.toLocaleString("en-US")} → item {data.index.toLocaleString("en-US")}
            </p>
            <div className="grid content-start gap-3 grid-cols-2">
              {data.cameras.map((camera) => (
                <figure key={camera.slot} className="min-w-0 space-y-1">
                  {/* eslint-disable-next-line @next/next/no-img-element -- inline preview from the packed step */}
                  <img src={`data:image/png;base64,${camera.frame_png_base64}`}
                    alt={`Camera ${camera.slot} view of step ${data.step}`}
                    className="h-auto w-full rounded-md border border-border" />
                  <figcaption className="text-sm">Camera {camera.slot}</figcaption>
                  {camera.raw_uri && <p className="break-all font-mono text-xs text-muted-foreground">{camera.raw_uri}</p>}
                </figure>
              ))}
            </div>
            <div className="space-y-3 min-w-0">
              <dl className="space-y-2 text-sm">
                <div>
                  <dt className="text-muted-foreground">Episode</dt>
                  <dd className="break-all font-mono text-xs">{data.episode}</dd>
                </div>
                <div><dt className="text-muted-foreground">Step</dt><dd>{data.step}</dd></div>
                <div><dt className="text-muted-foreground">Language instruction</dt><dd>{data.instruction || "Unavailable"}</dd></div>
                <div><dt className="text-muted-foreground">State</dt><dd className="break-words font-mono text-xs">{data.state.join(", ")}</dd></div>
                <div><dt className="text-muted-foreground">Action</dt><dd className="break-words font-mono text-xs">{data.action.join(", ")}</dd></div>
                <div><dt className="text-muted-foreground">Source shard</dt><dd className="break-all font-mono text-xs">{data.shard}</dd></div>
                <div><dt className="text-muted-foreground">Source record</dt><dd>{data.record}</dd></div>
              </dl>
              {data.source_url && data.license_url && (
                <p className="flex flex-wrap gap-x-3 text-xs">
                  <a className="underline underline-offset-2" href={data.source_url}>BridgeData V2</a>
                  <a className="underline underline-offset-2" href={data.license_url}>CC BY 4.0</a>
                </p>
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
                    <div><dt className="text-muted-foreground">Raw step JSON</dt><dd className="break-all font-mono">{data.raw_uri}</dd></div>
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
