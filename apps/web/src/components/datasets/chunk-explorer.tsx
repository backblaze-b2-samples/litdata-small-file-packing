"use client";

import { useState } from "react";
import { Download, Eye } from "lucide-react";
import { toast } from "sonner";
import type { Dataset } from "@litdata-small-file-packing/shared";

import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Dialog, DialogContent, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { ErrorState } from "@/components/ui/error-state";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { startBrowserDownload } from "@/lib/browser-download";
import { useChunks, useKeyDownload, usePreviewUrl, useRawFiles } from "@/lib/queries";
import { humanizeBytes } from "@/lib/utils";

function DownloadButton({ objectKey, label }: { objectKey: string; label: string }) {
  const dl = useKeyDownload();
  return (
    <Button
      size="sm"
      variant="ghost"
      aria-label={`Download ${label}`}
      disabled={dl.isPending && dl.variables === objectKey}
      onClick={() =>
        dl.mutate(objectKey, {
          onSuccess: (r) => startBrowserDownload(r.url),
          onError: (e) => toast.error("Download failed", { description: e.message }),
        })
      }
    >
      <Download aria-hidden className="h-3.5 w-3.5" />
    </Button>
  );
}

function ChunksTab({ datasetId, version }: { datasetId: string; version: number | undefined }) {
  const { data, isLoading, error, refetch } = useChunks(datasetId, version);
  if (!version) return <p className="p-5 text-sm text-muted-foreground">No packed version is ready yet.</p>;
  if (error) return <ErrorState error={error} onRetry={() => refetch()} />;
  if (isLoading || !data) return <Skeleton className="m-5 h-32" />;
  const sidecars = [
    { key: data.index_key, name: "index.json", note: `${humanizeBytes(data.index_size_bytes)}, chunk table LitData reads first` },
    { key: data.version_key, name: "version.json", note: "chunk size, counts, LitData version" },
  ];
  return (
    <Table>
      <TableHeader>
        <TableRow>
          <TableHead>File</TableHead>
          <TableHead className="text-right">Size</TableHead>
          <TableHead className="text-right">Items</TableHead>
          <TableHead className="text-right">Positions</TableHead>
          <TableHead className="w-10"><span className="sr-only">Download</span></TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {data.chunks.map((c) => (
          <TableRow key={c.key}>
            <TableCell className="font-mono text-xs">{c.filename}</TableCell>
            <TableCell className="text-right tabular-nums">{humanizeBytes(c.size_bytes)}</TableCell>
            <TableCell className="text-right tabular-nums">{c.item_count.toLocaleString("en-US")}</TableCell>
            <TableCell className="text-right tabular-nums">{c.first_item} to {c.last_item}</TableCell>
            <TableCell><DownloadButton objectKey={c.key} label={c.filename} /></TableCell>
          </TableRow>
        ))}
        {sidecars.map((s) => (
          <TableRow key={s.key}>
            <TableCell className="font-mono text-xs">{s.name}</TableCell>
            <TableCell colSpan={3} className="text-xs text-muted-foreground">{s.note}</TableCell>
            <TableCell><DownloadButton objectKey={s.key} label={s.name} /></TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
  );
}

function FramePreview({ objectKey, label, onClose }: { objectKey?: string; label?: string; onClose: () => void }) {
  const { data, isLoading } = usePreviewUrl(objectKey, !!objectKey);
  return (
    <Dialog open={!!objectKey} onOpenChange={(o) => !o && onClose()}>
      <DialogContent className="sm:max-w-sm">
        <DialogHeader>
          <DialogTitle className="font-mono text-xs break-all">{label}</DialogTitle>
        </DialogHeader>
        {isLoading || !data ? (
          <Skeleton className="aspect-square w-full" />
        ) : (
          // eslint-disable-next-line @next/next/no-img-element -- presigned B2 URL, not an optimizable asset
          <img src={data.url} alt="Camera frame" className="h-auto w-full rounded-md border border-border" />
        )}
      </DialogContent>
    </Dialog>
  );
}

function RawTab({ datasetId }: { datasetId: string }) {
  const [cursors, setCursors] = useState<(string | undefined)[]>([undefined]);
  const [preview, setPreview] = useState<{ key: string; label: string } | null>(null);
  const cursor = cursors[cursors.length - 1];
  const { data, isLoading, error, refetch } = useRawFiles(datasetId, cursor);
  if (error) return <ErrorState error={error} onRetry={() => refetch()} />;
  return (
    <div>
      {isLoading || !data ? (
        <Skeleton className="m-5 h-32" />
      ) : (
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Key</TableHead>
              <TableHead className="text-right">Size</TableHead>
              <TableHead className="w-10"><span className="sr-only">Preview</span></TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {data.items.map((f) => (
              <TableRow key={f.key}>
                <TableCell className="font-mono text-xs break-all">{f.relative_path}</TableCell>
                <TableCell className="text-right tabular-nums">{humanizeBytes(f.size_bytes)}</TableCell>
                <TableCell>
                  {/\.(png|jpg)$/.test(f.relative_path) && (
                    <Button size="sm" variant="ghost" aria-label={`Preview ${f.relative_path}`} onClick={() => setPreview({ key: f.key, label: f.relative_path })}>
                      <Eye aria-hidden className="h-3.5 w-3.5" />
                    </Button>
                  )}
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      )}
      <div className="flex justify-end gap-2 p-3">
        <Button size="sm" variant="outline" disabled={cursors.length === 1} onClick={() => setCursors((c) => c.slice(0, -1))}>
          Previous
        </Button>
        <Button size="sm" variant="outline" disabled={!data?.next_cursor} onClick={() => setCursors((c) => [...c, data?.next_cursor ?? undefined])}>
          Next
        </Button>
      </div>
      <FramePreview objectKey={preview?.key} label={preview?.label} onClose={() => setPreview(null)} />
    </div>
  );
}

/** Scoped to this dataset's own folders: its chunks, index and version record, and its raw files. */
export function ChunkExplorer({ dataset, version }: { dataset: Dataset; version: number | undefined }) {
  return (
    <Card>
      <CardHeader className="border-b border-border py-4 px-5">
        <CardTitle className="card-title">Chunk explorer{version ? ` (v${version})` : ""}</CardTitle>
      </CardHeader>
      <CardContent className="p-0">
        <Tabs defaultValue="chunks">
          <TabsList className="m-3">
            <TabsTrigger value="chunks">Chunks</TabsTrigger>
            <TabsTrigger value="raw">Raw files</TabsTrigger>
          </TabsList>
          <TabsContent value="chunks"><ChunksTab datasetId={dataset.dataset_id} version={version} /></TabsContent>
          <TabsContent value="raw"><RawTab datasetId={dataset.dataset_id} /></TabsContent>
        </Tabs>
      </CardContent>
    </Card>
  );
}
