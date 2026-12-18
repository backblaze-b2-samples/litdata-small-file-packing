"use client";

import { useState } from "react";
import { useForm } from "react-hook-form";
import { zodResolver } from "@hookform/resolvers/zod";
import { Layers } from "lucide-react";
import { toast } from "sonner";
import type { z } from "zod";
import type { Dataset } from "@litdata-small-file-packing/shared";

import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle, DialogTrigger } from "@/components/ui/dialog";
import { Form } from "@/components/ui/form";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { JobStatusBadge, formatSeconds } from "@/components/common/job-status-badge";
import { ChoiceField } from "@/components/datasets/choice-field";
import { CHUNK_BYTES, GUIDANCE, OPTIMIZE_WORKERS } from "@/lib/form-options";
import { DEFAULT_VERSION_FORM, toVersionCreate, versionCreateSchema } from "@/lib/dataset-schema";
import { isActive, useCreateVersion } from "@/lib/queries";
import { humanizeBytes } from "@/lib/utils";

type VersionValues = z.infer<typeof versionCreateSchema>;

function NewVersionDialog({ dataset }: { dataset: Dataset }) {
  const [open, setOpen] = useState(false);
  const create = useCreateVersion(dataset.dataset_id);
  const form = useForm<VersionValues>({
    resolver: zodResolver(versionCreateSchema),
    defaultValues: DEFAULT_VERSION_FORM,
  });
  const onSubmit = (v: VersionValues) =>
    create.mutate(toVersionCreate(v), {
      onSuccess: (ver) => {
        toast.success(`v${ver.version} queued`, { description: "Re-packing the raw files from B2." });
        setOpen(false);
      },
      onError: (e) => toast.error("Couldn't queue the version", { description: e.message }),
    });
  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogTrigger asChild>
        <Button size="sm" variant="outline" disabled={isActive(dataset.status)}>
          <Layers aria-hidden className="h-3.5 w-3.5" />
          New version
        </Button>
      </DialogTrigger>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>Pack a new version</DialogTitle>
          <DialogDescription>
            Reads the raw files from B2 and writes a new <code>v&lt;n&gt;/</code>. Existing versions and their reports stay
            untouched.
          </DialogDescription>
        </DialogHeader>
        <Form {...form}>
          <form onSubmit={form.handleSubmit(onSubmit)} className="space-y-4">
            <ChoiceField control={form.control} name="chunk_bytes" label="Chunk size" choices={CHUNK_BYTES} guidance={GUIDANCE.chunk_bytes} />
            <ChoiceField control={form.control} name="optimize_workers" label="Optimize workers" choices={OPTIMIZE_WORKERS} guidance={String(GUIDANCE.optimize_workers)} />
            <DialogFooter>
              <Button type="submit" disabled={create.isPending}>{create.isPending ? "Queuing..." : "Pack version"}</Button>
            </DialogFooter>
          </form>
        </Form>
      </DialogContent>
    </Dialog>
  );
}

export function VersionsCard({ dataset }: { dataset: Dataset }) {
  return (
    <Card>
      <CardHeader className="border-b border-border py-4 px-5 flex flex-row items-center justify-between">
        <CardTitle className="card-title">Versions</CardTitle>
        <NewVersionDialog dataset={dataset} />
      </CardHeader>
      <CardContent className="p-0">
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Version</TableHead>
              <TableHead>Status</TableHead>
              <TableHead>Chunk size</TableHead>
              <TableHead className="text-right">Chunks</TableHead>
              <TableHead className="text-right">Items</TableHead>
              <TableHead className="text-right">Stored</TableHead>
              <TableHead className="text-right">Optimize time</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {dataset.versions.map((v) => (
              <TableRow key={v.version}>
                <TableCell>
                  <div className="font-medium">v{v.version}</div>
                  <div className="font-mono text-[11px] text-muted-foreground break-all">{v.uri}</div>
                </TableCell>
                <TableCell><JobStatusBadge status={{ state: v.status, step: "", progress: 0, message: null, error: null, updated_at: v.created_at, queue_position: null, waiting_behind: null }} /></TableCell>
                <TableCell>{v.chunk_bytes}</TableCell>
                <TableCell className="text-right tabular-nums">{v.chunk_count ?? "n/a"}</TableCell>
                <TableCell className="text-right tabular-nums">{v.item_count?.toLocaleString("en-US") ?? "n/a"}</TableCell>
                <TableCell className="text-right tabular-nums">{v.bytes === null ? "n/a" : humanizeBytes(v.bytes)}</TableCell>
                <TableCell className="text-right tabular-nums">{formatSeconds(v.optimize_seconds)}</TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </CardContent>
    </Card>
  );
}
