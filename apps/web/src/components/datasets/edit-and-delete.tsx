"use client";

import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { useForm } from "react-hook-form";
import { zodResolver } from "@hookform/resolvers/zod";
import { AlertTriangle, Loader2, Trash2 } from "lucide-react";
import { toast } from "sonner";
import type { z } from "zod";
import type { Dataset } from "@litdata-small-file-packing/shared";

import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
  AlertDialogTrigger,
} from "@/components/ui/alert-dialog";
import { Button, buttonVariants } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Form, FormControl, FormField, FormItem, FormLabel, FormMessage } from "@/components/ui/form";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import { datasetEditSchema } from "@/lib/dataset-schema";
import { isActive, useDeleteDataset, useUpdateDataset } from "@/lib/queries";

type EditValues = z.infer<typeof datasetEditSchema>;

/** Name and description only: packed data is immutable, a new chunk size is a new version. */
export function EditDatasetForm({ dataset }: { dataset: Dataset }) {
  const update = useUpdateDataset(dataset.dataset_id);
  const form = useForm<EditValues>({
    resolver: zodResolver(datasetEditSchema),
    defaultValues: { name: dataset.name, description: dataset.description },
  });
  useEffect(() => {
    form.reset({ name: dataset.name, description: dataset.description });
  }, [dataset.name, dataset.description, form]);

  const onSubmit = (v: EditValues) =>
    update.mutate(v, {
      onSuccess: () => toast.success("Dataset updated"),
      onError: (e) => toast.error("Couldn't save", { description: e.message }),
    });

  return (
    <Card>
      <CardHeader className="border-b border-border py-4 px-5">
        <CardTitle className="card-title">Edit</CardTitle>
      </CardHeader>
      <CardContent className="p-5">
        <Form {...form}>
          <form onSubmit={form.handleSubmit(onSubmit)} className="space-y-4">
            <FormField control={form.control} name="name" render={({ field }) => (
              <FormItem>
                <FormLabel>Name</FormLabel>
                <FormControl><Input {...field} /></FormControl>
                <FormMessage />
              </FormItem>
            )} />
            <FormField control={form.control} name="description" render={({ field }) => (
              <FormItem>
                <FormLabel>Description</FormLabel>
                <FormControl><Textarea className="resize-none" {...field} /></FormControl>
                <FormMessage />
              </FormItem>
            )} />
            <p className="text-xs text-muted-foreground">
              The dataset ID ({dataset.dataset_id}) stays the same, so keys and reports keep resolving.
            </p>
            <Button type="submit" disabled={update.isPending || !form.formState.isDirty}>
              {update.isPending ? "Saving..." : "Save"}
            </Button>
          </form>
        </Form>
      </CardContent>
    </Card>
  );
}

export function DatasetDangerZone({ dataset }: { dataset: Dataset }) {
  const router = useRouter();
  const remove = useDeleteDataset();
  const [confirming, setConfirming] = useState(false);
  const ownsRaw = dataset.source !== "b2";
  // The API refuses a delete while this dataset has a queued or running job, and
  // the single job worker cannot stop a job once it started.
  const busy = isActive(dataset.status);
  const onConfirm = () =>
    remove.mutate(dataset.dataset_id, {
      onSuccess: (r) => {
        toast.success("Dataset deleted", { description: `${r.deleted_objects.toLocaleString("en-US")} objects removed.` });
        router.push("/datasets");
      },
      onError: (e) => toast.error("Couldn't delete the dataset", { description: e.message }),
      onSettled: () => setConfirming(false),
    });

  return (
    <Card className="border-destructive/40">
      <CardHeader className="border-b border-destructive/30 py-4 px-5">
        <CardTitle className="card-title text-destructive">Danger zone</CardTitle>
      </CardHeader>
      <CardContent className="p-5 space-y-4">
        <Alert variant="destructive">
          <AlertTriangle />
          <AlertTitle>Deletes from your bucket</AlertTitle>
          <AlertDescription>
            Removes <code>optimized/{dataset.dataset_id}/</code>, every run report of this dataset
            {ownsRaw ? ", and the raw files owned by this dataset" : ""}. There is no undo.
          </AlertDescription>
        </Alert>
        {/* Open until the delete settles: a large dataset takes many seconds to delete, and the
            dialog is the one place that stays on screen whatever the page's scroll position. */}
        <AlertDialog open={confirming} onOpenChange={(open) => !remove.isPending && setConfirming(open)}>
          <AlertDialogTrigger asChild>
            <Button
              variant="destructive"
              disabled={busy || remove.isPending}
              aria-describedby={busy ? "delete-dataset-unavailable" : undefined}
            >
              <Trash2 aria-hidden className="h-3.5 w-3.5" />
              {remove.isPending ? "Deleting..." : "Delete dataset"}
            </Button>
          </AlertDialogTrigger>
          {busy && (
            <p id="delete-dataset-unavailable" className="text-sm text-muted-foreground">
              Unavailable while this dataset&apos;s import or new version is queued or running. Delete becomes
              available as soon as that job finishes or fails; a started job cannot be cancelled.
            </p>
          )}
          <AlertDialogContent>
            <AlertDialogHeader>
              <AlertDialogTitle>Delete {dataset.name}?</AlertDialogTitle>
              <AlertDialogDescription>
                Every object under this dataset&apos;s own prefixes is deleted from B2. Other datasets and other data in
                the bucket are not touched.
              </AlertDialogDescription>
            </AlertDialogHeader>
            {remove.isPending && (
              <p role="status" className="flex items-center gap-2 text-sm text-muted-foreground">
                <Loader2 aria-hidden className="h-3.5 w-3.5 animate-spin motion-reduce:animate-none" />
                Deleting this dataset&apos;s objects from B2. A large dataset takes a while.
              </p>
            )}
            <AlertDialogFooter>
              <AlertDialogCancel disabled={remove.isPending}>Cancel</AlertDialogCancel>
              <AlertDialogAction
                className={buttonVariants({ variant: "destructive" })}
                disabled={remove.isPending}
                onClick={(event) => {
                  event.preventDefault(); // keep the dialog, and its pending state, on screen
                  onConfirm();
                }}
              >
                {remove.isPending && <Loader2 aria-hidden className="h-3.5 w-3.5 animate-spin motion-reduce:animate-none" />}
                {remove.isPending ? "Deleting..." : "Delete"}
              </AlertDialogAction>
            </AlertDialogFooter>
          </AlertDialogContent>
        </AlertDialog>
      </CardContent>
    </Card>
  );
}
