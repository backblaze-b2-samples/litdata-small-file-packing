"use client";

import { useEffect } from "react";
import { useRouter } from "next/navigation";
import { useForm } from "react-hook-form";
import { zodResolver } from "@hookform/resolvers/zod";
import { AlertTriangle, Trash2 } from "lucide-react";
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
  const adopted = dataset.source !== "synthetic";
  const onConfirm = () =>
    remove.mutate(dataset.dataset_id, {
      onSuccess: (r) => {
        toast.success("Dataset deleted", { description: `${r.deleted_objects.toLocaleString("en-US")} objects removed.` });
        router.push("/datasets");
      },
      onError: (e) => toast.error("Couldn't delete the dataset", { description: e.message }),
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
            {adopted ? "" : `, and the raw files under raw/${dataset.dataset_id}-r01/ and its sibling robots`}.
            {adopted ? " The adopted raw prefix is left untouched." : ""} There is no undo.
          </AlertDescription>
        </Alert>
        <AlertDialog>
          <AlertDialogTrigger asChild>
            <Button variant="destructive" disabled={isActive(dataset.status) || remove.isPending}>
              <Trash2 aria-hidden className="h-3.5 w-3.5" />
              Delete dataset
            </Button>
          </AlertDialogTrigger>
          <AlertDialogContent>
            <AlertDialogHeader>
              <AlertDialogTitle>Delete {dataset.name}?</AlertDialogTitle>
              <AlertDialogDescription>
                Every object under this dataset&apos;s own prefixes is deleted from B2. Other datasets and other data in
                the bucket are not touched.
              </AlertDialogDescription>
            </AlertDialogHeader>
            <AlertDialogFooter>
              <AlertDialogCancel>Cancel</AlertDialogCancel>
              <AlertDialogAction className={buttonVariants({ variant: "destructive" })} onClick={onConfirm}>
                Delete
              </AlertDialogAction>
            </AlertDialogFooter>
          </AlertDialogContent>
        </AlertDialog>
      </CardContent>
    </Card>
  );
}
