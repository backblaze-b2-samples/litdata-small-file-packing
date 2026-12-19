"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";
import { useForm } from "react-hook-form";
import { zodResolver } from "@hookform/resolvers/zod";
import { Plus } from "lucide-react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle, DialogTrigger } from "@/components/ui/dialog";
import { Form, FormControl, FormDescription, FormField, FormItem, FormLabel, FormMessage } from "@/components/ui/form";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import { ChoiceField } from "@/components/datasets/choice-field";
import { CHUNK_BYTES, GUIDANCE, OPTIMIZE_WORKERS } from "@/lib/form-options";
import { DEFAULT_DATASET_FORM, datasetCreateSchema, toDatasetCreate, type DatasetCreateValues } from "@/lib/dataset-schema";
import { useCreateDataset } from "@/lib/queries";
import { StorageErrorDescription } from "@/lib/storage-error";

export function CreateDatasetDialog() {
  const [open, setOpen] = useState(false);
  const router = useRouter();
  const create = useCreateDataset();
  const form = useForm<DatasetCreateValues>({ resolver: zodResolver(datasetCreateSchema), defaultValues: DEFAULT_DATASET_FORM });

  const onSubmit = (values: DatasetCreateValues) =>
    create.mutate(toDatasetCreate(values), {
      onSuccess: (dataset) => {
        toast.success("Dataset queued", { description: "Importing BridgeData V2 RLDS steps and packing v1 with LitData." });
        setOpen(false);
        form.reset(DEFAULT_DATASET_FORM);
        router.push(`/datasets/${dataset.dataset_id}`);
      },
      onError: (e) => toast.error("Couldn't create the dataset", {
        description: <StorageErrorDescription message={e.message} storageError={e.storageError} />,
      }),
    });

  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogTrigger asChild>
        <Button size="sm" className="h-8">
          <Plus aria-hidden className="h-3.5 w-3.5" />
          New dataset
        </Button>
      </DialogTrigger>
      <DialogContent className="max-h-[90vh] overflow-y-auto sm:max-w-2xl">
        <DialogHeader>
          <DialogTitle>New dataset</DialogTitle>
          <DialogDescription>
            Imports the first three BridgeData V2 RLDS train shards. Each step contributes its real camera views and step metadata to LitData chunks on B2.
          </DialogDescription>
        </DialogHeader>
        <Form {...form}>
          <form onSubmit={form.handleSubmit(onSubmit)} className="space-y-5">
            <FormField
              control={form.control}
              name="name"
              render={({ field }) => (
                <FormItem>
                  <FormLabel>Name</FormLabel>
                  <FormControl>
                    <Input placeholder="bridge-rlds" autoComplete="off" {...field} />
                  </FormControl>
                  <FormDescription>2 to 50 characters. Lowercased into the dataset ID used in every key.</FormDescription>
                  <FormMessage />
                </FormItem>
              )}
            />
            <FormField
              control={form.control}
              name="description"
              render={({ field }) => (
                <FormItem>
                  <FormLabel>Description (optional)</FormLabel>
                  <FormControl>
                    <Textarea className="resize-none" placeholder="BridgeData V2 robot episodes" {...field} />
                  </FormControl>
                  <FormMessage />
                </FormItem>
              )}
            />
            <div className="grid gap-4 sm:grid-cols-2">
              <ChoiceField control={form.control} name="chunk_bytes" label="Chunk size" choices={CHUNK_BYTES} guidance={GUIDANCE.chunk_bytes}
                description="Target bytes per LitData chunk." />
              <ChoiceField control={form.control} name="optimize_workers" label="Optimize workers" choices={OPTIMIZE_WORKERS} guidance={String(GUIDANCE.optimize_workers)} />
            </div>
            <DialogFooter>
              <Button type="button" variant="outline" onClick={() => setOpen(false)}>Cancel</Button>
              <Button type="submit" disabled={create.isPending}>{create.isPending ? "Creating..." : "Create and pack"}</Button>
            </DialogFooter>
          </form>
        </Form>
      </DialogContent>
    </Dialog>
  );
}
