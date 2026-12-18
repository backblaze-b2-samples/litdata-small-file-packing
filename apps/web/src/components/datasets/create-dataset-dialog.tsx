"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";
import { useForm, useWatch } from "react-hook-form";
import { zodResolver } from "@hookform/resolvers/zod";
import { Plus } from "lucide-react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle, DialogTrigger } from "@/components/ui/dialog";
import { Form, FormControl, FormDescription, FormField, FormItem, FormLabel, FormMessage } from "@/components/ui/form";
import { Input } from "@/components/ui/input";
import { RadioGroup, RadioGroupItem } from "@/components/ui/radio-group";
import { Textarea } from "@/components/ui/textarea";
import { ChoiceField } from "@/components/datasets/choice-field";
import { CHUNK_BYTES, GUIDANCE, ITEM_COUNTS, OPTIMIZE_WORKERS, ROBOTS, SESSIONS } from "@/lib/form-options";
import { DEFAULT_DATASET_FORM, datasetCreateSchema, toDatasetCreate, type DatasetCreateValues } from "@/lib/dataset-schema";
import { useCreateDataset } from "@/lib/queries";
import { StorageErrorDescription } from "@/lib/storage-error";

export function CreateDatasetDialog() {
  const [open, setOpen] = useState(false);
  const router = useRouter();
  const create = useCreateDataset();
  const form = useForm<DatasetCreateValues>({ resolver: zodResolver(datasetCreateSchema), defaultValues: DEFAULT_DATASET_FORM });
  const source = useWatch({ control: form.control, name: "source" });

  const onSubmit = (values: DatasetCreateValues) =>
    create.mutate(toDatasetCreate(values), {
      onSuccess: (dataset) => {
        toast.success("Dataset queued", { description: "Generating raw files and packing v1 with LitData." });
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
            Writes labeled small files under <code>raw/</code>, then packs them into LitData chunks under{" "}
            <code>optimized/&lt;id&gt;/v1/</code>.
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
                    <Input placeholder="warehouse-fleet-a" autoComplete="off" {...field} />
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
                    <Textarea className="resize-none" placeholder="Night shift, dock 3" {...field} />
                  </FormControl>
                  <FormMessage />
                </FormItem>
              )}
            />
            <FormField
              control={form.control}
              name="source"
              render={({ field }) => (
                <FormItem>
                  <FormLabel>Raw data source</FormLabel>
                  <FormControl>
                    <RadioGroup onValueChange={field.onChange} value={field.value} className="flex flex-wrap gap-6">
                      <label className="flex items-center gap-2 text-sm cursor-pointer">
                        <RadioGroupItem value="synthetic" /> Synthetic generator
                      </label>
                      <label className="flex items-center gap-2 text-sm cursor-pointer">
                        <RadioGroupItem value="b2" /> Existing raw prefix in B2
                      </label>
                    </RadioGroup>
                  </FormControl>
                  <FormDescription>Synthetic needs no data. An existing prefix must hold .png/.npy/.json triplets.</FormDescription>
                  <FormMessage />
                </FormItem>
              )}
            />
            {source === "b2" && (
              <FormField
                control={form.control}
                name="raw_prefix"
                render={({ field }) => (
                  <FormItem>
                    <FormLabel>Raw prefix</FormLabel>
                    <FormControl>
                      <Input placeholder="litdata/raw/warehouse-fleet-a-r01/" className="font-mono" {...field} />
                    </FormControl>
                    <FormDescription>Must sit inside the sample&apos;s raw root. Adopted files are never deleted with the dataset.</FormDescription>
                    <FormMessage />
                  </FormItem>
                )}
              />
            )}
            <div className="grid gap-4 sm:grid-cols-2">
              <ChoiceField control={form.control} name="item_count" label="Items" choices={ITEM_COUNTS} guidance="2,000 items"
                description="2,000 items = 6,000 small files, a few minutes on a laptop." />
              <ChoiceField control={form.control} name="robots" label="Robots" choices={ROBOTS} guidance={String(GUIDANCE.robots)} />
              <ChoiceField control={form.control} name="sessions_per_robot" label="Sessions per robot" choices={SESSIONS} guidance={String(GUIDANCE.sessions_per_robot)} />
              <FormField
                control={form.control}
                name="seed"
                render={({ field }) => (
                  <FormItem>
                    <FormLabel>Seed</FormLabel>
                    <FormControl>
                      <Input inputMode="numeric" placeholder={`Guidance: ${GUIDANCE.seed}`} className="font-mono tabular-nums" {...field} />
                    </FormControl>
                    <FormDescription>Same seed, same bytes.</FormDescription>
                    <FormMessage />
                  </FormItem>
                )}
              />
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
