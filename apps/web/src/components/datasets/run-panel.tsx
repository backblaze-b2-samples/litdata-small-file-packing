"use client";

import { useEffect, useRef } from "react";
import { useRouter } from "next/navigation";
import { useForm, useWatch } from "react-hook-form";
import { zodResolver } from "@hookform/resolvers/zod";
import { Play } from "lucide-react";
import { toast } from "sonner";
import type { Dataset } from "@litdata-small-file-packing/shared";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Form, FormControl, FormDescription, FormField, FormItem, FormLabel } from "@/components/ui/form";
import { Switch } from "@/components/ui/switch";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { ChoiceField } from "@/components/datasets/choice-field";
import { BATCH_SIZES, BENCHMARK_ITEMS, CONCURRENCY, GUIDANCE, MAX_STEPS, NUM_WORKERS, labelOf } from "@/lib/form-options";
import { defaultRunForm, runCreateSchema, toRunCreate, type RunCreateValues } from "@/lib/dataset-schema";
import { keepInViewWhileLayoutSettles } from "@/lib/keep-in-view";
import { loadRunDefaults } from "@/lib/run-defaults";
import { useCreateRun, useRunDevice } from "@/lib/queries";

export type RunKindRequest = { kind: "train" | "benchmark"; at: number };

export function RunPanel({ dataset, version, lastDevice, request }: {
  dataset: Dataset; version: number | undefined; lastDevice: string | null; request?: RunKindRequest | null;
}) {
  const router = useRouter();
  const create = useCreateRun();
  const form = useForm<RunCreateValues>({ resolver: zodResolver(runCreateSchema), defaultValues: defaultRunForm({}) });
  const kind = useWatch({ control: form.control, name: "kind" });
  const fullEpoch = useWatch({ control: form.control, name: "full_epoch" });
  const device = useRunDevice();
  const panelRef = useRef<HTMLDivElement>(null);
  const startRef = useRef<HTMLButtonElement>(null);

  // Start on the guidance values (SSR-safe), then apply what the user saved on
  // Settings once localStorage is readable in the browser.
  useEffect(() => {
    form.reset(defaultRunForm(loadRunDefaults()));
  }, [form]);

  // The Overview's "Train on vN" / "Benchmark vN" buttons pick the tab here and
  // bring the panel into view. This runs after the render that applied the
  // request, and jumps instead of animating: a smooth scroll started from the
  // click handler could stop short, leaving the chunk list on screen and the
  // Start run button below the fold. Focusing the button keeps it in view.
  // Sections above (chunk table, item inspector) can still be loading, so the
  // landing is repeated while the layout settles, until the user scrolls.
  useEffect(() => {
    if (!request) return;
    form.setValue("kind", request.kind);
    const land = () => {
      panelRef.current?.scrollIntoView({ behavior: "auto", block: "start" });
      startRef.current?.scrollIntoView({ behavior: "auto", block: "nearest" });
    };
    land();
    startRef.current?.focus({ preventScroll: true });
    return keepInViewWhileLayoutSettles(land);
  }, [form, request]);

  const onSubmit = (v: RunCreateValues) => {
    if (!version) return;
    create.mutate(toRunCreate(dataset.dataset_id, version, v), {
      onSuccess: (run) => {
        toast.success("Run queued", { description: run.run_id });
        router.push(`/runs/${run.run_id}`);
      },
      onError: (e) => toast.error("Couldn't start the run", { description: e.message }),
    });
  };

  return (
    <Card id="run-panel" ref={panelRef} className="scroll-mt-6">
      <CardHeader className="border-b border-border py-4 px-5">
        <CardTitle className="card-title">Run{version ? ` on v${version}` : ""}</CardTitle>
      </CardHeader>
      <CardContent className="p-5">
        <Form {...form}>
          <form onSubmit={form.handleSubmit(onSubmit)} className="space-y-4">
            <FormField control={form.control} name="kind" render={({ field }) => (
              <FormItem>
                <FormLabel>Kind</FormLabel>
                <Tabs value={field.value} onValueChange={field.onChange}>
                  <TabsList>
                    <TabsTrigger value="train">Train</TabsTrigger>
                    <TabsTrigger value="benchmark">Benchmark reads</TabsTrigger>
                  </TabsList>
                </Tabs>
                <FormDescription>
                  {field.value === "train"
                    ? "Streams steps from B2 to predict robot actions from the camera image, robot state, and language instruction."
                    : "One cold packed epoch against one GET per raw file, on the same items."}
                </FormDescription>
              </FormItem>
            )} />
            <div className="grid gap-4 sm:grid-cols-2">
              <ChoiceField control={form.control} name="batch_size" label="Batch size" choices={BATCH_SIZES} guidance={String(GUIDANCE.batch_size)} />
              {kind === "train" && (
                <>
                  <ChoiceField control={form.control} name="max_steps" label="Max steps" choices={MAX_STEPS} guidance={labelOf(MAX_STEPS, GUIDANCE.max_steps)}
                    description={fullEpoch ? "Ignored while Full epoch is on." : "Upper limit on optimizer steps. Validation can stop training earlier."} />
                  <FormField control={form.control} name="full_epoch" render={({ field }) => (
                    <FormItem className="flex flex-row items-center justify-between rounded-md border border-border p-3">
                      <div className="space-y-0.5">
                        <FormLabel>Full epoch</FormLabel>
                        <FormDescription>Fit once on every step with camera 0 in the fit episodes.</FormDescription>
                      </div>
                      <FormControl><Switch checked={field.value} onCheckedChange={field.onChange} /></FormControl>
                    </FormItem>
                  )} />
                </>
              )}
              {kind === "benchmark" && (
                <>
                  <ChoiceField control={form.control} name="num_workers" label="DataLoader workers" choices={NUM_WORKERS}
                    guidance={String(GUIDANCE.num_workers)} description="0 reads chunks in the main process." />
                  <ChoiceField control={form.control} name="per_object_concurrency" label="Per-object concurrency" choices={CONCURRENCY}
                    guidance={String(GUIDANCE.per_object_concurrency)} description="Parallel GETs for the one-GET-per-file side." />
                  <ChoiceField control={form.control} name="benchmark_items" label="Benchmark items" choices={BENCHMARK_ITEMS}
                    guidance={labelOf(BENCHMARK_ITEMS, GUIDANCE.benchmark_items)} description="All also checks exactly-once." />
                </>
              )}
            </div>
            {kind === "train" ? (
              <div className="space-y-1.5">
                <Label htmlFor="run-device">Device (detected on the API host)</Label>
                <Input id="run-device" readOnly aria-readonly className="w-36 font-mono"
                  value={device.data ? device.data.device.toUpperCase() : device.isError ? "Unavailable" : "Detecting..."} />
                <p className="text-xs text-muted-foreground">
                  Picked automatically: CUDA, then Apple MPS, then CPU.
                  {lastDevice ? ` The last run on this dataset used ${lastDevice.toUpperCase()}.` : ""}
                </p>
              </div>
            ) : (
              <div className="space-y-1.5">
                <Label htmlFor="run-device">Device</Label>
                <Input id="run-device" readOnly aria-readonly className="w-36 font-mono" value="CPU" />
                <p className="text-xs text-muted-foreground">
                  A read benchmark runs no model, so it reads and checks items on the CPU whatever GPU the host has.
                </p>
              </div>
            )}
            <Button ref={startRef} type="submit" disabled={!version || create.isPending}>
              <Play aria-hidden className="h-3.5 w-3.5" />
              {create.isPending ? "Queuing..." : "Start run"}
            </Button>
          </form>
        </Form>
      </CardContent>
    </Card>
  );
}
