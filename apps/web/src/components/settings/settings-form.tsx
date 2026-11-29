"use client";

import { useEffect, useRef, useState } from "react";
import { useForm, type Control } from "react-hook-form";
import { zodResolver } from "@hookform/resolvers/zod";
import { useTheme } from "next-themes";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { RadioGroup, RadioGroupItem } from "@/components/ui/radio-group";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import {
  Form,
  FormControl,
  FormDescription,
  FormField,
  FormItem,
  FormLabel,
  FormMessage,
} from "@/components/ui/form";
import { DEFAULT_THEME, THEME_OPTIONS, normalizeTheme } from "@/lib/theme-preference";
import { settingsSchema, type SettingsValues } from "@/lib/settings-schema";
import {
  BATCH_SIZES,
  BENCHMARK_ITEMS,
  CONCURRENCY,
  GUIDANCE,
  MAX_STEPS,
  NUM_WORKERS,
  type Choice,
} from "@/lib/form-options";
import { loadRunDefaults, saveRunDefaults, type RunDefaults } from "@/lib/run-defaults";
import { ignoreEmptySelect, toSelectValue } from "@/lib/select-value";

type RunField = Exclude<keyof SettingsValues, "theme">;

const RUN_FIELDS: {
  name: RunField;
  label: string;
  choices: Choice<string | number>[];
  guidance: string | number;
  numeric: boolean;
}[] = [
  { name: "batch_size", label: "Batch size", choices: BATCH_SIZES, guidance: GUIDANCE.batch_size, numeric: true },
  { name: "num_workers", label: "DataLoader workers", choices: NUM_WORKERS, guidance: GUIDANCE.num_workers, numeric: true },
  { name: "max_steps", label: "Max training steps", choices: MAX_STEPS, guidance: GUIDANCE.max_steps, numeric: true },
  {
    name: "per_object_concurrency",
    label: "Per-object GET concurrency (benchmark)",
    choices: CONCURRENCY,
    guidance: GUIDANCE.per_object_concurrency,
    numeric: true,
  },
  { name: "benchmark_items", label: "Benchmark items", choices: BENCHMARK_ITEMS, guidance: GUIDANCE.benchmark_items, numeric: false },
];

const EMPTY: SettingsValues = {
  theme: DEFAULT_THEME,
  batch_size: "none",
  num_workers: "none",
  max_steps: "none",
  per_object_concurrency: "none",
  benchmark_items: "none",
};

function toForm(saved: RunDefaults): Omit<SettingsValues, "theme"> {
  const out = { ...EMPTY } as Record<RunField, string>;
  for (const field of RUN_FIELDS) {
    const value = saved[field.name];
    if (value !== undefined) out[field.name] = String(value);
  }
  return out as Omit<SettingsValues, "theme">;
}

function fromForm(values: SettingsValues): RunDefaults {
  const out: Record<string, string | number> = {};
  for (const field of RUN_FIELDS) {
    const raw = values[field.name];
    if (raw !== "none") out[field.name] = field.numeric ? Number(raw) : raw;
  }
  return out as RunDefaults;
}

function RunDefaultField({ control, field: spec }: { control: Control<SettingsValues>; field: (typeof RUN_FIELDS)[number] }) {
  return (
    <FormField
      control={control}
      name={spec.name}
      render={({ field }) => (
        <FormItem>
          <FormLabel>{spec.label}</FormLabel>
          {/* Same guard as ChoiceField: without it, form.reset after load blanked saved values. */}
          <Select onValueChange={ignoreEmptySelect(field.onChange)} value={toSelectValue(field.value)}>
            <FormControl>
              <SelectTrigger className="w-72">
                <SelectValue />
              </SelectTrigger>
            </FormControl>
            <SelectContent>
              <SelectItem value="none">No default (use guidance)</SelectItem>
              {spec.choices.map((c) => (
                <SelectItem key={String(c.value)} value={String(c.value)}>
                  {c.label}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          <FormDescription>Guidance: {String(spec.guidance)}.</FormDescription>
          <FormMessage />
        </FormItem>
      )}
    />
  );
}

export function SettingsForm() {
  const [submitting, setSubmitting] = useState(false);
  // next-themes owns the theme; the radio group is a view onto it.
  const { setTheme, theme } = useTheme();
  const hydratedRef = useRef(false);
  const form = useForm<SettingsValues>({ resolver: zodResolver(settingsSchema), defaultValues: EMPTY });

  useEffect(() => {
    if (hydratedRef.current || theme === undefined) return;
    hydratedRef.current = true;
    form.reset({ ...toForm(loadRunDefaults()), theme: normalizeTheme(theme) });
  }, [form, theme]);

  const onSubmit = (values: SettingsValues) => {
    setSubmitting(true);
    setTheme(values.theme);
    const stored = saveRunDefaults(fromForm(values));
    setSubmitting(false);
    if (stored) {
      toast.success("Preferences saved in this browser", {
        description: "Theme is applied now. Run defaults pre-select the run form on dataset pages.",
      });
    } else {
      toast.warning("Theme applied; run defaults not stored", {
        description: "Your browser blocked local storage, so the run defaults won't persist.",
      });
    }
  };

  return (
    <Form {...form}>
      <form onSubmit={form.handleSubmit(onSubmit)} className="space-y-6">
        <Card>
          <CardHeader className="border-b border-border py-4 px-5">
            <CardTitle className="card-title">Appearance</CardTitle>
          </CardHeader>
          <CardContent className="p-5">
            <FormField
              control={form.control}
              name="theme"
              render={({ field }) => (
                <FormItem>
                  <FormLabel>Theme</FormLabel>
                  <FormControl>
                    <RadioGroup onValueChange={field.onChange} value={field.value} className="flex gap-6">
                      {THEME_OPTIONS.map((t) => (
                        <label key={t} className="flex items-center gap-2 text-sm capitalize cursor-pointer">
                          <RadioGroupItem value={t} />
                          {t}
                        </label>
                      ))}
                    </RadioGroup>
                  </FormControl>
                  <FormDescription>Applied when you save. The header toggle changes it too.</FormDescription>
                  <FormMessage />
                </FormItem>
              )}
            />
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="border-b border-border py-4 px-5">
            <CardTitle className="card-title">Run-form defaults</CardTitle>
          </CardHeader>
          <CardContent className="p-5 space-y-5">
            <p className="text-sm text-muted-foreground">
              Values you pick here pre-select the train and benchmark form on a dataset page.
              A field left on &quot;No default&quot; pre-selects its guidance value instead.
            </p>
            {RUN_FIELDS.map((spec) => (
              <RunDefaultField key={spec.name} control={form.control} field={spec} />
            ))}
          </CardContent>
        </Card>

        <div className="flex items-center justify-end gap-2">
          <Button type="button" variant="outline" onClick={() => form.reset({ ...EMPTY, theme: form.getValues("theme") })}>
            Clear run defaults
          </Button>
          <Button type="submit" disabled={submitting}>
            {submitting ? "Saving..." : "Save changes"}
          </Button>
        </div>
      </form>
    </Form>
  );
}
