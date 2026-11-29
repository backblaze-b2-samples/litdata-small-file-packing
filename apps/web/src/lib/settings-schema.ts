import { z } from "zod";

import { THEME_OPTIONS } from "@/lib/theme-preference";

/**
 * Validation for the Settings form (`components/settings/settings-form.tsx`).
 *
 * Run defaults are optional strings because each is a `<Select>` whose sentinel
 * value ("none") means "no saved default, pre-select the guidance value on the run form".
 */
const optionalChoice = (values: readonly string[]) =>
  z.union([z.literal("none"), z.enum(values as [string, ...string[]])]);

export const settingsSchema = z.object({
  theme: z.enum(THEME_OPTIONS),
  batch_size: optionalChoice(["32", "64", "128"]),
  num_workers: optionalChoice(["0", "2", "4"]),
  max_steps: optionalChoice(["50", "200", "1000"]),
  per_object_concurrency: optionalChoice(["8", "32", "64"]),
  benchmark_items: optionalChoice(["500", "2000", "all"]),
});

export type SettingsValues = z.infer<typeof settingsSchema>;
