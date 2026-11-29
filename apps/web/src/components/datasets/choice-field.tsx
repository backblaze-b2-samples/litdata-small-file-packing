"use client";

import type { Control, FieldPath, FieldValues } from "react-hook-form";

import { FormControl, FormDescription, FormField, FormItem, FormLabel, FormMessage } from "@/components/ui/form";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import type { Choice } from "@/lib/form-options";
import { ignoreEmptySelect, toSelectValue } from "@/lib/select-value";

/**
 * A finite-choice field: a Select, never free text. Forms start it on a real
 * value (Settings default or guidance); the "Guidance: ..." placeholder only
 * shows if the value is ever empty.
 *
 * The Select stays controlled and ignores Radix's empty onValueChange; see
 * `lib/select-value.ts`.
 */
export function ChoiceField<T extends FieldValues>({
  control,
  name,
  label,
  choices,
  guidance,
  description,
  className = "w-full",
}: {
  control: Control<T>;
  name: FieldPath<T>;
  label: string;
  choices: Choice<string | number>[];
  guidance?: string;
  description?: string;
  className?: string;
}) {
  return (
    <FormField
      control={control}
      name={name}
      render={({ field }) => (
        <FormItem>
          <FormLabel>{label}</FormLabel>
          <Select onValueChange={ignoreEmptySelect(field.onChange)} value={toSelectValue(field.value)}>
            <FormControl>
              <SelectTrigger className={className}>
                <SelectValue placeholder={guidance ? `Guidance: ${guidance}` : "Choose..."} />
              </SelectTrigger>
            </FormControl>
            <SelectContent>
              {choices.map((c) => (
                <SelectItem key={String(c.value)} value={String(c.value)}>
                  {c.label}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          {description && <FormDescription>{description}</FormDescription>}
          <FormMessage />
        </FormItem>
      )}
    />
  );
}
