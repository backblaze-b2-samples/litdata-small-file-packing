"use client";

import type { Control, FieldPath, FieldValues } from "react-hook-form";

import { FormControl, FormDescription, FormField, FormItem, FormLabel, FormMessage } from "@/components/ui/form";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import type { Choice } from "@/lib/form-options";

/**
 * A finite-choice field: a Select, never free text. The safe default appears
 * as the placeholder ("Guidance: 16MB"), not as a selected value.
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
          <Select onValueChange={field.onChange} value={field.value || undefined}>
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
