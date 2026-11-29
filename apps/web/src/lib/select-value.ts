/**
 * Glue between a Radix `<Select>` and a react-hook-form field.
 *
 * Radix fires `onValueChange("")` from its hidden native select while the
 * controlled value changes under it (for example on `form.reset` right after
 * hydration). Passed straight to `field.onChange`, that wiped values that were
 * just loaded and left the trigger blank. No choice in this app is the empty
 * string, so dropping it loses nothing.
 */

export function ignoreEmptySelect(onChange: (value: string) => void): (value: string) => void {
  return (value) => {
    if (value !== "") onChange(value);
  };
}

/** The Select stays controlled: always a string, "" for unset (never undefined). */
export function toSelectValue(value: unknown): string {
  return value === undefined || value === null ? "" : String(value);
}
