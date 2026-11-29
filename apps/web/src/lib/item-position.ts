/**
 * Validates the item inspector's position input. A position is LitData's
 * index into the packed chunks (packing order), a whole number from 0 to
 * item count - 1. Invalid input returns a message to show inline instead of
 * being clamped or ignored.
 */
export type PositionResult = { ok: true; position: number } | { ok: false; error: string };

export function parsePosition(draft: string, max: number): PositionResult {
  const text = draft.trim();
  if (text === "") return { ok: false, error: "Enter a position." };
  if (!/^-?\d+$/.test(text)) return { ok: false, error: "Enter a whole number, like 0 or 42." };
  const position = Number(text);
  if (position < 0) return { ok: false, error: "Positions start at 0; negative values are not allowed." };
  if (position > max) return { ok: false, error: `Enter a position from 0 to ${max.toLocaleString("en-US")}.` };
  return { ok: true, position };
}
