import { describe, expect, it } from "vitest";

import { parsePosition } from "./item-position";

describe("parsePosition", () => {
  it("accepts whole numbers inside the range", () => {
    expect(parsePosition("0", 99)).toEqual({ ok: true, position: 0 });
    expect(parsePosition(" 42 ", 99)).toEqual({ ok: true, position: 42 });
    expect(parsePosition("99", 99)).toEqual({ ok: true, position: 99 });
  });

  it("rejects non-integers with an inline message", () => {
    for (const bad of ["1.5", "abc", "1e3", "0x10"]) {
      const r = parsePosition(bad, 99);
      expect(r.ok).toBe(false);
      if (!r.ok) expect(r.error).toMatch(/whole number/);
    }
  });

  it("rejects negative, empty and out-of-range values", () => {
    const neg = parsePosition("-3", 99);
    expect(neg.ok === false && neg.error).toMatch(/negative/);
    expect(parsePosition("", 99).ok).toBe(false);
    const high = parsePosition("100", 99);
    expect(high.ok === false && high.error).toMatch(/0 to 99/);
  });
});
