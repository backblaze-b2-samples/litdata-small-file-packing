import { describe, expect, it } from "vitest";

import { ignoreEmptySelect, toSelectValue } from "@/lib/select-value";

describe("ignoreEmptySelect", () => {
  it("drops the empty value Radix fires while a controlled value changes under it", () => {
    const seen: string[] = [];
    const onChange = ignoreEmptySelect((v) => seen.push(v));
    onChange("");
    onChange("128");
    onChange("");
    expect(seen).toEqual(["128"]);
  });
});

describe("toSelectValue", () => {
  it("keeps the Select controlled: a string always, empty for unset", () => {
    expect(toSelectValue(undefined)).toBe("");
    expect(toSelectValue(null)).toBe("");
    expect(toSelectValue(0)).toBe("0");
    expect(toSelectValue("none")).toBe("none");
  });
});
