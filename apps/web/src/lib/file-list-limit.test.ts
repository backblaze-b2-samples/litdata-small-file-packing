import { describe, expect, it } from "vitest";
import {
  FILE_LIST_LIMIT,
  fileListTruncationNotice,
  folderCrumbs,
  folderLabel,
} from "@/lib/file-list-limit";

describe("fileListTruncationNotice", () => {
  it("stays silent when the list is not truncated", () => {
    expect(fileListTruncationNotice(12, 12)).toBeNull();
    expect(fileListTruncationNotice(0, 0)).toBeNull();
    expect(fileListTruncationNotice(99, 12808)).toBeNull();
  });

  it("names both counts when the bucket holds more than the page", () => {
    const notice = fileListTruncationNotice(100, 12808);
    expect(notice).toContain("100");
    expect(notice).toContain("12,808");
    expect(notice).not.toContain("everything");
  });

  it("still admits the cap when the bucket total is unknown", () => {
    const notice = fileListTruncationNotice(100, undefined);
    expect(notice).toContain("100 most recent");
  });

  it("does not claim a bigger total than it can prove", () => {
    // Stats can lag the list (30s cache) and report a smaller number.
    const notice = fileListTruncationNotice(100, 42);
    expect(notice).toBe(fileListTruncationNotice(100, undefined));
  });

  it("honours a non-default limit", () => {
    expect(fileListTruncationNotice(50, 500, 100)).toBeNull();
    expect(fileListTruncationNotice(50, 500, 50)).toContain("500");
  });

  it("matches the limit the API defaults to", () => {
    expect(FILE_LIST_LIMIT).toBe(100);
  });
});

describe("fileListTruncationNotice with a folder", () => {
  it("names the folder and points at its subfolders instead of the bucket total", () => {
    const notice = fileListTruncationNotice(100, 43704, 100, "litdata/raw/");
    expect(notice).toContain("litdata/raw/");
    expect(notice).not.toContain("43,704");
    expect(notice).toMatch(/subfolder/i);
  });

  it("no longer tells the user older objects are unreachable", () => {
    expect(fileListTruncationNotice(100, 43704)).not.toMatch(/aren't listed yet/);
    expect(fileListTruncationNotice(100, 43704)).toMatch(/folder/i);
  });
});

describe("folderCrumbs", () => {
  it("splits a prefix into clickable ancestors, root first", () => {
    expect(folderCrumbs("litdata/raw/fleet-r01/")).toEqual([
      { label: "litdata", prefix: "litdata/" },
      { label: "raw", prefix: "litdata/raw/" },
      { label: "fleet-r01", prefix: "litdata/raw/fleet-r01/" },
    ]);
    expect(folderCrumbs("")).toEqual([]);
  });

  it("labels a child folder by its last segment", () => {
    expect(folderLabel("litdata/raw/fleet-r01/")).toBe("fleet-r01");
  });
});
