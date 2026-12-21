import { describe, expect, it } from "vitest";
import type { JobStatus } from "@litdata-small-file-packing/shared";

import { nextRunVersion, queueNote, runsEmptyCopy } from "./job-queue";

const base: JobStatus = {
  state: "queued",
  step: "waiting for the job worker",
  progress: 0,
  message: null,
  error: null,
  updated_at: "2026-11-29T00:00:00Z",
  queue_position: null,
  waiting_behind: null,
};

describe("queueNote", () => {
  it("names the queue position and links the running job", () => {
    const note = queueNote({
      ...base,
      queue_position: 2,
      waiting_behind: { kind: "run", id: "run-a", label: "train run on fleet v1" },
    });
    expect(note).toEqual({
      text: "2 jobs ahead in the single job worker",
      behind: { label: "train run on fleet v1", href: "/runs/run-a" },
    });
  });

  it("links a dataset job to its dataset page", () => {
    const note = queueNote({ ...base, queue_position: 1, waiting_behind: { kind: "dataset", id: "fleet", label: "pack fleet v2" } });
    expect(note?.text).toBe("1 job ahead in the single job worker");
    expect(note?.behind?.href).toBe("/datasets/fleet");
  });

  it("says nothing for running jobs or when the queue is unknown", () => {
    expect(queueNote({ ...base, state: "running", queue_position: 1 })).toBeNull();
    expect(queueNote(base)).toBeNull();
  });
});

describe("nextRunVersion", () => {
  it("offers the latest ready version once the dataset job succeeded", () => {
    expect(nextRunVersion({ ...base, state: "succeeded" }, [1, 2])).toBe(2);
  });

  it("offers nothing while a job runs or with no ready version", () => {
    expect(nextRunVersion({ ...base, state: "running" }, [1])).toBeNull();
    expect(nextRunVersion({ ...base, state: "succeeded" }, [])).toBeNull();
  });
});

describe("runsEmptyCopy", () => {
  it("points at the run panel on a dataset page and at datasets elsewhere", () => {
    expect(runsEmptyCopy(true).description).toMatch(/Run panel on this page/);
    expect(runsEmptyCopy(false)).toEqual({
      description: "Start a train or benchmark run from a dataset page.",
      action: { label: "Open datasets", href: "/datasets" },
    });
  });
});
