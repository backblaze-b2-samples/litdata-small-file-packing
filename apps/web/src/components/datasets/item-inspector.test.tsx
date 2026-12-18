import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { expect, it, vi } from "vitest";

import { ItemInspector } from "./item-inspector";

vi.mock("@/lib/queries", () => ({
  useItem: () => ({
    data: {
      position: 0, index: 2, label: null, frame_png_base64: "cG5n", lidar_xy: [], telemetry: {},
      episode: "robot_desk/fold_cloth/episode", step: 0, task: "fold the cloth",
      source_url: "https://rail-berkeley.github.io/bridgedata/",
      license_url: "https://creativecommons.org/licenses/by/4.0/",
      raw_uri: "raw/images0/im_0.jpg", packed_uri: "v1/chunk-0-0.bin",
      sha256: "0".repeat(64), checksum_ok: true,
    },
  }),
}));

it("renders the frame, its provenance, and dataset-relative paths", () => {
  const markup = renderToStaticMarkup(createElement(ItemInspector, { datasetId: "bridge", version: 1, itemCount: 3 }));
  for (const text of [
    "data:image/png;base64,cG5n", "Camera frame of item 2 at position 0",
    "robot_desk/fold_cloth/episode", "fold the cloth", ">0</dd>",
    'href="https://rail-berkeley.github.io/bridgedata/"',
    'href="https://creativecommons.org/licenses/by/4.0/"',
    "raw/images0/im_0.jpg", "v1/chunk-0-0.bin", "0".repeat(64),
  ]) {
    expect(markup).toContain(text);
  }
  expect(markup).not.toContain("Top-down lidar scatter");
});
