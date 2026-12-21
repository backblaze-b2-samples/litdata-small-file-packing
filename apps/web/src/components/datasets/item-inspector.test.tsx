import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { expect, it, vi } from "vitest";

import { ItemInspector } from "./item-inspector";

vi.mock("@/lib/queries", () => ({
  useItem: () => ({
    data: {
      position: 0, index: 2,
      episode: "bridge-shard#4", step: 0,
      cameras: [{ slot: 0, frame_png_base64: "cG5n" }, { slot: 2, frame_png_base64: "Y2Ft" }],
      instruction: "fold the cloth", shard: "bridge-shard", record: 4,
      state: [0, 1, 2, 3, 4, 5, 6], action: [6, 5, 4, 3, 2, 1, 0],
      source_url: "https://rail-berkeley.github.io/bridgedata/",
      license_url: "https://creativecommons.org/licenses/by/4.0/",
      raw_uri: "raw/00000/00004/0000/step.json", packed_uri: "v1/chunk-0-0.bin",
      sha256: "0".repeat(64), checksum_ok: true,
    },
  }),
}));

it("renders kept cameras, step metadata, attribution, and dataset-relative paths", () => {
  const markup = renderToStaticMarkup(createElement(ItemInspector, { datasetId: "bridge", version: 1, itemCount: 3 }));
  for (const text of [
    "data:image/png;base64,cG5n", "Camera 0 view of step 0",
    "bridge-shard#4", "fold the cloth", ">0</dd>",
    "Camera 0", "Camera 2", "data:image/png;base64,Y2Ft",
    "Source shard", "Source record", "State", "Action",
    "0, 1, 2, 3, 4, 5, 6", "6, 5, 4, 3, 2, 1, 0",
    'href="https://rail-berkeley.github.io/bridgedata/"',
    'href="https://creativecommons.org/licenses/by/4.0/"',
    "raw/00000/00004/0000/step.json", "v1/chunk-0-0.bin", "0".repeat(64),
  ]) {
    expect(markup).toContain(text);
  }
  expect(markup).not.toContain("Camera 1");
  expect(markup).not.toContain("Camera 3");
});
