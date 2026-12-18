import type { ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import type { LegendPayload, TooltipContentProps } from "recharts";
import { describe, expect, it } from "vitest";

import { ChartContext, ChartLegendContent, ChartTooltipContent, type ChartConfig } from "./chart";

const series = [
  { key: "training", label: "Training loss", value: 1250, color: "#123456" },
  { key: "validation", label: "Validation loss", value: 2500, color: "#654321" },
];

const config: ChartConfig = Object.fromEntries(
  series.map(({ key, label, color }) => [key, { label, color }]),
);
const label = "Step 42";
const tooltipPayload: TooltipContentProps["payload"] = series.map(({ key, value, color }) => ({
  graphicalItemId: key,
  dataKey: key,
  name: key,
  value,
  color,
}));
const legendPayload: readonly LegendPayload[] = series.map(({ key, color }) => ({
  dataKey: key,
  value: key,
  color,
}));

function renderContent(content: ReactNode) {
  return renderToStaticMarkup(
    <ChartContext.Provider value={{ config }}>{content}</ChartContext.Provider>,
  );
}

describe("ChartTooltipContent", () => {
  it("renders the heading, configured series labels, formatted values, and colors", () => {
    const markup = renderContent(<ChartTooltipContent active label={label} payload={tooltipPayload} />);

    expect(markup).toContain(label);
    for (const item of series) {
      expect(markup).toContain(item.label);
      expect(markup).toContain(item.value.toLocaleString());
      expect(markup).toContain(`--color-bg:${item.color}`);
    }
  });

  it("hides the heading when hideLabel is set and still renders the series", () => {
    const markup = renderContent(<ChartTooltipContent active hideLabel label={label} payload={tooltipPayload} />);

    expect(markup).not.toContain(label);
    for (const item of series) {
      expect(markup).toContain(item.label);
    }
  });

  it("passes the complete tooltip payload to the value formatter", () => {
    const markup = renderContent(
      <ChartTooltipContent
        active
        payload={tooltipPayload}
        formatter={(value, name, _item, _index, payload) => `${name}: ${value} of ${payload.length} series`}
      />,
    );

    expect(markup).toContain("training: 1250 of 2 series");
    expect(markup).toContain("validation: 2500 of 2 series");
  });

  it("renders nothing for an empty payload", () => {
    expect(renderContent(<ChartTooltipContent active label={label} payload={[]} />)).toBe("");
  });
});

describe("ChartLegendContent", () => {
  it("renders configured series labels and swatch colors", () => {
    const markup = renderContent(<ChartLegendContent payload={legendPayload} />);

    for (const item of series) {
      expect(markup).toContain(item.label);
      expect(markup).toContain(`background-color:${item.color}`);
    }
  });

  it("renders nothing for an empty payload", () => {
    expect(renderContent(<ChartLegendContent payload={[]} />)).toBe("");
  });
});
