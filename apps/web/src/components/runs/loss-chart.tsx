"use client";

import { CartesianGrid, Line, LineChart, XAxis, YAxis } from "recharts";
import type { LossPoint } from "@litdata-small-file-packing/shared";

import { type ChartConfig, ChartContainer, ChartTooltip, ChartTooltipContent } from "@/components/ui/chart";

const chartConfig = {
  loss: { label: "Loss", color: "var(--chart-1)" },
} satisfies ChartConfig;

/** Training loss per step (the API down-samples long runs to at most ~500 points). */
export function LossChart({ points, height = 240 }: { points: LossPoint[]; height?: number }) {
  return (
    <ChartContainer config={chartConfig} className="w-full" style={{ height }}>
      <LineChart data={points} margin={{ top: 8, right: 8, left: -8, bottom: 0 }}>
        <CartesianGrid vertical={false} strokeDasharray="3 3" stroke="var(--border)" />
        <XAxis dataKey="step" tickLine={false} axisLine={false} tickMargin={8} fontSize={11} />
        <YAxis tickLine={false} axisLine={false} tickMargin={6} fontSize={11} width={40} />
        <ChartTooltip content={<ChartTooltipContent labelFormatter={(_, p) => `Step ${p?.[0]?.payload?.step ?? ""}`} />} />
        <Line dataKey="loss" type="monotone" stroke="var(--color-loss)" strokeWidth={2} dot={false} isAnimationActive={false} />
      </LineChart>
    </ChartContainer>
  );
}
