import { useState } from "react";
import {
  Bar, BarChart, CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import type { AnswerType, Row } from "../api";
import { chartShape, formatTick, formatValue, label } from "../chartData";
import { DataTable } from "./DataTable";

const SERIES_COLORS = ["var(--series-1)", "var(--series-2)", "var(--series-3)", "var(--series-4)"];
const CHART_TYPES: AnswerType[] = ["bar_chart", "grouped_bar_chart", "line_chart"];

interface TooltipProps {
  active?: boolean;
  label?: unknown;
  payload?: readonly { name?: unknown; value?: unknown; color?: string; dataKey?: unknown }[];
}

function ChartTooltip({ active, label: heading, payload }: TooltipProps) {
  if (!active || !payload?.length) return null;
  return (
    <div className="chart-tooltip">
      <div className="chart-tooltip-title">{String(heading ?? "")}</div>
      {payload.map((p) => (
        <div className="chart-tooltip-row" key={String(p.dataKey)}>
          <span className="swatch" style={{ background: p.color }} />
          <span className="chart-tooltip-name">{label(String(p.name ?? p.dataKey))}</span>
          <span className="chart-tooltip-value">{formatValue(p.value)}</span>
        </div>
      ))}
    </div>
  );
}

function Legend({ series }: { series: string[] }) {
  if (series.length < 2) return null;
  return (
    <ul className="legend" aria-label="Legend">
      {series.map((s, i) => (
        <li key={s}>
          <span className="swatch" style={{ background: SERIES_COLORS[i] }} />
          {label(s)}
        </li>
      ))}
    </ul>
  );
}

export function AnswerChart({ type, rows }: { type: AnswerType; rows: Row[] }) {
  const shape = chartShape(rows);
  const drawable = CHART_TYPES.includes(type) && shape.category !== null && shape.series.length > 0;
  const [view, setView] = useState<"chart" | "table">(drawable ? "chart" : "table");
  if (!rows.length) return null;

  const axisTick = { fill: "var(--text-secondary)", fontSize: 12 };
  const tooltip = (
    <Tooltip
      cursor={{ fill: "var(--hover-wash)", stroke: "var(--axis)" }}
      content={(p) => <ChartTooltip active={p.active} label={p.label} payload={p.payload} />}
    />
  );
  const longLabels = shape.category !== null &&
    (rows.length > 8 || rows.some((r) => String(r[shape.category!]).length > 12));
  const height = type !== "line_chart" && longLabels ? Math.max(220, rows.length * 32 + 40) : 280;

  let chart = null;
  if (drawable && type === "line_chart") {
    chart = (
      <LineChart data={rows} margin={{ top: 8, right: 16, bottom: 4, left: 4 }}>
        <CartesianGrid vertical={false} stroke="var(--grid)" />
        <XAxis dataKey={shape.category!} tick={axisTick} tickLine={false} axisLine={{ stroke: "var(--axis)" }}
          minTickGap={24} />
        <YAxis tick={axisTick} tickFormatter={formatTick} tickLine={false} axisLine={false} width={56} />
        {tooltip}
        {shape.series.map((s, i) => (
          <Line key={s} dataKey={s} name={s} type="monotone" stroke={SERIES_COLORS[i]} strokeWidth={2}
            dot={rows.length <= 40 ? { r: 4, strokeWidth: 2, stroke: "var(--surface)" } : false}
            activeDot={{ r: 5, strokeWidth: 2, stroke: "var(--surface)" }} isAnimationActive={false} />
        ))}
      </LineChart>
    );
  } else if (drawable && longLabels) {
    chart = (
      <BarChart data={rows} layout="vertical" barGap={2} margin={{ top: 4, right: 16, bottom: 4, left: 4 }}>
        <CartesianGrid horizontal={false} stroke="var(--grid)" />
        <XAxis type="number" tick={axisTick} tickFormatter={formatTick} tickLine={false} axisLine={false} />
        <YAxis type="category" dataKey={shape.category!} tick={axisTick} tickLine={false}
          axisLine={{ stroke: "var(--axis)" }} width={120} interval={0} />
        {tooltip}
        {shape.series.map((s, i) => (
          <Bar key={s} dataKey={s} name={s} fill={SERIES_COLORS[i]} radius={[0, 4, 4, 0]}
            maxBarSize={22} isAnimationActive={false} />
        ))}
      </BarChart>
    );
  } else if (drawable) {
    chart = (
      <BarChart data={rows} barGap={2} margin={{ top: 8, right: 16, bottom: 4, left: 4 }}>
        <CartesianGrid vertical={false} stroke="var(--grid)" />
        <XAxis dataKey={shape.category!} tick={axisTick} tickLine={false} axisLine={{ stroke: "var(--axis)" }}
          interval={0} />
        <YAxis tick={axisTick} tickFormatter={formatTick} tickLine={false} axisLine={false} width={56} />
        {tooltip}
        {shape.series.map((s, i) => (
          <Bar key={s} dataKey={s} name={s} fill={SERIES_COLORS[i]} radius={[4, 4, 0, 0]}
            maxBarSize={48} isAnimationActive={false} />
        ))}
      </BarChart>
    );
  }

  return (
    <section className="answer-data">
      {chart && (
        <div className="view-toggle" role="tablist" aria-label="Show as">
          {(["chart", "table"] as const).map((v) => (
            <button key={v} role="tab" aria-selected={view === v} className={view === v ? "active" : ""}
              onClick={() => setView(v)}>
              {v === "chart" ? "Chart" : "Table"}
            </button>
          ))}
        </div>
      )}
      {chart && view === "chart" ? (
        <figure className="chart">
          {shape.series.length === 1 && <figcaption>{label(shape.series[0])}</figcaption>}
          <Legend series={shape.series} />
          <div style={{ height }}>
            <ResponsiveContainer width="100%" height="100%">{chart}</ResponsiveContainer>
          </div>
          {shape.omitted.length > 0 && (
            <p className="chart-note">
              Not plotted on this axis: {shape.omitted.map(label).join(", ")}. See the table.
            </p>
          )}
        </figure>
      ) : (
        <DataTable rows={rows} />
      )}
    </section>
  );
}
