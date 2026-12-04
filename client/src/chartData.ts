// Turns the agent's "data" rows into what a chart needs: one category column (x axis or
// bar labels) and up to four measures that share one axis.
//
// One axis means one kind of quantity at one scale:
//  * identifier-like numbers (week ids, years, ranks, day counts) are never plotted;
//  * money, percentages and counts are never mixed on one axis;
//  * a measure under 1/25 of the largest would flatten, so it stays in the table.

import type { Row } from "./api";

export const MAX_SERIES = 4;
const SCALE_RATIO = 25;

const IDENTIFIER = /^(.*_)?(id|wk|wm_yr_wk|week|year|yr|month|day|days|wday|mday|d_num|d|rank|n|num)$/i;
const PERCENT = /(pct|percent|share|rate|lift|growth)/i;
const MONEY = /(revenue|^rev_|_rev$|_rev_|^rev$|usd|dollar|price|amount|cost|sales_value)/i;

type Kind = "percent" | "money" | "count";

function kind(col: string): Kind {
  if (PERCENT.test(col)) return "percent";
  if (MONEY.test(col)) return "money";
  return "count";
}

export interface ChartShape {
  category: string | null;
  series: string[];
  omitted: string[];
}

export function columns(rows: Row[]): string[] {
  const seen: string[] = [];
  for (const row of rows) for (const key of Object.keys(row)) if (!seen.includes(key)) seen.push(key);
  return seen;
}

function isNumeric(rows: Row[], col: string): boolean {
  let any = false;
  for (const row of rows) {
    const v = row[col];
    if (v === null || v === undefined) continue;
    if (typeof v !== "number" || !Number.isFinite(v)) return false;
    any = true;
  }
  return any;
}

export function chartShape(rows: Row[]): ChartShape {
  const cols = columns(rows);
  const numeric = cols.filter((c) => isNumeric(rows, c));
  const measures = numeric.filter((c) => !IDENTIFIER.test(c));
  // category: the first text/date column, else a numeric identifier (e.g. a year)
  const category = cols.find((c) => !numeric.includes(c)) ?? numeric.find((c) => IDENTIFIER.test(c)) ?? null;
  if (!measures.length) return { category, series: [], omitted: [] };

  const first = kind(measures[0]);
  const sameKind = measures.filter((c) => kind(c) === first);
  const peak = (c: string) => Math.max(...rows.map((r) => Math.abs(Number(r[c] ?? 0))));
  const largest = Math.max(0, ...sameKind.map(peak));
  const sameScale = sameKind.filter((c) => largest === 0 || peak(c) * SCALE_RATIO >= largest);
  const series = sameScale.slice(0, MAX_SERIES);
  return { category, series, omitted: measures.filter((c) => !series.includes(c)) };
}

export function label(col: string): string {
  return col.replace(/_/g, " ");
}

const full = new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 });
const compact = new Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 1 });

export function formatValue(v: unknown): string {
  if (typeof v === "number") return full.format(v);
  if (v === null || v === undefined) return "";
  return String(v);
}

export function formatTick(v: unknown): string {
  return typeof v === "number" ? compact.format(v) : String(v);
}
