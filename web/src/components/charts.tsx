import {
  Bar, BarChart, CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Scatter,
  ScatterChart, Tooltip, XAxis, YAxis, ZAxis, Legend, Cell, LabelList,
} from "recharts";
import type { ActivityPoint, RiskRow } from "../lib/types";
import { enumLabel as titleCase } from "../lib/format";

const AXIS = { stroke: "#94a3b8", fontSize: 11.5, tickLine: false, axisLine: false } as const;
const GRID = { stroke: "#eef2f6", vertical: false } as const;
const TOOLTIP = {
  contentStyle: { borderRadius: 8, border: "1px solid #e2e8f0", fontSize: 12.5, boxShadow: "0 4px 12px rgb(15 23 42 / 0.08)" },
  labelStyle: { color: "#0f172a", fontWeight: 600, marginBottom: 4 },
  cursor: { fill: "rgba(148, 163, 184, 0.12)" },
} as const;

/** Status colours: verdicts are states, so they use the reserved status hues (always with a legend label). */
export const VERDICT_COLORS: Record<string, string> = {
  COMPLIANT: "#15803d",
  NON_COMPLIANT: "#dc3c3d",
  REVIEW_REQUIRED: "#f2a600",
  INCONCLUSIVE: "#94a3b8",
};
export const SEVERITY_COLORS: Record<string, string> = {
  CRITICAL: "#b91c1c", HIGH: "#ea580c", MEDIUM: "#f2a600", LOW: "#2370cd", INFO: "#94a3b8",
};
export const RISK_COLORS: Record<string, string> = {
  High: "#dc3c3d", Elevated: "#ea580c", Moderate: "#f2a600", Low: "#15803d",
};

export function ActivityChart({ data, height = 240 }: { data: ActivityPoint[]; height?: number }) {
  const rows = data.map((d) => ({ ...d, label: new Date(d.date).toLocaleDateString("en-IN", { day: "2-digit", month: "short" }) }));
  const keys = ["COMPLIANT", "NON_COMPLIANT", "REVIEW_REQUIRED", "INCONCLUSIVE"] as const;
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={rows} margin={{ top: 8, right: 4, bottom: 0, left: -18 }} barCategoryGap="22%">
        <CartesianGrid {...GRID} />
        <XAxis dataKey="label" {...AXIS} interval="preserveStartEnd" minTickGap={24} />
        <YAxis {...AXIS} allowDecimals={false} />
        <Tooltip {...TOOLTIP} formatter={(v, n) => [v, titleCase(String(n))]} />
        <Legend iconType="square" iconSize={9} wrapperStyle={{ fontSize: 12, paddingTop: 6 }} formatter={(v) => <span className="text-slate-600">{titleCase(String(v))}</span>} />
        {keys.map((k, i) => (
          <Bar key={k} dataKey={k} stackId="a" fill={VERDICT_COLORS[k]} stroke="#fff" strokeWidth={1}
            radius={i === keys.length - 1 ? [3, 3, 0, 0] : 0} maxBarSize={22} />
        ))}
      </BarChart>
    </ResponsiveContainer>
  );
}

/** Ranked horizontal bars for a single measure; values are labelled directly. */
export function RankedBars({ data, height, color = "#2370cd", valueSuffix = "" }: {
  data: { label: string; value: number; sub?: string }[]; height?: number; color?: string; valueSuffix?: string;
}) {
  const h = height ?? Math.max(120, data.length * 34 + 16);
  return (
    <ResponsiveContainer width="100%" height={h}>
      <BarChart data={data} layout="vertical" margin={{ top: 0, right: 44, bottom: 0, left: 0 }} barCategoryGap={8}>
        <XAxis type="number" hide />
        <YAxis type="category" dataKey="label" width={250} {...AXIS} tick={{ fill: "#334155", fontSize: 12 }} />
        <Tooltip {...TOOLTIP} formatter={(v) => [`${v}${valueSuffix}`, "Count"]} labelFormatter={(l, p) => p?.[0]?.payload?.sub ?? l} />
        <Bar dataKey="value" fill={color} radius={[0, 4, 4, 0]} maxBarSize={18}>
          <LabelList dataKey="value" position="right" style={{ fill: "#334155", fontSize: 12 }} formatter={(v) => `${v}${valueSuffix}`} />
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

/** Proportional bar list: label, count and share. Clearer than a pie for few categories. */
export function Distribution({ items, colors, labels }: {
  items: { key: string; count: number }[]; colors?: Record<string, string>; labels?: Record<string, string>;
}) {
  const total = items.reduce((s, i) => s + i.count, 0) || 1;
  return (
    <ul className="space-y-3">
      {items.map((i) => {
        const pct = (100 * i.count) / total;
        return (
          <li key={i.key}>
            <div className="mb-1 flex items-center justify-between text-[12.5px]">
              <span className="flex items-center gap-2 text-slate-700">
                <span className="size-2.5 rounded-sm" style={{ background: colors?.[i.key] ?? "#2370cd" }} />
                {labels?.[i.key] ?? titleCase(i.key)}
              </span>
              <span className="tnum text-slate-500"><span className="font-medium text-slate-900">{i.count}</span> · {pct.toFixed(0)}%</span>
            </div>
            <div className="h-2 overflow-hidden rounded-full bg-slate-100">
              <div className="h-full rounded-full" style={{ width: `${pct}%`, background: colors?.[i.key] ?? "#2370cd" }} />
            </div>
          </li>
        );
      })}
    </ul>
  );
}

export function ScoreHistory({ data, height = 220 }: { data: { created_at: string; compliance_score: number; reference: string }[]; height?: number }) {
  const rows = data.map((d) => ({ ...d, label: new Date(d.created_at).toLocaleDateString("en-IN", { day: "2-digit", month: "short" }) }));
  return (
    <ResponsiveContainer width="100%" height={height}>
      <LineChart data={rows} margin={{ top: 8, right: 12, bottom: 0, left: -18 }}>
        <CartesianGrid {...GRID} />
        <XAxis dataKey="label" {...AXIS} />
        <YAxis domain={[0, 100]} {...AXIS} />
        <ReferenceLine y={80} stroke="#cbd5e1" strokeDasharray="4 4" />
        <Tooltip {...TOOLTIP} formatter={(v) => [`${Number(v).toFixed(1)} / 100`, "Indicator"]} labelFormatter={(_, p) => p?.[0]?.payload?.reference ?? ""} />
        <Line type="monotone" dataKey="compliance_score" stroke="#2370cd" strokeWidth={2} dot={{ r: 4, fill: "#2370cd", stroke: "#fff", strokeWidth: 2 }} />
      </LineChart>
    </ResponsiveContainer>
  );
}

export function PlausibilityHistogram({ bins, threshold, height = 240, labels }: {
  bins: Record<string, number[]>; threshold: number; height?: number; labels: Record<string, string>;
}) {
  const keys = Object.keys(bins);
  const colors = ["#2370cd", "#f47230"];
  const rows = Array.from({ length: 20 }, (_, i) => {
    const row: Record<string, number | string> = { bucket: `${i * 5}`, x: i * 5 };
    keys.forEach((k) => (row[k] = bins[k][i] ?? 0));
    return row;
  });
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={rows} margin={{ top: 16, right: 8, bottom: 0, left: -18 }} barGap={1} barCategoryGap="12%">
        <CartesianGrid {...GRID} />
        <XAxis dataKey="bucket" {...AXIS} tickFormatter={(v) => `${v}%`} interval={1} />
        <YAxis {...AXIS} allowDecimals={false} />
        <Tooltip {...TOOLTIP} labelFormatter={(l) => `Plausibility ${l}–${Number(l) + 5}%`} formatter={(v, n) => [v, labels[String(n)] ?? n]} />
        <Legend iconType="square" iconSize={9} wrapperStyle={{ fontSize: 12 }} formatter={(v) => <span className="text-slate-600">{labels[String(v)] ?? v}</span>} />
        <ReferenceLine x={`${Math.round((threshold * 100) / 5) * 5}`} stroke="#0f172a" strokeDasharray="4 3"
          label={{ value: "Reliability gate", position: "top", fill: "#334155", fontSize: 11 }} />
        {keys.map((k, i) => <Bar key={k} dataKey={k} fill={colors[i % 2]} radius={[3, 3, 0, 0]} />)}
      </BarChart>
    </ResponsiveContainer>
  );
}

export function GroupedBars({ data, series, height = 240 }: {
  data: Record<string, string | number>[]; series: { key: string; label: string; color: string }[]; height?: number;
}) {
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={data} margin={{ top: 18, right: 8, bottom: 0, left: -18 }} barGap={4} barCategoryGap="28%">
        <CartesianGrid {...GRID} />
        <XAxis dataKey="metric" {...AXIS} tick={{ fill: "#334155", fontSize: 12 }} />
        <YAxis domain={[0, 100]} {...AXIS} tickFormatter={(v) => `${v}%`} />
        <Tooltip {...TOOLTIP} formatter={(v, n) => [`${Number(v).toFixed(1)}%`, series.find((s) => s.key === n)?.label ?? n]} />
        <Legend iconType="square" iconSize={9} wrapperStyle={{ fontSize: 12 }} formatter={(v) => <span className="text-slate-600">{series.find((s) => s.key === v)?.label ?? v}</span>} />
        {series.map((s) => (
          <Bar key={s.key} dataKey={s.key} fill={s.color} radius={[3, 3, 0, 0]} maxBarSize={40}>
            <LabelList dataKey={s.key} position="top" style={{ fill: "#334155", fontSize: 11 }} formatter={(v) => `${Math.round(Number(v))}%`} />
          </Bar>
        ))}
      </BarChart>
    </ResponsiveContainer>
  );
}

export function RiskMap({ rows, height = 320 }: { rows: RiskRow[]; height?: number }) {
  return (
    <ResponsiveContainer width="100%" height={height}>
      <ScatterChart margin={{ top: 12, right: 16, bottom: 18, left: -8 }}>
        <CartesianGrid stroke="#eef2f6" />
        <XAxis type="number" dataKey="avg_score" name="Mean indicator" domain={[0, 100]} {...AXIS}
          label={{ value: "Mean compliance indicator", position: "insideBottom", offset: -10, fill: "#64748b", fontSize: 11.5 }} />
        <YAxis type="number" dataKey="findings_per_inspection" name="Findings / inspection" {...AXIS}
          label={{ value: "Findings per inspection", angle: -90, position: "insideLeft", offset: 18, fill: "#64748b", fontSize: 11.5 }} />
        <ZAxis type="number" dataKey="inspections" range={[90, 420]} />
        <Tooltip {...TOOLTIP} cursor={{ strokeDasharray: "3 3" }} content={({ payload }) => {
          const r = payload?.[0]?.payload as RiskRow | undefined;
          if (!r) return null;
          return (
            <div className="rounded-lg border border-slate-200 bg-white px-3 py-2 text-[12.5px] shadow-md">
              <div className="font-semibold text-slate-900">{r.entity}</div>
              <div className="text-slate-600">Risk {r.risk_score} ({r.risk_band}) · {r.inspections} inspection(s)</div>
              <div className="text-slate-600">Mean indicator {r.avg_score} · {r.findings_per_inspection} findings / inspection</div>
            </div>
          );
        }} />
        <Scatter data={rows}>
          {rows.map((r) => <Cell key={r.entity} fill={RISK_COLORS[r.risk_band]} fillOpacity={0.85} stroke="#fff" strokeWidth={2} />)}
        </Scatter>
      </ScatterChart>
    </ResponsiveContainer>
  );
}

export function ComponentBars({ data }: { data: { label: string; value: number }[] }) {
  return (
    <div className="space-y-3.5">
      {data.map((d) => (
        <div key={d.label}>
          <div className="mb-1 flex justify-between text-[12.5px]">
            <span className="text-slate-700">{d.label}</span>
            <span className="tnum font-medium text-slate-900">{d.value.toFixed(0)}<span className="text-slate-400"> / 100</span></span>
          </div>
          <div className="h-2 overflow-hidden rounded-full bg-slate-100">
            <div className="h-full rounded-full" style={{ width: `${d.value}%`, background: d.value >= 80 ? "#15803d" : d.value >= 50 ? "#d97706" : "#dc2626" }} />
          </div>
        </div>
      ))}
    </div>
  );
}
