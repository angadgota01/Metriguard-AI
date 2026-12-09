import { Link } from "react-router-dom";
import type { ReactNode } from "react";
import { Toggle } from "./ui";
import { DemoTag, ScoreInline, VerdictBadge } from "./status";
import { fmtDate } from "../lib/format";

export function DemoToggle({ value, onChange }: { value: boolean; onChange: (v: boolean) => void }) {
  return (
    <div className="rounded-md border border-slate-200 bg-white px-3 py-2 shadow-xs">
      <Toggle checked={value} onChange={onChange} label="Include demonstration data" />
    </div>
  );
}

export interface InspectionRowLike {
  id: number;
  reference: string;
  created_at: string;
  verdict: string;
  score?: number;
  compliance_score?: number;
  product: string;
  inspector?: string;
  location?: string;
  is_demo?: boolean;
}

export function InspectionTable({ rows, empty, compact }: { rows: InspectionRowLike[]; empty?: ReactNode; compact?: boolean }) {
  if (!rows.length) return <>{empty}</>;
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[720px] border-collapse">
        <thead>
          <tr>
            <th className="th">Reference</th>
            <th className="th">Product</th>
            <th className="th">Verdict</th>
            <th className="th">Indicator</th>
            {!compact && <th className="th">Location</th>}
            <th className="th">Officer</th>
            <th className="th">Date</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.id} className="hover:bg-slate-50/70">
              <td className="td whitespace-nowrap">
                <Link to={`/inspections/${r.id}`} className="link font-mono text-[12.5px]">{r.reference}</Link>
              </td>
              <td className="td">
                <div className="flex items-center gap-2">
                  <span className="font-medium text-slate-900">{r.product}</span>
                  {r.is_demo && <DemoTag />}
                </div>
              </td>
              <td className="td"><VerdictBadge verdict={r.verdict} /></td>
              <td className="td"><ScoreInline score={r.score ?? r.compliance_score ?? 0} /></td>
              {!compact && <td className="td max-w-[220px] truncate text-slate-600">{r.location || "—"}</td>}
              <td className="td whitespace-nowrap text-slate-600">{r.inspector || "—"}</td>
              <td className="td whitespace-nowrap text-slate-600">{fmtDate(r.created_at)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
