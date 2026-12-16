import {
  CheckCircle2, XCircle, HelpCircle, MinusCircle, AlertTriangle, CircleDot, ShieldCheck, Clock3,
  type LucideIcon,
} from "lucide-react";
import type { ReactNode } from "react";
import { cx } from "./ui";
import { titleCase } from "../lib/format";

type Tone = "green" | "red" | "amber" | "orange" | "blue" | "slate" | "violet";

const toneCls: Record<Tone, string> = {
  green: "bg-green-50 text-green-800 ring-green-600/20",
  red: "bg-red-50 text-red-800 ring-red-600/20",
  amber: "bg-amber-50 text-amber-800 ring-amber-600/25",
  orange: "bg-orange-50 text-orange-800 ring-orange-600/20",
  blue: "bg-blue-50 text-blue-800 ring-blue-600/20",
  slate: "bg-slate-100 text-slate-700 ring-slate-500/20",
  violet: "bg-violet-50 text-violet-800 ring-violet-600/20",
};

export function Badge({ tone = "slate", icon: Icon, children, className }: {
  tone?: Tone; icon?: LucideIcon; children: ReactNode; className?: string;
}) {
  return (
    <span className={cx("inline-flex items-center gap-1 whitespace-nowrap rounded-md px-2 py-0.5 text-[11.5px] font-medium ring-1 ring-inset", toneCls[tone], className)}>
      {Icon && <Icon className="size-3.5" strokeWidth={2} />}
      {children}
    </span>
  );
}

const VERDICT: Record<string, { tone: Tone; icon: LucideIcon; label: string }> = {
  COMPLIANT: { tone: "green", icon: CheckCircle2, label: "Compliant" },
  NON_COMPLIANT: { tone: "red", icon: XCircle, label: "Non-compliant" },
  REVIEW_REQUIRED: { tone: "amber", icon: HelpCircle, label: "Review required" },
  INCONCLUSIVE: { tone: "slate", icon: MinusCircle, label: "Inconclusive" },
};

export const verdictMeta = (v: string) => VERDICT[v] ?? { tone: "slate" as Tone, icon: CircleDot, label: titleCase(v) };

export function VerdictBadge({ verdict }: { verdict: string }) {
  const m = verdictMeta(verdict);
  return <Badge tone={m.tone} icon={m.icon}>{m.label}</Badge>;
}

const SEVERITY: Record<string, Tone> = { CRITICAL: "red", HIGH: "orange", MEDIUM: "amber", LOW: "blue", INFO: "slate" };

export function SeverityBadge({ severity }: { severity: string }) {
  return (
    <Badge tone={SEVERITY[severity] ?? "slate"}>
      <span className={cx("size-1.5 rounded-full", {
        "bg-red-600": severity === "CRITICAL", "bg-orange-500": severity === "HIGH", "bg-amber-500": severity === "MEDIUM",
        "bg-blue-500": severity === "LOW", "bg-slate-400": severity === "INFO",
      })} />
      {titleCase(severity)}
    </Badge>
  );
}

const RESULT: Record<string, { tone: Tone; icon: LucideIcon; label: string }> = {
  PASS: { tone: "green", icon: CheckCircle2, label: "Passed" },
  FAIL: { tone: "red", icon: XCircle, label: "Failed" },
  WARNING: { tone: "amber", icon: AlertTriangle, label: "For review" },
  REQUIRES_HUMAN_REVIEW: { tone: "amber", icon: HelpCircle, label: "For review" },
  NOT_APPLICABLE: { tone: "slate", icon: MinusCircle, label: "Not applicable" },
};

export function ResultBadge({ result }: { result: string }) {
  const m = RESULT[result] ?? { tone: "slate" as Tone, icon: CircleDot, label: titleCase(result) };
  return <Badge tone={m.tone} icon={m.icon}>{m.label}</Badge>;
}

const VSTATUS: Record<string, { tone: Tone; icon: LucideIcon; label: string }> = {
  AI_FLAGGED: { tone: "violet", icon: CircleDot, label: "Flagged" },
  UNDER_REVIEW: { tone: "blue", icon: Clock3, label: "Under review" },
  CONFIRMED: { tone: "red", icon: ShieldCheck, label: "Confirmed" },
  DISMISSED: { tone: "slate", icon: MinusCircle, label: "Dismissed" },
  REQUIRES_FIELD_VERIFICATION: { tone: "amber", icon: HelpCircle, label: "Field verification" },
};

export function ViolationStatusBadge({ status }: { status: string }) {
  const m = VSTATUS[status] ?? { tone: "slate" as Tone, icon: CircleDot, label: titleCase(status) };
  return <Badge tone={m.tone} icon={m.icon}>{m.label}</Badge>;
}

const RISK: Record<string, Tone> = { High: "red", Elevated: "orange", Moderate: "amber", Low: "green" };
export function RiskBadge({ band }: { band: string }) {
  return <Badge tone={RISK[band] ?? "slate"}>{band}</Badge>;
}

export const scoreColor = (s: number) => (s >= 80 ? "#15803d" : s >= 50 ? "#b45309" : "#b91c1c");

/** Compliance indicator dial: arc length encodes the 0-100 score. */
export function ScoreDial({ score, size = 112, label = "of 100" }: { score: number; size?: number; label?: string }) {
  const stroke = 9;
  const r = (size - stroke) / 2;
  const c = 2 * Math.PI * r;
  const pct = Math.max(0, Math.min(100, score)) / 100;
  return (
    <div className="relative shrink-0" style={{ width: size, height: size }} role="img" aria-label={`Compliance indicator ${score.toFixed(0)} of 100`}>
      <svg width={size} height={size} className="-rotate-90">
        <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke="#e2e8f0" strokeWidth={stroke} />
        <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke={scoreColor(score)} strokeWidth={stroke}
          strokeLinecap="round" strokeDasharray={`${c * pct} ${c}`} />
      </svg>
      <div className="absolute inset-0 flex flex-col items-center justify-center">
        <span className="tnum text-[26px] font-semibold leading-none tracking-tight">{score.toFixed(0)}</span>
        <span className="mt-1 text-[11px] text-slate-500">{label}</span>
      </div>
    </div>
  );
}

export function ScoreInline({ score }: { score: number }) {
  return (
    <span className="inline-flex items-center gap-2">
      <span className="tnum w-8 text-right font-medium" style={{ color: scoreColor(score) }}>{score.toFixed(0)}</span>
      <span className="h-1.5 w-16 overflow-hidden rounded-full bg-slate-100">
        <span className="block h-full rounded-full" style={{ width: `${score}%`, background: scoreColor(score) }} />
      </span>
    </span>
  );
}

export function DemoTag() {
  return <Badge tone="slate" className="!text-[10.5px] uppercase tracking-wide">Demo</Badge>;
}
