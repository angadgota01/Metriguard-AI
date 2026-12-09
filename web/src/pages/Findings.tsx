import { useMemo, useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Check, HelpCircle, MessageSquare, Paperclip, Search, ShieldAlert, X } from "lucide-react";
import { get, post } from "../lib/api";
import { useAuth } from "../lib/auth";
import { useIncludeDemo } from "../lib/useDemoToggle";
import type { Violation } from "../lib/types";
import { Alert, Button, Card, CardHeader, Empty, ErrorState, KV, PageHeader, Spinner, cx } from "../components/ui";
import { DemoTag, SeverityBadge, ViolationStatusBadge } from "../components/status";
import { DemoToggle } from "../components/common";
import { fmtDate, fmtPct, timeAgo } from "../lib/format";

interface Row {
  id: number;
  violation_ref: string;
  created_at: string;
  rule_id: string;
  rule_title: string;
  category: string;
  severity: string;
  status: string;
  detected: string;
  inspection_id: number;
  inspection_ref: string;
  product: string;
  manufacturer: string;
  is_demo: boolean;
}

const STATUS_FILTERS = [
  ["open", "Open"], ["", "All statuses"], ["AI_FLAGGED", "Flagged"], ["REQUIRES_FIELD_VERIFICATION", "Field verification"],
  ["CONFIRMED", "Confirmed"], ["DISMISSED", "Dismissed"],
];
const SEV_RANK: Record<string, number> = { CRITICAL: 0, HIGH: 1, MEDIUM: 2, LOW: 3, INFO: 4 };

export default function Findings() {
  const { id } = useParams();
  const navigate = useNavigate();
  const [includeDemo, setIncludeDemo] = useIncludeDemo();
  const [status, setStatus] = useState("open");
  const [severity, setSeverity] = useState("");
  const [query, setQuery] = useState("");
  const q = useQuery({ queryKey: ["violations", includeDemo], queryFn: () => get<Row[]>(`/violations?include_demo=${includeDemo}`) });

  const rows = useMemo(() => (q.data ?? [])
    .filter((r) => status === "" ? true : status === "open" ? ["AI_FLAGGED", "UNDER_REVIEW", "REQUIRES_FIELD_VERIFICATION"].includes(r.status) : r.status === status)
    .filter((r) => !severity || r.severity === severity)
    .filter((r) => !query || `${r.violation_ref} ${r.rule_id} ${r.rule_title} ${r.product} ${r.inspection_ref}`.toLowerCase().includes(query.toLowerCase()))
    .sort((a, b) => (SEV_RANK[a.severity] - SEV_RANK[b.severity]) || b.created_at.localeCompare(a.created_at)),
  [q.data, status, severity, query]);

  const selected = id ? Number(id) : rows[0]?.id;

  return (
    <>
      <PageHeader
        title="Findings review"
        description="Findings raised by the rule engine await an officer's decision. Confirm, dismiss or refer each one for field verification; every decision is recorded."
        actions={<DemoToggle value={includeDemo} onChange={setIncludeDemo} />}
      />
      <div className="grid gap-6 lg:grid-cols-[400px_1fr]">
        <Card padded={false} className="flex max-h-[calc(100vh-180px)] flex-col">
          <div className="space-y-2 border-b border-slate-100 p-3">
            <div className="relative">
              <Search className="absolute top-2.5 left-3 size-4 text-slate-400" />
              <input className="input !pl-9" placeholder="Search findings" value={query} onChange={(e) => setQuery(e.target.value)} />
            </div>
            <div className="grid grid-cols-2 gap-2">
              <select className="input !py-1.5" value={status} onChange={(e) => setStatus(e.target.value)}>
                {STATUS_FILTERS.map(([k, l]) => <option key={k} value={k}>{l}</option>)}
              </select>
              <select className="input !py-1.5" value={severity} onChange={(e) => setSeverity(e.target.value)}>
                <option value="">All severities</option>
                {["CRITICAL", "HIGH", "MEDIUM", "LOW"].map((s) => <option key={s} value={s}>{s.charAt(0) + s.slice(1).toLowerCase()}</option>)}
              </select>
            </div>
            <div className="tnum text-[12px] text-slate-500">{rows.length} finding(s)</div>
          </div>
          <div className="flex-1 overflow-y-auto">
            {q.isLoading ? <Spinner /> : !rows.length ? <Empty icon={ShieldAlert} title="Queue is clear" description="No findings match the current filters." /> : (
              <ul className="divide-y divide-slate-100">
                {rows.map((r) => (
                  <li key={r.id}>
                    <button onClick={() => navigate(`/findings/${r.id}`)}
                      className={cx("block w-full px-4 py-3 text-left transition-colors", selected === r.id ? "bg-brand-50" : "hover:bg-slate-50")}>
                      <div className="flex items-center justify-between gap-2">
                        <SeverityBadge severity={r.severity} />
                        <span className="text-[11.5px] text-slate-400">{timeAgo(r.created_at)}</span>
                      </div>
                      <div className="mt-1.5 text-[13px] font-medium text-slate-900">{r.rule_title}</div>
                      <div className="mt-0.5 flex items-center gap-2 text-[12px] text-slate-500">
                        <span className="truncate">{r.product}</span>{r.is_demo && <DemoTag />}
                      </div>
                      <div className="mt-1.5 flex items-center justify-between">
                        <span className="font-mono text-[11.5px] text-slate-400">{r.violation_ref}</span>
                        <ViolationStatusBadge status={r.status} />
                      </div>
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </Card>
        <div>{selected ? <FindingDetail id={selected} /> : <Card><Empty icon={ShieldAlert} title="Select a finding" /></Card>}</div>
      </div>
    </>
  );
}

function FindingDetail({ id }: { id: number }) {
  const { can } = useAuth();
  const qc = useQueryClient();
  const q = useQuery({ queryKey: ["violation", id], queryFn: () => get<Violation>(`/violations/${id}`) });
  const [comment, setComment] = useState("");
  const [caption, setCaption] = useState("");
  const file = useRef<HTMLInputElement>(null);

  const refresh = (v: Violation) => {
    qc.setQueryData(["violation", id], v);
    qc.invalidateQueries({ queryKey: ["violations"] });
    qc.invalidateQueries({ queryKey: ["inspection", String(v.inspection_id)] });
    qc.invalidateQueries({ queryKey: ["dashboard"] });
  };
  const decide = useMutation({
    mutationFn: (action: string) => post<Violation>(`/violations/${id}/decision`, { action, comment }),
    onSuccess: (v) => { setComment(""); refresh(v); },
  });
  const attach = useMutation({
    mutationFn: (f: File) => { const fd = new FormData(); fd.append("file", f); fd.append("caption", caption); return post<Violation>(`/violations/${id}/evidence`, fd); },
    onSuccess: (v) => { setCaption(""); refresh(v); },
  });

  if (q.isLoading) return <Card><Spinner /></Card>;
  if (q.error) return <ErrorState error={q.error} />;
  const v = q.data!;

  return (
    <div className="space-y-5">
      <Card>
        <div className="flex flex-wrap items-center gap-2">
          <SeverityBadge severity={v.severity} />
          <ViolationStatusBadge status={v.status} />
          <span className="font-mono text-[12px] text-slate-500">{v.ref}</span>
        </div>
        <h2 className="mt-3 text-[18px] font-semibold tracking-tight">{v.title}</h2>
        <p className="mt-1 text-[13.5px] text-slate-600">{v.reason}</p>
        <div className="mt-5">
          <KV items={[
            ["Rule", `${v.rule_id} · ${v.legal_reference}`],
            ["Declaration", v.field_label],
            ["Expected", v.expected], ["Detected", v.detected],
            ["Confidence", fmtPct(v.confidence * 100)],
            ["Inspection", v.inspection ? <Link className="link font-mono text-[12.5px]" to={`/inspections/${v.inspection_id}`}>{v.inspection.reference}</Link> : String(v.inspection_id)],
            ["Product", v.inspection?.product], ["Raised", fmtDate(v.created_at, true)],
          ]} />
        </div>
      </Card>

      <Card>
        <CardHeader title="Evidence" description="Crops are taken from the original photograph at the location the value was read." />
        {!v.evidence.length ? <p className="text-[13px] text-slate-500">No evidence recorded.</p> : (
          <ul className="grid gap-4 sm:grid-cols-2">
            {v.evidence.map((e) => (
              <li key={e.id} className="overflow-hidden rounded-md border border-slate-200">
                {e.has_crop && <img src={`/api/inspections/${v.inspection_id}/evidence/${e.id}`} alt={e.caption} className="max-h-56 w-full bg-slate-50 object-contain" />}
                <div className="p-3">
                  <div className="text-[12.5px] text-slate-700">{e.caption}{e.user_supplied && <span className="ml-2 text-[11px] text-brand-700">Officer supplied</span>}</div>
                  {e.snippet && <div className="mt-1 line-clamp-3 font-mono text-[11.5px] text-slate-500">{e.snippet}</div>}
                </div>
              </li>
            ))}
          </ul>
        )}
        {can("violation.review") && (
          <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-slate-100 pt-4">
            <input className="input max-w-xs !py-1.5" placeholder="Caption for supporting photograph" value={caption} onChange={(e) => setCaption(e.target.value)} />
            <Button size="sm" icon={Paperclip} loading={attach.isPending} onClick={() => file.current?.click()}>Attach photograph</Button>
            <input ref={file} type="file" accept="image/*" hidden onChange={(e) => { const f = e.target.files?.[0]; if (f) attach.mutate(f); e.target.value = ""; }} />
            {attach.error && <span className="text-[12.5px] text-red-700">{(attach.error as Error).message}</span>}
          </div>
        )}
      </Card>

      <div className="grid gap-5 xl:grid-cols-2">
        <Card>
          <CardHeader title="Requirement" />
          <p className="text-[13px] leading-relaxed text-slate-700">{v.requirement}</p>
          {v.recommended_action && (
            <>
              <div className="mt-4 mb-1 text-[12px] font-medium text-slate-500">Recommended action</div>
              <p className="text-[13px] leading-relaxed text-slate-700">{v.recommended_action}</p>
            </>
          )}
        </Card>
        <Card>
          <CardHeader title="Decision history" />
          {!v.decisions.length ? <p className="text-[13px] text-slate-500">No decisions recorded yet.</p> : (
            <ol className="relative space-y-4 border-l border-slate-200 pl-4">
              {v.decisions.map((dcs) => (
                <li key={dcs.id}>
                  <span className="absolute -left-[5px] mt-1.5 size-2.5 rounded-full border-2 border-white bg-brand-600" />
                  <div className="text-[13px] font-medium text-slate-900">{dcs.decision}</div>
                  <div className="text-[12px] text-slate-500">{dcs.reviewer || "Unknown"} · {fmtDate(dcs.created_at, true)}</div>
                  {dcs.comment && <div className="mt-1 text-[13px] text-slate-700">{dcs.comment}</div>}
                </li>
              ))}
            </ol>
          )}
        </Card>
      </div>

      <Card>
        <CardHeader title="Officer decision" description="Your name, the decision and the comment are recorded in the audit trail." />
        {!can("violation.review") ? <Alert tone="info">Your role does not permit reviewing findings. This view is read-only.</Alert> : (
          <div className="space-y-3">
            <textarea className="input min-h-20" placeholder="Reasoning, field observations or action taken" value={comment} onChange={(e) => setComment(e.target.value)} />
            {decide.error && <Alert tone="error">{(decide.error as Error).message}</Alert>}
            <div className="flex flex-wrap gap-2">
              <Button variant="primary" icon={Check} loading={decide.isPending && decide.variables === "confirm"} onClick={() => decide.mutate("confirm")}>Confirm violation</Button>
              <Button icon={X} loading={decide.isPending && decide.variables === "dismiss"} onClick={() => decide.mutate("dismiss")}>Dismiss</Button>
              <Button icon={HelpCircle} loading={decide.isPending && decide.variables === "field"} onClick={() => decide.mutate("field")}>Refer for field verification</Button>
              <Button variant="ghost" icon={MessageSquare} disabled={!comment.trim()} loading={decide.isPending && decide.variables === "comment"} onClick={() => decide.mutate("comment")}>Add comment only</Button>
            </div>
          </div>
        )}
      </Card>
    </div>
  );
}
