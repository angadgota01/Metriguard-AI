import { useEffect, useMemo, useState } from "react";
import { Link, useLocation, useNavigate, useParams } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  ArrowRight, Download, FileText, FileType2, ImageIcon, Trash2, ScanText, CheckCircle2,
} from "lucide-react";
import { del, download, get, post } from "../lib/api";
import { useAuth } from "../lib/auth";
import type { InspectionDetail as Detail, InspectionImage, Remediation, SimScore } from "../lib/types";
import {
  Alert, Button, Card, CardHeader, Empty, ErrorState, KV, Modal, PageHeader, Spinner, Tabs, Toggle, cx,
} from "../components/ui";
import {
  Badge, DemoTag, ResultBadge, ScoreDial, SeverityBadge, VerdictBadge, ViolationStatusBadge, scoreColor, verdictMeta,
} from "../components/status";
import { ComponentBars } from "../components/charts";
import { fmtBytes, fmtDate, fmtPct, titleCase } from "../lib/format";

type TabKey = "summary" | "findings" | "checks" | "declarations" | "ocr" | "remediation" | "comparison" | "reports";
type FindingFilter = "all" | "passed" | "failed" | "review";

export default function InspectionDetail() {
  const { id } = useParams();
  const location = useLocation();
  const q = useQuery({ queryKey: ["inspection", id], queryFn: () => get<Detail>(`/inspections/${id}`) });
  const [tab, setTab] = useState<TabKey>("summary");
  const [findingFilter, setFindingFilter] = useState<FindingFilter>("all");

  if (q.isLoading) return <Spinner label="Loading inspection" />;
  if (q.error) return <ErrorState error={q.error} />;
  const d = q.data!;
  const justCreated = (location.state as { justCreated?: boolean } | null)?.justCreated;

  const tabs: { key: TabKey; label: string; count?: number }[] = [
    { key: "summary", label: "Summary" },
    { key: "findings", label: "Findings", count: d.violations.length },
    { key: "declarations", label: "Declarations", count: d.declarations.length },
    { key: "ocr", label: "Text read" },
    ...(d.meta.comparison ? [{ key: "comparison" as TabKey, label: "Cross-source" }] : []),
    { key: "reports", label: "Reports", count: d.reports.length },
  ];

  return (
    <>
      <PageHeader
        eyebrow={<Link to="/inspections" className="hover:text-slate-800">Inspection records</Link>}
        title={<span className="flex flex-wrap items-center gap-3">{d.product}{d.is_demo && <DemoTag />}</span>}
        description={
          <span className="flex flex-wrap gap-x-4 gap-y-1 text-[13px]">
            <span className="font-mono text-slate-700">{d.reference}</span>
            <span>{fmtDate(d.created_at, true)}</span>
            <span>{d.inspector || "Unknown officer"}</span>
            {d.location && <span>{d.location}</span>}
          </span>
        }
        actions={<HeaderActions d={d} onReports={() => setTab("reports")} />}
      />

      {justCreated && (
        <Alert tone="success" className="mb-5" title="Inspection recorded">
          The analysis is saved with its photographs, OCR output, rule outcomes and evidence. Findings are now in the review queue.
        </Alert>
      )}

      <VerdictPanel d={d} onFilterFindings={(f) => { setFindingFilter(f); setTab("findings"); }} />
      <Alerts d={d} />

      <div className="mt-6">
        <Tabs tabs={tabs} value={tab} onChange={setTab} />
        {tab === "summary" && <SummaryTab d={d} />}
        {tab === "findings" && <FindingsTab d={d} filter={findingFilter} onFilterChange={setFindingFilter} />}
        {tab === "checks" && <ChecksTab d={d} />}
        {tab === "declarations" && <DeclarationsTab d={d} />}
        {tab === "ocr" && <OcrTab d={d} />}
        {tab === "remediation" && <RemediationTab d={d} />}
        {tab === "comparison" && <ComparisonTab d={d} />}
        {tab === "reports" && <ReportsTab d={d} />}
      </div>
    </>
  );
}

function HeaderActions({ d, onReports }: { d: Detail; onReports: () => void }) {
  const { user, can } = useAuth();
  const navigate = useNavigate();
  const qc = useQueryClient();
  const [confirm, setConfirm] = useState(false);
  const remove = useMutation({
    mutationFn: () => del(`/inspections/${d.id}`),
    onSuccess: () => { qc.invalidateQueries(); navigate("/inspections"); },
  });
  const reviewed = d.violations.some((v) => v.decisions.length > 0);
  const canDelete = can("inspection.delete") || (d.inspector_id === user?.id && !reviewed && d.reports.length === 0);
  const label = can("inspection.delete") ? "Delete" : "Discard";
  return (
    <>
      <Button icon={ScanText} onClick={() => download(`/inspections/${d.id}/ocr.zip`)}>Export OCR</Button>
      {can("report.generate") && <Button variant="primary" icon={FileText} onClick={onReports}>Generate report</Button>}
      {canDelete && <Button variant="danger" icon={Trash2} onClick={() => setConfirm(true)}>{label}</Button>}
      <Modal open={confirm} onClose={() => setConfirm(false)} title={`${label} inspection ${d.reference}?`}
        footer={<>
          <Button onClick={() => setConfirm(false)}>Cancel</Button>
          <Button variant="primary" className="!bg-red-700 hover:!bg-red-800" loading={remove.isPending} onClick={() => remove.mutate()}>{label}</Button>
        </>}>
        <p className="text-[13.5px] text-slate-600">
          This permanently removes the inspection with its photographs, findings and evidence. The action is recorded in the audit trail.
        </p>
        {remove.error && <Alert tone="error" className="mt-3">{(remove.error as Error).message}</Alert>}
      </Modal>
    </>
  );
}

function VerdictPanel({ d, onFilterFindings }: { d: Detail; onFilterFindings: (f: FindingFilter) => void }) {
  const m = verdictMeta(d.verdict);
  const band = { green: "border-l-green-600", red: "border-l-red-600", amber: "border-l-amber-500", slate: "border-l-slate-400" }[m.tone as string] ?? "border-l-slate-400";
  return (
    <Card className={cx("border-l-4", band)}>
      <div className="flex flex-wrap items-center gap-6">
        <ScoreDial score={d.scores.overall} />
        <div className="min-w-56 flex-1">
          <div className="text-[12px] font-medium text-slate-500">Screening verdict</div>
          <div className="mt-1 flex items-center gap-2 text-[22px] font-semibold tracking-tight">
            <m.icon className="size-6" style={{ color: scoreColor(d.verdict === "COMPLIANT" ? 100 : d.verdict === "NON_COMPLIANT" ? 0 : 60) }} />
            {m.label}
          </div>
          <p className="mt-1 max-w-xl text-[12.5px] text-slate-500">
            The compliance indicator is a transparent triage aid, not a legal conclusion. Every finding remains subject to the officer's decision.
          </p>
        </div>
        <div className="grid grid-cols-2 gap-x-8 gap-y-3 sm:grid-cols-4">
          {[
            { label: "Passed", n: d.counts.pass, c: "text-green-700", filter: "passed" as FindingFilter | null },
            { label: "Failed", n: d.counts.fail, c: "text-red-700", filter: "failed" as FindingFilter | null },
            { label: "For review", n: d.counts.review + d.counts.warning, c: "text-amber-700", filter: "review" as FindingFilter | null },
            { label: "Not applicable", n: d.counts.na, c: "text-slate-500", filter: null },
          ].map(({ label, n, c, filter }) => (
            filter ? (
              <button key={label} type="button" onClick={() => onFilterFindings(filter)}
                className="rounded-md px-2 py-1 -mx-2 -my-1 text-left transition-colors hover:bg-slate-100">
                <div className={cx("tnum text-[22px] font-semibold", c)}>{n}</div>
                <div className="text-[12px] text-slate-500">{label}</div>
              </button>
            ) : (
              <div key={label}>
                <div className={cx("tnum text-[22px] font-semibold", c)}>{n}</div>
                <div className="text-[12px] text-slate-500">{label}</div>
              </div>
            )
          ))}
        </div>
      </div>
      <div className="mt-5 grid gap-4 border-t border-slate-100 pt-4 text-[12.5px] sm:grid-cols-4">
        <Meta label="OCR engine" value={d.ocr_engine || "—"} />
        <Meta label="OCR reliability" value={d.meta.reliability === null ? "Not recorded" : fmtPct(d.meta.reliability * 100)} />
        <Meta label="Domain OCR repairs" value={`${d.meta.corrections.length} correction(s)`} />
        <Meta label="Analysis time" value={`${(d.processing_ms / 1000).toFixed(2)} s`} />
      </div>
    </Card>
  );
}

const Meta = ({ label, value }: { label: string; value: string }) => (
  <div><div className="text-slate-500">{label}</div><div className="mt-0.5 truncate font-medium text-slate-800" title={value}>{value}</div></div>
);

function Alerts({ d }: { d: Detail }) {
  const absence = d.violations.filter((v) => (v.detected || "").toLowerCase().startsWith("not found"));
  const hasDeclPanel = d.images.some((i) => i.panel === "Declaration block");
  const showCoverage = absence.length > 0 && !d.meta.reliability_gate_tripped && d.images.some((i) => i.panel) && !hasDeclPanel;
  if (!d.meta.reliability_gate_tripped && !d.meta.partial_illegibility && !showCoverage && !d.meta.warnings.length) return null;
  return (
    <div className="mt-4 space-y-3">
      {d.meta.reliability_gate_tripped && (
        <Alert tone="warning" title="Reliability gate engaged">
          The OCR text did not read as plausible label wording ({fmtPct((d.meta.reliability ?? 0) * 100)} plausibility). Failures were converted into review items
          and the verdict set to Inconclusive. Retake the photographs in good light, flat and in focus.
        </Alert>
      )}
      {showCoverage && (
        <Alert tone="info" title="Coverage check">
          {absence.length} finding(s) rest on a declaration being absent, but no photograph appears to show the panel that normally carries
          the statutory declarations. Add the back or side panel before relying on them.
        </Alert>
      )}
      {d.meta.partial_illegibility && (
        <Alert tone="warning" title="Part of the label could not be read">
          About {fmtPct((d.meta.illegible_share ?? 0) * 100)} of the recognised text is illegible, usually small or faded print. Failed checks were
          referred for review rather than asserted, because a declaration reported as missing may be in the unreadable part. Photograph the fine
          print close up and analyse again.
        </Alert>
      )}
      {d.meta.warnings
        .filter((w) => !w.startsWith("[Reliability") && !w.startsWith("Low OCR reliability") && !w.startsWith("Part of the label"))
        .map((w) => <Alert key={w} tone="warning">{w}</Alert>)}
    </div>
  );
}

/* ------------------------------------------------------------------------ */
function SummaryTab({ d }: { d: Detail }) {
  const c = d.meta.classification;
  return (
    <div className="grid gap-6 lg:grid-cols-2">
      <Card>
        <CardHeader title="Compliance indicator components" description="Published weighting; see the rule library for the methodology." />
        <ComponentBars data={[
          { label: "Declaration completeness", value: d.scores.completeness },
          { label: "Content validation", value: d.scores.content },
          { label: "Readability", value: d.scores.readability },
          { label: "Cross-source consistency", value: d.scores.consistency },
        ]} />
        {d.meta.rationale.length > 0 && (
          <>
            <div className="mt-6 mb-2 text-[12px] font-medium text-slate-500">How the score was computed</div>
            <ul className="list-disc space-y-1 pl-5 text-[13px] text-slate-700">
              {d.meta.rationale.map((r) => <li key={r}>{r}</li>)}
            </ul>
          </>
        )}
      </Card>
      <div className="space-y-6">
        <Card>
          <CardHeader title="Product particulars" />
          <KV items={[
            ["Brand", d.product_detail.brand], ["Generic name", d.product_detail.generic],
            ["Manufacturer", d.product_detail.manufacturer], ["Net quantity", d.product_detail.net_quantity],
            ["Country of origin", d.product_detail.country_of_origin],
            ["Category", c ? `${titleCase(c.category)} (${fmtPct(c.confidence * 100)} confidence)` : d.category_label],
            ["Imported", d.is_imported ? "Yes" : "No"], ["Ruleset", d.ruleset_version],
          ]} />
          {c?.import_evidence?.length ? <p className="mt-4 text-[12.5px] text-slate-500">Import evidence: {c.import_evidence.join("; ")}</p> : null}
        </Card>
        <Card>
          <CardHeader title="Photographs" />
          <ul className="grid grid-cols-2 gap-3 sm:grid-cols-3">
            {d.images.map((img) => (
              <li key={img.id}>
                <img src={`/api/inspections/${d.id}/images/${img.id}`} alt={img.filename} className="aspect-[4/3] w-full rounded-md border border-slate-200 bg-slate-100 object-contain" />
                <div className="mt-1 truncate text-[12px] text-slate-700">{img.category_label}</div>
                <div className="text-[11.5px] text-slate-500">Quality {img.quality.score.toFixed(0)} / 100{img.panel ? ` · ${img.panel}` : ""}</div>
              </li>
            ))}
          </ul>
        </Card>
        {d.remarks && <Card><CardHeader title="Officer's remarks" /><p className="whitespace-pre-wrap text-[13.5px] text-slate-700">{d.remarks}</p></Card>}
      </div>
    </div>
  );
}

function FindingsTab({ d, filter, onFilterChange }: { d: Detail; filter: FindingFilter; onFilterChange: (f: FindingFilter) => void }) {
  const checkByRule = useMemo(() => new Map(d.checks.map((c) => [c.rule_id, c])), [d.checks]);
  const passedChecks = useMemo(() => d.checks.filter((c) => c.result === "PASS"), [d.checks]);
  const filteredViolations = useMemo(() => {
    if (filter === "all") return d.violations;
    if (filter === "failed") return d.violations.filter((v) => checkByRule.get(v.rule_id)?.result === "FAIL");
    if (filter === "review") {
      return d.violations.filter((v) => {
        const res = checkByRule.get(v.rule_id)?.result;
        return res === "REQUIRES_HUMAN_REVIEW" || res === "WARNING";
      });
    }
    return [];
  }, [d.violations, checkByRule, filter]);

  const filterButtons: { key: FindingFilter; label: string; count: number; activeCls: string }[] = [
    { key: "all", label: "All findings", count: d.violations.length, activeCls: "bg-slate-900 text-white border-slate-900" },
    { key: "passed", label: "Passed", count: d.counts.pass, activeCls: "bg-green-700 text-white border-green-700" },
    { key: "failed", label: "Failed", count: d.counts.fail, activeCls: "bg-red-700 text-white border-red-700" },
    { key: "review", label: "For review", count: d.counts.review + d.counts.warning, activeCls: "bg-amber-600 text-white border-amber-600" },
  ];

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-2">
        {filterButtons.map((b) => {
          const active = filter === b.key;
          return (
            <button
              key={b.key}
              type="button"
              onClick={() => onFilterChange(b.key)}
              className={cx(
                "inline-flex items-center gap-1.5 rounded-md border px-3 py-1.5 text-[13px] font-medium transition-colors",
                active ? b.activeCls : "border-slate-200 bg-white text-slate-700 hover:bg-slate-50",
              )}
            >
              <span>{b.label}</span>
              <span className={cx("tnum rounded px-1.5 py-0.5 text-[11px]", active ? "bg-white/20 text-white" : "bg-slate-100 text-slate-600")}>
                {b.count}
              </span>
            </button>
          );
        })}
      </div>

      {filter === "passed" ? (
        passedChecks.length ? (
          <div className="space-y-3">
            {passedChecks.map((c) => (
              <Card key={c.id}>
                <div className="flex flex-wrap items-center gap-2">
                  <ResultBadge result={c.result} />
                  <span className="font-mono text-[12px] text-slate-500">{c.rule_id} · {c.legal_reference}</span>
                  <span className="text-[12px] text-slate-400">· {c.category}</span>
                </div>
                <h3 className="mt-2 text-[14.5px] font-semibold">{c.title}</h3>
                <p className="mt-1 text-[13px] text-slate-600">{c.reason}</p>
                {c.detected && (
                  <div className="mt-3 rounded-md bg-slate-50 px-3 py-2">
                    <div className="text-[11.5px] text-slate-500">Detected</div>
                    <div className="text-[13px] text-slate-800">{c.detected}</div>
                  </div>
                )}
              </Card>
            ))}
          </div>
        ) : (
          <Card><Empty icon={CheckCircle2} title="No passed checks" description="No rules passed in this inspection." /></Card>
        )
      ) : !filteredViolations.length ? (
        <Card><Empty icon={CheckCircle2} title="No findings" description={filter === "all" ? "Every applicable rule passed." : `No ${filter === "failed" ? "failed" : "for review"} findings in this inspection.`} /></Card>
      ) : (
        filteredViolations.map((v) => {
          const checkResult = checkByRule.get(v.rule_id)?.result;
          return (
            <Card key={v.id}>
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div className="min-w-0">
                  <div className="flex flex-wrap items-center gap-2">
                    {checkResult && <ResultBadge result={checkResult} />}
                    <SeverityBadge severity={v.severity} />
                    <ViolationStatusBadge status={v.status} />
                    <span className="font-mono text-[12px] text-slate-500">{v.rule_id} · {v.legal_reference}</span>
                  </div>
                  <h3 className="mt-2 text-[14.5px] font-semibold">{v.title}</h3>
                  <p className="mt-1 text-[13px] text-slate-600">{v.reason}</p>
                </div>
                <Link to={`/findings/${v.id}`}><Button size="sm">Review<ArrowRight className="size-3.5" /></Button></Link>
              </div>
              <div className="mt-4 grid gap-4 sm:grid-cols-[1fr_1fr_auto]">
                <div className="rounded-md bg-slate-50 px-3 py-2"><div className="text-[11.5px] text-slate-500">Expected</div><div className="text-[13px] text-slate-800">{v.expected || "—"}</div></div>
                <div className="rounded-md bg-slate-50 px-3 py-2"><div className="text-[11.5px] text-slate-500">Detected</div><div className="text-[13px] text-slate-800">{v.detected || "—"}</div></div>
                <div className="flex gap-2">
                  {v.evidence.filter((e) => e.has_crop).slice(0, 2).map((e) => (
                    <img key={e.id} src={`/api/inspections/${d.id}/evidence/${e.id}`} alt={e.caption} title={e.caption}
                      className="h-16 max-w-40 rounded border border-slate-200 bg-white object-contain" />
                  ))}
                </div>
              </div>
            </Card>
          );
        })
      )}
    </div>
  );
}

function ChecksTab({ d }: { d: Detail }) {
  const [showNa, setShowNa] = useState(false);
  const rows = d.checks.filter((c) => showNa || c.result !== "NOT_APPLICABLE");
  return (
    <Card padded={false}>
      <div className="flex items-center justify-between p-4">
        <span className="text-[13px] text-slate-600">{rows.length} of {d.checks.length} rules shown</span>
        <Toggle checked={showNa} onChange={setShowNa} label="Show rules that do not apply" />
      </div>
      <div className="overflow-x-auto">
        <table className="w-full min-w-[900px]">
          <thead><tr><th className="th">Rule</th><th className="th">Requirement</th><th className="th">Result</th><th className="th">Detected</th><th className="th">Reasoning</th></tr></thead>
          <tbody>
            {rows.map((c) => (
              <tr key={c.id}>
                <td className="td whitespace-nowrap"><div className="font-mono text-[12px] text-slate-800">{c.rule_id}</div><div className="text-[11.5px] text-slate-500">{c.legal_reference}</div></td>
                <td className="td"><div className="font-medium text-slate-900">{c.title}</div><div className="text-[12px] text-slate-500">{c.category}</div></td>
                <td className="td"><ResultBadge result={c.result} /></td>
                <td className="td max-w-[220px] break-words text-[12.5px]">{c.detected || "—"}</td>
                <td className="td max-w-[380px] text-[12.5px] text-slate-600">{c.reason}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  );
}

function DeclarationsTab({ d }: { d: Detail }) {
  if (!d.declarations.length) return <Card><Empty title="No declarations extracted" description="The OCR text did not yield any recognisable declaration." /></Card>;
  return (
    <Card padded={false}>
      <div className="overflow-x-auto">
        <table className="w-full min-w-[820px]">
          <thead><tr><th className="th">Declaration</th><th className="th">Value</th><th className="th">Confidence</th><th className="th">Source</th><th className="th">OCR text</th></tr></thead>
          <tbody>
            {d.declarations.map((x) => (
              <tr key={x.field}>
                <td className="td font-medium text-slate-900">{x.label}</td>
                <td className="td">{x.value || <span className="text-slate-400">Not found</span>}</td>
                <td className="td tnum">{fmtPct(x.confidence * 100)}</td>
                <td className="td"><Badge tone={x.source === "REGEX" ? "slate" : "blue"}>{titleCase(x.source)}</Badge></td>
                <td className="td max-w-[320px] font-mono text-[12px] text-slate-500">{x.raw_text || "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  );
}

function OcrTab({ d }: { d: Detail }) {
  const [imgId, setImgId] = useState(d.images[0]?.id);
  const img = d.images.find((i) => i.id === imgId) ?? d.images[0];
  const [hover, setHover] = useState<number | null>(null);
  const [variant, setVariant] = useState<"original" | "processed">("original");
  if (!img) return <Card><Empty icon={ImageIcon} title="No photographs" /></Card>;
  return (
    <div className="space-y-4">
      {d.images.length > 1 && (
        <div className="flex flex-wrap gap-2">
          {d.images.map((i) => (
            <Button key={i.id} size="sm" variant={i.id === img.id ? "primary" : "secondary"} onClick={() => setImgId(i.id)}>{i.category_label}</Button>
          ))}
        </div>
      )}
      <div className="grid gap-6 lg:grid-cols-[1.25fr_1fr]">
        <Card>
          <CardHeader title={img.filename} description={`${img.width} × ${img.height} px · quality ${img.quality.score.toFixed(0)} / 100`}
            actions={img.has_processed && (
              <div className="inline-flex rounded-md border border-slate-300 p-0.5 text-[12px]">
                {(["original", "processed"] as const).map((v) => (
                  <button key={v} onClick={() => setVariant(v)} className={cx("rounded px-2.5 py-1 font-medium", variant === v ? "bg-brand-700 text-white" : "text-slate-600")}>{titleCase(v)}</button>
                ))}
              </div>
            )} />
          <ImageWithBoxes inspectionId={d.id} img={img} hover={hover} setHover={setHover} variant={variant} />
          <div className="mt-4 grid grid-cols-2 gap-3 text-[12.5px] sm:grid-cols-4">
            <Meta label="Sharpness" value={img.quality.blur.toFixed(0)} />
            <Meta label="Contrast" value={img.quality.contrast.toFixed(0)} />
            <Meta label="Brightness" value={img.quality.brightness.toFixed(0)} />
            <Meta label="Skew" value={`${img.quality.skew.toFixed(1)}°`} />
          </div>
        </Card>
        <Card padded={false}>
          <div className="border-b border-slate-100 px-5 py-4">
            <div className="text-[14.5px] font-semibold">Recognised text</div>
            <div className="text-[12.5px] text-slate-500">{img.ocr.length} lines{img.plausibility !== null ? ` · plausibility ${fmtPct((img.plausibility ?? 0) * 100)}` : ""}{img.panel ? ` · ${img.panel}` : ""}</div>
          </div>
          <ul className="max-h-[560px] divide-y divide-slate-50 overflow-y-auto">
            {img.ocr.map((l) => (
              <li key={l.index} onMouseEnter={() => setHover(l.index)} onMouseLeave={() => setHover(null)}
                className={cx("px-5 py-2 text-[13px]", hover === l.index && "bg-brand-50")}>
                <div className="flex items-start justify-between gap-3">
                  <span className="font-mono text-[12.5px] text-slate-800">{l.text}</span>
                  <span className="tnum shrink-0 text-[11.5px] text-slate-400">{fmtPct(l.confidence * 100)}</span>
                </div>
                {l.raw_text && <div className="mt-0.5 font-mono text-[11.5px] text-slate-400">Read as: <span className="line-through">{l.raw_text}</span></div>}
              </li>
            ))}
          </ul>
        </Card>
      </div>
      {d.meta.corrections.length > 0 && (
        <Card>
          <CardHeader title="Domain OCR repairs" description="Misreadings corrected against the Legal Metrology lexicon. Brand names, addresses and numbers are never altered." />
          <ul className="grid gap-2 sm:grid-cols-2">
            {d.meta.corrections.map(([a, b], i) => (
              <li key={i} className="flex items-center gap-2 rounded-md bg-slate-50 px-3 py-2 font-mono text-[12.5px]">
                <span className="text-slate-400 line-through">{a}</span><ArrowRight className="size-3.5 text-slate-400" /><span className="text-slate-900">{b}</span>
              </li>
            ))}
          </ul>
        </Card>
      )}
    </div>
  );
}

function ImageWithBoxes({ inspectionId, img, hover, setHover, variant }: {
  inspectionId: number; img: InspectionImage; hover: number | null; setHover: (i: number | null) => void; variant: string;
}) {
  const showBoxes = variant === "original";
  return (
    <div className="relative overflow-hidden rounded-md border border-slate-200 bg-slate-100">
      <img src={`/api/inspections/${inspectionId}/images/${img.id}?variant=${variant}`} alt={img.filename} className="block w-full" />
      {showBoxes && (
        <svg viewBox={`0 0 ${img.width} ${img.height}`} className="absolute inset-0 h-full w-full" preserveAspectRatio="none">
          {img.ocr.map((l) => {
            const [x1, y1, x2, y2] = l.bbox;
            const active = hover === l.index;
            return (
              <rect key={l.index} x={x1} y={y1} width={Math.max(1, x2 - x1)} height={Math.max(1, y2 - y1)}
                fill={active ? "rgba(29,81,137,0.18)" : "transparent"} stroke={active ? "#1d5189" : "rgba(29,81,137,0.55)"}
                strokeWidth={Math.max(1.5, img.width / 500)} onMouseEnter={() => setHover(l.index)} onMouseLeave={() => setHover(null)} />
            );
          })}
        </svg>
      )}
    </div>
  );
}

function RemediationTab({ d }: { d: Detail }) {
  const q = useQuery({ queryKey: ["remediation", d.id], queryFn: () => get<Remediation>(`/inspections/${d.id}/remediation`) });
  const [fixed, setFixed] = useState<Set<string>>(new Set());
  const [projected, setProjected] = useState<SimScore | null>(null);
  const key = useMemo(() => [...fixed].sort().join(","), [fixed]);

  useEffect(() => {
    if (!q.data) return;
    if (!fixed.size) { setProjected(q.data.baseline); return; }
    let cancelled = false;
    post<{ projected: SimScore }>(`/inspections/${d.id}/simulate`, { fixed: [...fixed] }).then((r) => !cancelled && setProjected(r.projected));
    return () => { cancelled = true; };
  }, [key, q.data, d.id]); // eslint-disable-line react-hooks/exhaustive-deps

  if (q.isLoading) return <Spinner />;
  if (q.error) return <ErrorState error={q.error} />;
  const r = q.data!;
  const toggle = (id: string) => setFixed((s) => { const n = new Set(s); n.has(id) ? n.delete(id) : n.add(id); return n; });
  const draftText = r.draft.map((l) => l.text).join("\n");

  return (
    <div className="space-y-6">
      <Alert tone="info">
        Advisory only. The simulator re-scores the inspection as if the selected findings were corrected, using the same published methodology. It never changes the recorded findings.
      </Alert>
      <div className="grid gap-6 lg:grid-cols-[1.4fr_1fr]">
        <Card padded={false}>
          <div className="flex items-center justify-between border-b border-slate-100 px-5 py-4">
            <div>
              <div className="text-[14.5px] font-semibold">Corrective actions</div>
              <div className="text-[12.5px] text-slate-500">Select the findings the manufacturer would correct.</div>
            </div>
            {r.findings.length > 0 && (
              <div className="flex gap-2">
                <Button size="sm" variant="ghost" onClick={() => setFixed(new Set(r.findings.map((f) => f.rule_id)))}>Select all</Button>
                <Button size="sm" variant="ghost" onClick={() => setFixed(new Set())}>Clear</Button>
              </div>
            )}
          </div>
          {!r.findings.length ? <Empty icon={CheckCircle2} title="Nothing to correct" description="This inspection has no findings." /> : (
            <ul className="divide-y divide-slate-100">
              {r.findings.map((f) => (
                <li key={f.rule_id}>
                  <label className="flex cursor-pointer gap-3 px-5 py-3.5 hover:bg-slate-50">
                    <input type="checkbox" className="mt-1 accent-brand-700" checked={fixed.has(f.rule_id)} onChange={() => toggle(f.rule_id)} />
                    <div className="min-w-0 flex-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="text-[13.5px] font-medium text-slate-900">{f.title}</span>
                        <SeverityBadge severity={f.severity} />
                      </div>
                      <div className="mt-1 font-mono text-[12px] text-slate-500">{f.rule_id} · {f.legal_reference}</div>
                      <div className="mt-2 rounded-md border border-slate-200 bg-slate-50 px-3 py-2 font-mono text-[12.5px] text-slate-800">{f.fix}</div>
                    </div>
                    <div className="shrink-0 text-right">
                      <div className="tnum text-[13.5px] font-semibold text-green-700">+{f.gain.toFixed(1)}</div>
                      <div className="text-[11px] text-slate-500">points</div>
                    </div>
                  </label>
                </li>
              ))}
            </ul>
          )}
        </Card>

        <div className="space-y-6">
          <Card>
            <CardHeader title="Projected outcome" />
            <div className="flex items-center gap-5">
              <ScoreDial score={projected?.overall ?? r.baseline.overall} size={96} />
              <div>
                <div className="text-[12px] text-slate-500">Current</div>
                <div className="mb-2 flex items-center gap-2"><span className="tnum font-semibold">{r.baseline.overall.toFixed(0)}</span><VerdictBadge verdict={r.baseline.verdict} /></div>
                <div className="text-[12px] text-slate-500">After selected corrections</div>
                <div className="flex items-center gap-2"><span className="tnum font-semibold">{(projected?.overall ?? r.baseline.overall).toFixed(0)}</span><VerdictBadge verdict={projected?.verdict ?? r.baseline.verdict} /></div>
              </div>
            </div>
            <p className="mt-4 text-[12.5px] text-slate-500">Correcting every finding would reach {r.all_fixed.overall.toFixed(0)} / 100 ({r.all_fixed.verdict_label}).</p>
          </Card>
          <Card>
            <CardHeader title="Draft declaration block" description="Assembled from values that passed, computed values and placeholders."
              actions={<>
                <Button size="sm" icon={Download} onClick={() => download(`/inspections/${d.id}/draft.png`)}>PNG</Button>
                <Button size="sm" icon={FileType2} onClick={() => {
                  const a = document.createElement("a");
                  a.href = URL.createObjectURL(new Blob([draftText], { type: "text/plain" }));
                  a.download = `draft_declaration_${d.reference}.txt`; a.click();
                }}>TXT</Button>
              </>} />
            <ul className="space-y-1.5 rounded-md border border-slate-200 bg-slate-50 p-3 font-mono text-[12.5px]">
              {r.draft.map((l) => (
                <li key={l.field} className={cx(l.source === "placeholder" ? "text-red-700" : l.source === "computed" ? "text-green-800" : "text-slate-800")}>{l.text}</li>
              ))}
            </ul>
            <div className="mt-3 flex flex-wrap gap-4 text-[11.5px] text-slate-500">
              <span><span className="mr-1 inline-block size-2 rounded-full bg-slate-700" />Detected on the package</span>
              <span><span className="mr-1 inline-block size-2 rounded-full bg-green-700" />Computed</span>
              <span><span className="mr-1 inline-block size-2 rounded-full bg-red-700" />Value to be supplied</span>
            </div>
          </Card>
        </div>
      </div>
    </div>
  );
}

function ComparisonTab({ d }: { d: Detail }) {
  const c = d.meta.comparison!;
  return (
    <div className="space-y-4">
      <div className="grid gap-4 sm:grid-cols-3">
        <Card><div className="text-[12px] text-slate-500">Consistency score</div><div className="tnum mt-1 text-[24px] font-semibold">{c.consistency_score.toFixed(0)}<span className="text-[14px] text-slate-400"> / 100</span></div></Card>
        <Card><div className="text-[12px] text-slate-500">Package MRP</div><div className="tnum mt-1 text-[24px] font-semibold">{c.package_mrp != null ? `Rs ${c.package_mrp}` : "—"}</div></Card>
        <Card><div className="text-[12px] text-slate-500">Listing selling price</div><div className={cx("tnum mt-1 text-[24px] font-semibold", c.price_exceeds_mrp && "text-red-700")}>{c.listing_selling_price != null ? `Rs ${c.listing_selling_price}` : "—"}</div></Card>
      </div>
      {c.price_exceeds_mrp && <Alert tone="error" title="Listing price exceeds MRP">The online selling price is higher than the MRP printed on the package.</Alert>}
      <Card padded={false}>
        <table className="w-full">
          <thead><tr><th className="th">Declaration</th><th className="th">On package</th><th className="th">On listing</th><th className="th">Result</th><th className="th">Detail</th></tr></thead>
          <tbody>
            {c.rows.map((row) => (
              <tr key={row.field}>
                <td className="td font-medium text-slate-900">{titleCase(row.field)}</td>
                <td className="td">{row.package || "—"}</td>
                <td className="td">{row.listing || "—"}</td>
                <td className="td"><Badge tone={row.result === "MATCH" ? "green" : row.result === "MISMATCH" ? "red" : row.result === "REVIEW" ? "amber" : "slate"}>{titleCase(row.result)}</Badge></td>
                <td className="td text-[12.5px] text-slate-600">{row.detail || "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Card>
    </div>
  );
}

function ReportsTab({ d }: { d: Detail }) {
  const { user, can } = useAuth();
  const qc = useQueryClient();
  const [by, setBy] = useState(user?.full_name ?? "");
  const gen = useMutation({
    mutationFn: (fmt: string) => post<{ id: number }>(`/inspections/${d.id}/reports`, { fmt, generated_by: by }),
    onSuccess: (r) => { qc.invalidateQueries({ queryKey: ["inspection", String(d.id)] }); qc.invalidateQueries({ queryKey: ["reports"] }); download(`/reports/${r.id}/download`); },
  });
  return (
    <div className="grid gap-6 lg:grid-cols-[1fr_1.3fr]">
      <Card>
        <CardHeader title="Generate a report" description="Reports are archived against the inspection and recorded in the audit trail." />
        {!can("report.generate") ? <Alert tone="warning">Your role does not include generating reports.</Alert> : (
          <div className="space-y-4">
            <label className="block"><span className="label">Report prepared by</span><input className="input" value={by} onChange={(e) => setBy(e.target.value)} /></label>
            {d.is_demo && <Alert tone="info">This is demonstration data. Reports are watermarked accordingly.</Alert>}
            <div className="flex gap-2">
              <Button variant="primary" icon={FileText} loading={gen.isPending && gen.variables === "PDF"} onClick={() => gen.mutate("PDF")}>PDF report</Button>
              <Button icon={FileType2} loading={gen.isPending && gen.variables === "DOCX"} onClick={() => gen.mutate("DOCX")}>Editable DOCX</Button>
            </div>
            {gen.error && <Alert tone="error">{(gen.error as Error).message}</Alert>}
            <p className="text-[12.5px] leading-relaxed text-slate-500">
              Contents: inspection particulars, the compliance indicator and its components, every extracted declaration,
              the rule-by-rule assessment, findings with evidence crops, review decisions, photographs and the officer's declaration.
            </p>
          </div>
        )}
      </Card>
      <Card padded={false}>
        <div className="px-5 pt-5"><CardHeader title="Issued reports" /></div>
        {!d.reports.length ? <Empty icon={FileText} title="No reports issued" /> : (
          <table className="w-full">
            <thead><tr><th className="th">Reference</th><th className="th">Format</th><th className="th">Prepared by</th><th className="th">Date</th><th className="th"></th></tr></thead>
            <tbody>
              {d.reports.map((r) => (
                <tr key={r.id}>
                  <td className="td font-mono text-[12.5px]">{r.ref}</td>
                  <td className="td"><Badge>{r.fmt}</Badge> <span className="ml-1 text-[12px] text-slate-500">{fmtBytes(r.size_bytes)}</span></td>
                  <td className="td">{r.generated_by}</td>
                  <td className="td whitespace-nowrap">{fmtDate(r.created_at, true)}</td>
                  <td className="td text-right"><Button size="sm" variant="ghost" icon={Download} onClick={() => download(`/reports/${r.id}/download`)}>Download</Button></td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </Card>
    </div>
  );
}


