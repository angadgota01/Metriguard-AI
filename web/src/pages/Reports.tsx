import { useState } from "react";
import { Link } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { Download, FileText, Search } from "lucide-react";
import { download, get } from "../lib/api";
import type { ReportRow } from "../lib/types";
import { Button, Card, Empty, ErrorState, PageHeader, Spinner } from "../components/ui";
import { Badge } from "../components/status";
import { fmtBytes, fmtDate } from "../lib/format";

export default function Reports() {
  const q = useQuery({ queryKey: ["reports"], queryFn: () => get<ReportRow[]>("/reports") });
  const [query, setQuery] = useState("");
  const rows = (q.data ?? []).filter((r) => !query || `${r.report_ref} ${r.inspection_ref} ${r.generated_by} ${r.filename}`.toLowerCase().includes(query.toLowerCase()));
  return (
    <>
      <PageHeader title="Reports" description="Archive of every PDF and DOCX inspection report issued. Generate new reports from an inspection record." />
      <Card padded={false}>
        <div className="flex items-center gap-3 border-b border-slate-100 p-4">
          <div className="relative max-w-md flex-1">
            <Search className="absolute top-2.5 left-3 size-4 text-slate-400" />
            <input className="input !pl-9" placeholder="Search reports" value={query} onChange={(e) => setQuery(e.target.value)} />
          </div>
          <span className="tnum text-[12.5px] text-slate-500">{rows.length} report(s)</span>
        </div>
        {q.isLoading ? <Spinner /> : q.error ? <div className="p-4"><ErrorState error={q.error} /></div> : !rows.length ? (
          <Empty icon={FileText} title="No reports issued yet" description="Open an inspection record and choose Generate report." action={<Link to="/inspections" className="link">Go to inspection records</Link>} />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[760px]">
              <thead><tr><th className="th">Report</th><th className="th">Inspection</th><th className="th">Format</th><th className="th">Size</th><th className="th">Prepared by</th><th className="th">Issued</th><th className="th" /></tr></thead>
              <tbody>
                {rows.map((r) => (
                  <tr key={r.id} className="hover:bg-slate-50/70">
                    <td className="td"><div className="font-mono text-[12.5px] text-slate-800">{r.report_ref}</div><div className="max-w-[300px] truncate text-[12px] text-slate-500">{r.filename}</div></td>
                    <td className="td"><Link className="link font-mono text-[12.5px]" to={`/inspections/${r.inspection_id}`}>{r.inspection_ref}</Link></td>
                    <td className="td"><Badge tone={r.fmt === "PDF" ? "red" : "blue"}>{r.fmt}</Badge></td>
                    <td className="td tnum">{fmtBytes(r.size_bytes)}</td>
                    <td className="td">{r.generated_by}</td>
                    <td className="td whitespace-nowrap">{fmtDate(r.created_at, true)}</td>
                    <td className="td text-right"><Button size="sm" variant="ghost" icon={Download} onClick={() => download(`/reports/${r.id}/download`)}>Download</Button></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </>
  );
}
