import { useState } from "react";
import { Link } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { FolderOpen, ScanLine, Search } from "lucide-react";
import { get } from "../lib/api";
import { useAuth } from "../lib/auth";
import { useIncludeDemo } from "../lib/useDemoToggle";
import type { InspectionSummary } from "../lib/types";
import { Button, Card, Empty, ErrorState, PageHeader, Spinner } from "../components/ui";
import { DemoToggle, InspectionTable } from "../components/common";

const VERDICTS = [
  ["", "All verdicts"], ["COMPLIANT", "Compliant"], ["NON_COMPLIANT", "Non-compliant"],
  ["REVIEW_REQUIRED", "Review required"], ["INCONCLUSIVE", "Inconclusive"],
];

export default function Inspections() {
  const { can } = useAuth();
  const [includeDemo, setIncludeDemo] = useIncludeDemo();
  const [query, setQuery] = useState("");
  const [verdict, setVerdict] = useState("");
  const q = useQuery({
    queryKey: ["inspections", includeDemo, verdict],
    queryFn: () => get<InspectionSummary[]>(`/inspections?include_demo=${includeDemo}&verdict=${verdict}&limit=1000`),
  });
  const rows = (q.data ?? []).filter((r) => {
    if (!query) return true;
    const hay = `${r.reference} ${r.product} ${r.manufacturer} ${r.location} ${r.inspector}`.toLowerCase();
    return hay.includes(query.toLowerCase());
  });

  return (
    <>
      <PageHeader
        title="Inspection records"
        description="Every recorded inspection with its verdict and compliance indicator. Open a record for its findings, evidence and reports."
        actions={<>
          <DemoToggle value={includeDemo} onChange={setIncludeDemo} />
          {can("inspection.create") && <Link to="/inspections/new"><Button variant="primary" icon={ScanLine}>New inspection</Button></Link>}
        </>}
      />
      <Card padded={false}>
        <div className="flex flex-wrap items-center gap-3 border-b border-slate-100 p-4">
          <div className="relative min-w-64 flex-1">
            <Search className="absolute top-2.5 left-3 size-4 text-slate-400" />
            <input className="input !pl-9" placeholder="Search reference, product, manufacturer, location or officer" value={query} onChange={(e) => setQuery(e.target.value)} />
          </div>
          <select className="input !w-48" value={verdict} onChange={(e) => setVerdict(e.target.value)}>
            {VERDICTS.map(([k, l]) => <option key={k} value={k}>{l}</option>)}
          </select>
          <span className="tnum text-[12.5px] text-slate-500">{rows.length} record(s)</span>
        </div>
        {q.isLoading ? <Spinner /> : q.error ? <div className="p-4"><ErrorState error={q.error} /></div> : (
          <InspectionTable rows={rows} empty={<Empty icon={FolderOpen} title="No inspections match" description="Adjust the search or filters." />} />
        )}
      </Card>
    </>
  );
}
