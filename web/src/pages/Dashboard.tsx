import { Link } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { ClipboardList, CheckCircle2, XCircle, Clock3, ArrowRight, ScanLine } from "lucide-react";
import { get } from "../lib/api";
import { useAuth } from "../lib/auth";
import { useIncludeDemo } from "../lib/useDemoToggle";
import { Button, Card, CardHeader, Empty, ErrorState, PageHeader, Spinner, Stat } from "../components/ui";
import { DemoToggle, InspectionTable, type InspectionRowLike } from "../components/common";
import { fmtNum } from "../lib/format";

interface DashboardData {
  summary: Record<string, number>;
  recent: InspectionRowLike[];
}

export default function Dashboard() {
  const { user, can } = useAuth();
  const [includeDemo, setIncludeDemo] = useIncludeDemo();
  const q = useQuery({ queryKey: ["dashboard", includeDemo], queryFn: () => get<DashboardData>(`/dashboard?include_demo=${includeDemo}`) });

  const hour = new Date().getHours();
  const greeting = hour < 12 ? "Good morning" : hour < 17 ? "Good afternoon" : "Good evening";

  return (
    <>
      <PageHeader
        title={`${greeting}, ${user?.full_name}`}
        actions={
          <>
            <DemoToggle value={includeDemo} onChange={setIncludeDemo} />
            {can("inspection.create") && (
              <Link to="/inspections/new"><Button variant="primary" icon={ScanLine}>New inspection</Button></Link>
            )}
          </>
        }
      />
      {q.isLoading && <Spinner />}
      {q.error && <ErrorState error={q.error} />}
      {q.data && <DashboardBody d={q.data} />}
    </>
  );
}

function DashboardBody({ d }: { d: DashboardData }) {
  const s = d.summary;
  if (!s.total) {
    return (
      <Card><Empty icon={ClipboardList} title="No inspections yet" description="Run an inspection to populate the dashboard." /></Card>
    );
  }
  return (
    <div className="space-y-6">
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <Stat label="Inspections" value={fmtNum(s.total)} hint={`${s.last_7_days} in the last 7 days`} icon={ClipboardList} />
        <Stat label="Compliant" value={fmtNum(s.compliant)} tone="good" icon={CheckCircle2} />
        <Stat label="Non-compliant" value={fmtNum(s.non_compliant)} tone="bad" icon={XCircle} />
        <Stat label="Awaiting review" value={fmtNum(s.pending_review)} tone="warn" hint="Findings without a decision" icon={Clock3} />
      </div>
      <Card padded={false}>
        <div className="flex items-center justify-between px-5 pt-5">
          <CardHeader title="Recent inspections" className="mb-3" />
          <Link to="/inspections" className="link mb-3 flex items-center gap-1 text-[12.5px]">View all <ArrowRight className="size-3.5" /></Link>
        </div>
        <InspectionTable rows={d.recent} compact />
      </Card>
    </div>
  );
}
