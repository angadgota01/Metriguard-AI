import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { RefreshCw, Trash2, UserPlus } from "lucide-react";
import { del, get, patch, post } from "../lib/api";
import { useAuth } from "../lib/auth";
import type { Scenario } from "../lib/types";
import { Alert, Button, Card, CardHeader, Field, KV, Modal, PageHeader, Spinner, Tabs } from "../components/ui";
import { Badge } from "../components/status";
import { fmtDate, enumLabel as titleCase } from "../lib/format";

type Tab = "system" | "users" | "audit" | "roles" | "demo" | "security";

export default function Admin() {
  const { can } = useAuth();
  const tabs: { key: Tab; label: string }[] = [
    ...(can("users.manage") ? [{ key: "users" as Tab, label: "Users" }] : []),
    ...(can("audit.view") ? [{ key: "audit" as Tab, label: "Audit trail" }] : []),
    ...(can("settings.manage") ? [{ key: "demo" as Tab, label: "Demo data" }] : []),
  ];
  const [tab, setTab] = useState<Tab>("users");
  return (
    <>
      <PageHeader title="Users" />
      <Tabs tabs={tabs} value={tab} onChange={setTab} />
      {tab === "system" && <System />}
      {tab === "users" && <Users />}
      {tab === "audit" && <Audit />}
      {tab === "roles" && <Roles />}
      {tab === "demo" && <Demo />}
      {tab === "security" && <Security />}
    </>
  );
}

function System() {
  const q = useQuery({ queryKey: ["system"], queryFn: () => get<Record<string, unknown>>("/admin/system") });
  if (q.isLoading) return <Spinner />;
  const s = q.data ?? {};
  const yes = (v: unknown) => (v ? "Enabled" : "Disabled");
  return (
    <div className="grid gap-6 lg:grid-cols-2">
      <Card><CardHeader title="Runtime" />
        <KV items={[["Environment", String(s.environment)], ["Database", String(s.database)], ["Maximum upload", `${s.max_upload_mb} MB`],
          ["Accepted formats", (s.allowed_image_types as string[] ?? []).join(", ").toUpperCase()], ["Demo data seeding", yes(s.seed_demo_data)]]} /></Card>
      <Card><CardHeader title="Perception" />
        <KV items={[["Default OCR engine", String(s.ocr_engine)], ["Installed engines", (s.available_engines as string[] ?? []).join(", ")],
          ["OCR minimum confidence", `${Math.round(Number(s.ocr_min_confidence) * 100)}%`], ["Analysis resolution", `${s.ocr_max_side_px} px`],
          ["Domain OCR repair", yes(s.ocr_correction)], ["Reliability gate threshold", `${Math.round(Number(s.ocr_plausibility_min) * 100)}% plausibility`],
          ["Extraction assist", s.llm_enabled ? `${s.provider} · ${s.model}` : "Not configured"]]} /></Card>
    </div>
  );
}

interface UserRow { id: number; username: string; full_name: string; email: string; role: string; designation: string; jurisdiction: string; is_active: boolean; last_login_at: string | null }

function Users() {
  const { user } = useAuth();
  const qc = useQueryClient();
  const q = useQuery({ queryKey: ["users"], queryFn: () => get<UserRow[]>("/admin/users") });
  const [open, setOpen] = useState(false);
  const [form, setForm] = useState({ username: "", password: "", full_name: "", role: "INSPECTOR", email: "", designation: "", jurisdiction: "" });
  const create = useMutation({
    mutationFn: () => post("/admin/users", form),
    onSuccess: () => { setOpen(false); setForm({ ...form, username: "", password: "", full_name: "" }); qc.invalidateQueries({ queryKey: ["users"] }); },
  });
  const toggle = useMutation({
    mutationFn: (u: UserRow) => patch(`/admin/users/${u.id}`, { is_active: !u.is_active }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["users"] }),
  });
  const set = (k: keyof typeof form) => (e: { target: { value: string } }) => setForm({ ...form, [k]: e.target.value });
  return (
    <Card padded={false}>
      <div className="flex items-center justify-between px-5 pt-5"><CardHeader title="User accounts" description="Passwords are stored as bcrypt hashes." /><Button variant="primary" icon={UserPlus} onClick={() => setOpen(true)} className="mb-4">Add user</Button></div>
      {q.isLoading ? <Spinner /> : (
        <table className="w-full">
          <thead><tr><th className="th">Name</th><th className="th">Username</th><th className="th">Role</th><th className="th">Jurisdiction</th><th className="th">Last sign-in</th><th className="th">Status</th><th className="th" /></tr></thead>
          <tbody>
            {q.data?.map((u) => (
              <tr key={u.id}>
                <td className="td"><div className="font-medium text-slate-900">{u.full_name}</div><div className="text-[12px] text-slate-500">{u.designation}</div></td>
                <td className="td font-mono text-[12.5px]">{u.username}</td>
                <td className="td">{titleCase(u.role)}</td>
                <td className="td">{u.jurisdiction || "—"}</td>
                <td className="td">{fmtDate(u.last_login_at, true)}</td>
                <td className="td"><Badge tone={u.is_active ? "green" : "slate"}>{u.is_active ? "Active" : "Inactive"}</Badge></td>
                <td className="td text-right">{u.id !== user?.id && <Button size="sm" variant="ghost" onClick={() => toggle.mutate(u)}>{u.is_active ? "Deactivate" : "Activate"}</Button>}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      <Modal open={open} onClose={() => setOpen(false)} title="Add user"
        footer={<><Button onClick={() => setOpen(false)}>Cancel</Button><Button variant="primary" loading={create.isPending} onClick={() => create.mutate()}>Create account</Button></>}>
        <div className="grid gap-3 sm:grid-cols-2">
          <Field label="Full name"><input className="input" value={form.full_name} onChange={set("full_name")} /></Field>
          <Field label="Username"><input className="input" value={form.username} onChange={set("username")} /></Field>
          <Field label="Password" hint="At least 6 characters"><input className="input" type="password" value={form.password} onChange={set("password")} /></Field>
          <Field label="Role"><select className="input" value={form.role} onChange={set("role")}>{["INSPECTOR", "SENIOR_INSPECTOR", "VIEWER", "ADMIN"].map((r) => <option key={r} value={r}>{titleCase(r)}</option>)}</select></Field>
          <Field label="Designation"><input className="input" value={form.designation} onChange={set("designation")} /></Field>
          <Field label="Jurisdiction"><input className="input" value={form.jurisdiction} onChange={set("jurisdiction")} /></Field>
        </div>
        {create.error && <Alert tone="error" className="mt-3">{(create.error as Error).message}</Alert>}
      </Modal>
    </Card>
  );
}

function Audit() {
  const q = useQuery({ queryKey: ["audit"], queryFn: () => get<{ created_at: string; username: string; action: string; entity_type: string; entity_id: string; detail: string }[]>("/admin/audit?limit=500") });
  const [filter, setFilter] = useState("");
  const rows = (q.data ?? []).filter((r) => !filter || `${r.username} ${r.action} ${r.detail}`.toLowerCase().includes(filter.toLowerCase()));
  return (
    <Card padded={false}>
      <div className="flex items-center gap-3 border-b border-slate-100 p-4">
        <input className="input max-w-md" placeholder="Filter by user, action or detail" value={filter} onChange={(e) => setFilter(e.target.value)} />
        <span className="tnum text-[12.5px] text-slate-500">{rows.length} event(s), most recent first</span>
      </div>
      {q.isLoading ? <Spinner /> : (
        <div className="max-h-[640px] overflow-auto">
          <table className="w-full min-w-[820px]">
            <thead className="sticky top-0"><tr><th className="th">Time</th><th className="th">User</th><th className="th">Action</th><th className="th">Entity</th><th className="th">Detail</th></tr></thead>
            <tbody>
              {rows.map((r, i) => (
                <tr key={i}>
                  <td className="td whitespace-nowrap">{fmtDate(r.created_at, true)}</td>
                  <td className="td">{r.username || "—"}</td>
                  <td className="td"><Badge>{titleCase(r.action)}</Badge></td>
                  <td className="td text-[12.5px] text-slate-600">{r.entity_type}{r.entity_id ? ` #${r.entity_id}` : ""}</td>
                  <td className="td max-w-[420px] text-[12.5px] text-slate-600">{r.detail}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Card>
  );
}

function Roles() {
  const q = useQuery({ queryKey: ["roles"], queryFn: () => get<{ role: string; label: string; permissions: string[] }[]>("/admin/roles") });
  if (q.isLoading) return <Spinner />;
  const all = [...new Set(q.data!.flatMap((r) => r.permissions))].sort();
  return (
    <Card padded={false}>
      <div className="overflow-x-auto">
        <table className="w-full">
          <thead><tr><th className="th">Permission</th>{q.data!.map((r) => <th key={r.role} className="th text-center">{r.label}</th>)}</tr></thead>
          <tbody>
            {all.map((p) => (
              <tr key={p}>
                <td className="td font-mono text-[12.5px]">{p}</td>
                {q.data!.map((r) => <td key={r.role} className="td text-center">{r.permissions.includes(p) ? <span className="font-semibold text-green-700">Yes</span> : <span className="text-slate-300">—</span>}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  );
}

function Demo() {
  const { can } = useAuth();
  const qc = useQueryClient();
  const q = useQuery({ queryKey: ["scenarios"], queryFn: () => get<Scenario[]>("/demo/scenarios") });
  const [confirm, setConfirm] = useState<"clear" | "reseed" | null>(null);
  const [msg, setMsg] = useState("");
  const act = useMutation({
    mutationFn: (a: "clear" | "reseed"): Promise<{ removed?: number; created?: number }> => a === "clear" ? del("/admin/demo") : post("/admin/demo/reseed"),
    onSuccess: (r) => { setConfirm(null); setMsg(r.removed !== undefined ? `Removed ${r.removed} demonstration inspection(s).` : `Seeded ${r.created} inspection(s).`); qc.invalidateQueries(); },
  });
  return (
    <div className="space-y-6">
      <Alert tone="info">Demonstration records are produced from computer-generated label images. They represent no real product or manufacturer and are labelled as demo data throughout.</Alert>
      {msg && <Alert tone="success">{msg}</Alert>}
      <Card padded={false}>
        <div className="flex items-center justify-between px-5 pt-5">
          <CardHeader title="Scenarios" description="Each scenario exercises a specific set of rules." />
          {can("settings.manage") && (
            <div className="mb-4 flex gap-2">
              <Button icon={RefreshCw} onClick={() => setConfirm("reseed")}>Re-seed</Button>
              <Button variant="danger" icon={Trash2} onClick={() => setConfirm("clear")}>Remove all</Button>
            </div>
          )}
        </div>
        <ul className="divide-y divide-slate-100">
          {q.data?.map((s) => (
            <li key={s.key} className="px-5 py-3">
              <div className="font-medium text-slate-900">{s.title}</div>
              <div className="text-[12.5px] text-slate-500">{s.description}</div>
              <div className="mt-1 text-[12px] text-slate-600">Expected: {s.expected}</div>
            </li>
          ))}
        </ul>
      </Card>
      <Modal open={!!confirm} onClose={() => setConfirm(null)} title={confirm === "clear" ? "Remove all demonstration data?" : "Re-seed demonstration data?"}
        footer={<><Button onClick={() => setConfirm(null)}>Cancel</Button><Button variant="primary" loading={act.isPending} onClick={() => confirm && act.mutate(confirm)}>{confirm === "clear" ? "Remove" : "Re-seed"}</Button></>}>
        <p className="text-[13.5px] text-slate-600">{confirm === "clear"
          ? "Every inspection marked as demonstration data is deleted with its photographs, findings and evidence."
          : "The scenarios are run through the live pipeline again. This takes a few seconds."}</p>
        {act.error && <Alert tone="error" className="mt-3">{(act.error as Error).message}</Alert>}
      </Modal>
    </div>
  );
}

function Security() {
  return (
    <div className="grid gap-6 lg:grid-cols-2">
      <Card><CardHeader title="Implemented controls" />
        <ul className="list-disc space-y-1.5 pl-5 text-[13px] text-slate-700">
          <li>bcrypt password hashing with a per-password salt (cost factor 12)</li>
          <li>Signed, HTTP-only session cookies; the account is re-validated on every request</li>
          <li>Role-based access control enforced by the API on every endpoint</li>
          <li>Uploads validated by file content and size; never executed or written to user-derived paths</li>
          <li>Parameterised queries throughout via the SQLAlchemy ORM</li>
          <li>Audit trail of sign-ins, inspections, review decisions, reports and administration</li>
        </ul>
      </Card>
      <Card><CardHeader title="Before production deployment" />
        <ul className="list-disc space-y-1.5 pl-5 text-[13px] text-slate-700">
          <li>Single sign-on or multi-factor authentication</li>
          <li>Account lockout and password rotation policy</li>
          <li>HTTPS termination with HSTS; set APP_ENV=production for secure cookies</li>
          <li>PostgreSQL with encrypted backups in place of SQLite</li>
          <li>Removal of the published demonstration accounts</li>
        </ul>
      </Card>
    </div>
  );
}
