import { useState, type FormEvent } from "react";
import { Navigate, useLocation, useNavigate } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { ArrowRight } from "lucide-react";
import { get } from "../lib/api";
import { useAuth } from "../lib/auth";
import type { DemoAccount } from "../lib/types";
import { Alert, Button, Field } from "../components/ui";
import { LogoMark } from "../components/Logo";

export default function Login() {
  const { user, login } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const from = (location.state as { from?: string } | null)?.from ?? "/";
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState<string | null>(null);

  const accounts = useQuery({ queryKey: ["demo-accounts"], queryFn: () => get<DemoAccount[]>("/auth/demo-accounts") });

  if (user) return <Navigate to={from} replace />;

  async function signIn(u: string, p: string, key: string) {
    setError("");
    setBusy(key);
    try {
      await login(u, p);
      navigate(from, { replace: true });
    } catch (e) {
      setError(e instanceof Error ? e.message : "Sign-in failed.");
    } finally {
      setBusy(null);
    }
  }

  const onSubmit = (e: FormEvent) => {
    e.preventDefault();
    signIn(username, password, "form");
  };

  return (
    <div className="min-h-screen bg-slate-50">
      <section className="flex min-h-screen items-center justify-center px-6 py-12">
        <div className="w-full max-w-[400px]">
          <div className="mb-8 flex items-center gap-2.5">
            <LogoMark className="size-8 text-brand-800" />
            <span className="text-[16px] font-semibold">MetriGuard</span>
          </div>
          <h2 className="text-[22px] font-semibold tracking-tight">Sign in</h2>
          

          <form onSubmit={onSubmit} className="mt-7 space-y-4">
            <Field label="Username">
              <input className="input" autoComplete="username" value={username} onChange={(e) => setUsername(e.target.value)} autoFocus />
            </Field>
            <Field label="Password">
              <input className="input" type="password" autoComplete="current-password" value={password} onChange={(e) => setPassword(e.target.value)} />
            </Field>
            {error && <Alert tone="error">{error}</Alert>}
            <Button type="submit" variant="primary" className="w-full" loading={busy === "form"}>Sign in</Button>
          </form>

          {!!accounts.data?.length && (
            <div className="mt-9">
              <div className="mb-3 flex items-center gap-3 text-[12px] text-slate-500">
                <span className="h-px flex-1 bg-slate-200" />Demonstration accounts<span className="h-px flex-1 bg-slate-200" />
              </div>
              <ul className="divide-y divide-slate-100 overflow-hidden rounded-lg border border-slate-200">
                {accounts.data.map((a) => (
                  <li key={a.username}>
                    <button
                      onClick={() => signIn(a.username, a.password, a.username)}
                      disabled={!!busy}
                      className="group flex w-full items-center justify-between gap-3 px-4 py-2.5 text-left transition-colors hover:bg-slate-50"
                    >
                      <div className="min-w-0">
                        <div className="text-[13px] font-medium text-slate-900">{a.role_label}</div>
                        <div className="truncate text-[12px] text-slate-500">{a.full_name} · {a.designation}</div>
                      </div>
                      <span className="flex shrink-0 items-center gap-1 whitespace-nowrap text-[12px] font-medium text-brand-700 opacity-80 group-hover:opacity-100">
                        {busy === a.username ? "Signing in" : "Sign in"} <ArrowRight className="size-3.5" />
                      </span>
                    </button>
                  </li>
                ))}
              </ul>
              <p className="mt-3 text-[11.5px] leading-relaxed text-slate-400">
                Demonstration accounts hold synthetic data only. Credentials are listed in the project README.
              </p>
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
