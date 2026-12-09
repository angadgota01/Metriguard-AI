import { NavLink, Outlet, useLocation, useNavigate } from "react-router-dom";
import { useState } from "react";
import {
  LayoutDashboard, ScanLine, FolderOpen, ShieldAlert, FileText, Settings, LogOut, Menu, X, type LucideIcon,
} from "lucide-react";
import { useAuth } from "../lib/auth";
import { LogoMark } from "./Logo";
import { cx } from "./ui";

interface Item { to: string; label: string; icon: LucideIcon; permission?: string }

const NAV: { section: string; items: Item[] }[] = [
  {
    section: "",
    items: [
      { to: "/", label: "Dashboard", icon: LayoutDashboard },
      { to: "/inspections/new", label: "New inspection", icon: ScanLine, permission: "inspection.create" },
      { to: "/inspections", label: "Inspections", icon: FolderOpen },
      { to: "/findings", label: "Findings", icon: ShieldAlert },
      { to: "/reports", label: "Reports", icon: FileText },
      { to: "/settings", label: "Users", icon: Settings, permission: "users.manage" },
    ],
  },
];

function initials(name: string) {
  return name.split(/\s+/).filter(Boolean).map((p) => p[0]).slice(0, 2).join("").toUpperCase();
}

export default function Layout() {
  const { user, can, logout } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const [open, setOpen] = useState(false);

  const sidebar = (
    <div className="flex h-full flex-col">
      <div className="flex h-15 items-center gap-2.5 border-b border-slate-200 px-5">
        <LogoMark className="size-7 text-brand-800" />
        <div className="leading-tight">
          <div className="text-[14.5px] font-semibold tracking-tight text-slate-900">MetriGuard</div>
          <div className="text-[11px] text-slate-500">Legal Metrology Compliance</div>
        </div>
      </div>
      <nav className="flex-1 overflow-y-auto px-3 py-4">
        {NAV.map((group) => {
          const items = group.items.filter((i) => !i.permission || can(i.permission));
          if (!items.length) return null;
          return (
            <div key={group.section} className="mb-5">
              <div className="mb-1.5 px-2 text-[11px] font-semibold uppercase tracking-wider text-slate-400">{group.section}</div>
              <ul className="space-y-0.5">
                {items.map((item) => (
                  <li key={item.to}>
                    <NavLink
                      to={item.to}
                      end={item.to === "/" || item.to === "/inspections"}
                      onClick={() => setOpen(false)}
                      className={({ isActive }) => cx(
                        "flex items-center gap-2.5 rounded-md px-2 py-1.5 text-[13.5px] font-medium transition-colors",
                        isActive ? "bg-brand-50 text-brand-800" : "text-slate-600 hover:bg-slate-100 hover:text-slate-900",
                      )}
                    >
                      {({ isActive }) => (
                        <>
                          <item.icon className={cx("size-4", isActive ? "text-brand-700" : "text-slate-400")} strokeWidth={1.9} />
                          {item.label}
                        </>
                      )}
                    </NavLink>
                  </li>
                ))}
              </ul>
            </div>
          );
        })}
      </nav>
      {user && (
        <div className="border-t border-slate-200 p-3">
          <div className="flex items-center gap-3 rounded-md px-2 py-2">
            <div className="flex size-8 shrink-0 items-center justify-center rounded-full bg-brand-800 text-[12px] font-semibold text-white">
              {initials(user.full_name)}
            </div>
            <div className="min-w-0 flex-1 leading-tight">
              <div className="truncate text-[13px] font-medium text-slate-900">{user.full_name}</div>
              <div className="truncate text-[11.5px] text-slate-500">{user.role_label} · {user.jurisdiction}</div>
            </div>
            <button
              title="Sign out"
              aria-label="Sign out"
              onClick={async () => { await logout(); navigate("/login"); }}
              className="rounded-md p-1.5 text-slate-400 hover:bg-slate-100 hover:text-slate-700"
            >
              <LogOut className="size-4" />
            </button>
          </div>
        </div>
      )}
    </div>
  );

  return (
    <div className="min-h-screen">
      <aside className="fixed inset-y-0 left-0 z-30 hidden w-62 border-r border-slate-200 bg-white lg:block">{sidebar}</aside>
      {open && (
        <div className="fixed inset-0 z-40 lg:hidden">
          <div className="absolute inset-0 bg-slate-900/30" onClick={() => setOpen(false)} />
          <aside className="absolute inset-y-0 left-0 w-64 bg-white shadow-xl">{sidebar}</aside>
        </div>
      )}
      <div className="lg:pl-62">
        <header className="sticky top-0 z-20 flex h-15 items-center gap-3 border-b border-slate-200 bg-white/90 px-4 backdrop-blur sm:px-8 lg:hidden">
          <button className="rounded-md p-1.5 text-slate-600 hover:bg-slate-100" onClick={() => setOpen(!open)} aria-label="Menu">
            {open ? <X className="size-5" /> : <Menu className="size-5" />}
          </button>
          <LogoMark className="size-6 text-brand-800" />
          <span className="font-semibold">MetriGuard</span>
        </header>
        <main key={location.pathname.split("/")[1]} className="mx-auto max-w-[1360px] px-4 py-7 sm:px-8">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
