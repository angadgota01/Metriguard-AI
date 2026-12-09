import { clsx } from "clsx";
import { Loader2, AlertTriangle, Info, CheckCircle2, XCircle, type LucideIcon } from "lucide-react";
import type { ButtonHTMLAttributes, ReactNode } from "react";

export const cx = clsx;

/* ------------------------------------------------------------------------ */
/* Buttons                                                                    */
/* ------------------------------------------------------------------------ */
type Variant = "primary" | "secondary" | "ghost" | "danger";
type Size = "sm" | "md";

const variants: Record<Variant, string> = {
  primary: "bg-brand-700 text-white hover:bg-brand-800 shadow-xs disabled:bg-brand-300",
  secondary: "bg-white text-slate-800 border border-slate-300 hover:bg-slate-50 shadow-xs disabled:text-slate-400",
  ghost: "text-slate-700 hover:bg-slate-100 disabled:text-slate-400",
  danger: "bg-white text-red-700 border border-red-200 hover:bg-red-50 disabled:text-red-300",
};

export function Button({
  variant = "secondary", size = "md", icon: Icon, loading, className, children, ...props
}: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: Variant; size?: Size; icon?: LucideIcon; loading?: boolean }) {
  return (
    <button
      type="button"
      {...props}
      disabled={props.disabled || loading}
      className={cx(
        "inline-flex items-center justify-center gap-2 rounded-md font-medium transition-colors disabled:cursor-not-allowed",
        size === "sm" ? "h-8 px-3 text-[12.5px]" : "h-9 px-4 text-[13.5px]",
        variants[variant], className,
      )}
    >
      {loading ? <Loader2 className="size-4 animate-spin" /> : Icon ? <Icon className="size-4" strokeWidth={2} /> : null}
      {children}
    </button>
  );
}

/* ------------------------------------------------------------------------ */
/* Layout primitives                                                          */
/* ------------------------------------------------------------------------ */
export function Card({ children, className, padded = true }: { children: ReactNode; className?: string; padded?: boolean }) {
  return (
    <div className={cx("rounded-lg border border-slate-200 bg-white shadow-xs", padded && "p-5", className)}>
      {children}
    </div>
  );
}

export function CardHeader({ title, description, actions, className }: {
  title: ReactNode; description?: ReactNode; actions?: ReactNode; className?: string;
}) {
  return (
    <div className={cx("mb-4 flex items-start justify-between gap-4", className)}>
      <div className="min-w-0">
        <h3 className="text-[14.5px] font-semibold">{title}</h3>
        {description && <p className="mt-0.5 text-[12.5px] text-slate-500">{description}</p>}
      </div>
      {actions && <div className="flex shrink-0 items-center gap-2">{actions}</div>}
    </div>
  );
}

export function PageHeader({ title, description, actions, eyebrow }: {
  title: ReactNode; description?: ReactNode; actions?: ReactNode; eyebrow?: ReactNode;
}) {
  return (
    <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
      <div className="min-w-0">
        {eyebrow && <div className="mb-1 text-[12px] font-medium text-slate-500">{eyebrow}</div>}
        <h1 className="text-[22px] font-semibold tracking-tight">{title}</h1>
        {description && <p className="mt-1 max-w-3xl text-[13.5px] text-slate-600">{description}</p>}
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
    </div>
  );
}

export function Stat({ label, value, hint, tone = "default", icon: Icon }: {
  label: string; value: ReactNode; hint?: ReactNode; tone?: "default" | "good" | "bad" | "warn" | "brand"; icon?: LucideIcon;
}) {
  const tones = {
    default: "text-slate-900", good: "text-green-700", bad: "text-red-700", warn: "text-amber-700", brand: "text-brand-700",
  };
  return (
    <Card className="flex flex-col gap-1">
      <div className="flex items-center justify-between text-[12px] font-medium text-slate-500">
        <span>{label}</span>
        {Icon && <Icon className="size-4 text-slate-400" strokeWidth={1.75} />}
      </div>
      <div className={cx("tnum text-[26px] font-semibold leading-tight tracking-tight", tones[tone])}>{value}</div>
      {hint && <div className="text-[12px] text-slate-500">{hint}</div>}
    </Card>
  );
}

export function Spinner({ label = "Loading" }: { label?: string }) {
  return (
    <div className="flex items-center justify-center gap-2 py-16 text-slate-500">
      <Loader2 className="size-5 animate-spin" />
      <span className="text-[13px]">{label}</span>
    </div>
  );
}

export function Empty({ title, description, icon: Icon, action }: {
  title: string; description?: ReactNode; icon?: LucideIcon; action?: ReactNode;
}) {
  return (
    <div className="flex flex-col items-center justify-center px-6 py-14 text-center">
      {Icon && (
        <div className="mb-3 flex size-10 items-center justify-center rounded-full bg-slate-100">
          <Icon className="size-5 text-slate-500" strokeWidth={1.75} />
        </div>
      )}
      <div className="text-[14px] font-semibold text-slate-800">{title}</div>
      {description && <div className="mt-1 max-w-md text-[13px] text-slate-500">{description}</div>}
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}

export function ErrorState({ error }: { error: unknown }) {
  return (
    <Alert tone="error" title="Something went wrong">
      {error instanceof Error ? error.message : String(error)}
    </Alert>
  );
}

const alertTones = {
  info: { box: "border-blue-200 bg-blue-50 text-blue-900", icon: Info, ic: "text-blue-600" },
  warning: { box: "border-amber-200 bg-amber-50 text-amber-900", icon: AlertTriangle, ic: "text-amber-600" },
  error: { box: "border-red-200 bg-red-50 text-red-900", icon: XCircle, ic: "text-red-600" },
  success: { box: "border-green-200 bg-green-50 text-green-900", icon: CheckCircle2, ic: "text-green-600" },
};

export function Alert({ tone = "info", title, children, className }: {
  tone?: keyof typeof alertTones; title?: ReactNode; children?: ReactNode; className?: string;
}) {
  const t = alertTones[tone];
  const Icon = t.icon;
  return (
    <div className={cx("flex gap-3 rounded-lg border px-4 py-3 text-[13px]", t.box, className)}>
      <Icon className={cx("mt-0.5 size-4 shrink-0", t.ic)} />
      <div className="min-w-0">
        {title && <div className="font-semibold">{title}</div>}
        {children && <div className={cx(title && "mt-0.5", "opacity-90")}>{children}</div>}
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------------ */
/* Tabs, toggles, segmented control                                           */
/* ------------------------------------------------------------------------ */
export function Tabs<T extends string>({ tabs, value, onChange }: {
  tabs: { key: T; label: string; count?: number }[]; value: T; onChange: (k: T) => void;
}) {
  return (
    <div className="mb-5 flex gap-1 overflow-x-auto border-b border-slate-200" role="tablist">
      {tabs.map((t) => (
        <button
          key={t.key}
          role="tab"
          aria-selected={value === t.key}
          onClick={() => onChange(t.key)}
          className={cx(
            "-mb-px flex items-center gap-2 whitespace-nowrap border-b-2 px-3 py-2.5 text-[13px] font-medium transition-colors",
            value === t.key ? "border-brand-700 text-brand-800" : "border-transparent text-slate-500 hover:text-slate-800",
          )}
        >
          {t.label}
          {t.count !== undefined && (
            <span className={cx("tnum rounded-full px-1.5 text-[11px]", value === t.key ? "bg-brand-100 text-brand-800" : "bg-slate-100 text-slate-600")}>
              {t.count}
            </span>
          )}
        </button>
      ))}
    </div>
  );
}

export function Segmented<T extends string>({ options, value, onChange }: {
  options: { key: T; label: string }[]; value: T; onChange: (k: T) => void;
}) {
  return (
    <div className="inline-flex rounded-md border border-slate-300 bg-white p-0.5 shadow-xs">
      {options.map((o) => (
        <button
          key={o.key}
          onClick={() => onChange(o.key)}
          className={cx(
            "rounded px-3 py-1 text-[12.5px] font-medium transition-colors",
            value === o.key ? "bg-brand-700 text-white" : "text-slate-600 hover:text-slate-900",
          )}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function Toggle({ checked, onChange, label, description }: {
  checked: boolean; onChange: (v: boolean) => void; label: ReactNode; description?: ReactNode;
}) {
  return (
    <label className="flex cursor-pointer items-start gap-3">
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        onClick={() => onChange(!checked)}
        className={cx("relative mt-0.5 inline-flex h-5 w-9 shrink-0 rounded-full transition-colors", checked ? "bg-brand-700" : "bg-slate-300")}
      >
        <span className={cx("absolute top-0.5 size-4 rounded-full bg-white shadow transition-transform", checked ? "translate-x-4.5" : "translate-x-0.5")} />
      </button>
      <span>
        <span className="block text-[13px] font-medium text-slate-800">{label}</span>
        {description && <span className="block text-[12px] text-slate-500">{description}</span>}
      </span>
    </label>
  );
}

export function Field({ label, children, hint }: { label: string; children: ReactNode; hint?: ReactNode }) {
  return (
    <div>
      <span className="label">{label}</span>
      {children}
      {hint && <p className="mt-1 text-[12px] text-slate-500">{hint}</p>}
    </div>
  );
}

export function KV({ items, cols = 2 }: { items: [string, ReactNode][]; cols?: 1 | 2 | 3 }) {
  return (
    <dl className={cx("grid gap-x-6 gap-y-3", cols === 3 ? "sm:grid-cols-3" : cols === 2 ? "sm:grid-cols-2" : "")}>
      {items.map(([k, v]) => (
        <div key={k} className="min-w-0">
          <dt className="text-[12px] text-slate-500">{k}</dt>
          <dd className="mt-0.5 break-words text-[13.5px] text-slate-900">{v || <span className="text-slate-400">—</span>}</dd>
        </div>
      ))}
    </dl>
  );
}

export function Modal({ open, onClose, title, children, footer }: {
  open: boolean; onClose: () => void; title: string; children: ReactNode; footer?: ReactNode;
}) {
  if (!open) return null;
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/40 p-4" onMouseDown={onClose}>
      <div className="w-full max-w-lg rounded-lg bg-white shadow-xl" onMouseDown={(e) => e.stopPropagation()} role="dialog" aria-modal>
        <div className="border-b border-slate-200 px-5 py-4 text-[15px] font-semibold">{title}</div>
        <div className="px-5 py-4">{children}</div>
        {footer && <div className="flex justify-end gap-2 border-t border-slate-200 bg-slate-50 px-5 py-3">{footer}</div>}
      </div>
    </div>
  );
}

export function ProgressBar({ value, tone = "brand" }: { value: number; tone?: "brand" | "good" | "bad" | "warn" }) {
  const c = { brand: "bg-brand-600", good: "bg-green-600", bad: "bg-red-600", warn: "bg-amber-500" }[tone];
  return (
    <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-100">
      <div className={cx("h-full rounded-full", c)} style={{ width: `${Math.max(0, Math.min(100, value))}%` }} />
    </div>
  );
}
