export const fmtDate = (iso?: string | null, withTime = false) => {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "—";
  return d.toLocaleString("en-IN", {
    day: "2-digit", month: "short", year: "numeric",
    ...(withTime ? { hour: "2-digit", minute: "2-digit" } : {}),
  });
};

export const fmtNum = (n?: number | null, digits = 0) =>
  n === null || n === undefined || Number.isNaN(n) ? "—" : n.toLocaleString("en-IN", { maximumFractionDigits: digits, minimumFractionDigits: digits });

export const fmtPct = (n?: number | null, digits = 0) => (n === null || n === undefined ? "—" : `${fmtNum(n, digits)}%`);

export const fmtBytes = (n?: number | null) => {
  if (!n) return "—";
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / 1024 / 1024).toFixed(1)} MB`;
};

export const titleCase = (s?: string | null) =>
  (s ?? "").replace(/_/g, " ").toLowerCase().replace(/\b\w/g, (c) => c.toUpperCase());

export const timeAgo = (iso?: string | null) => {
  if (!iso) return "—";
  const s = (Date.now() - new Date(iso).getTime()) / 1000;
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
  if (s < 86400 * 30) return `${Math.floor(s / 86400)} d ago`;
  return fmtDate(iso);
};

const ENUM_LABELS: Record<string, string> = {
  NON_COMPLIANT: "Non-compliant",
  REVIEW_REQUIRED: "Review required",
  AI_FLAGGED: "Flagged",
  REQUIRES_FIELD_VERIFICATION: "Field verification",
  REQUIRES_HUMAN_REVIEW: "Review",
  UNDER_REVIEW: "Under review",
  NOT_APPLICABLE: "Not applicable",
  PERSONAL_CARE: "Personal care",
};

/** Human label for an API enum value. */
export const enumLabel = (s?: string | null) => (s && ENUM_LABELS[s]) || titleCase(s);
