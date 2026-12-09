export type Verdict = "COMPLIANT" | "NON_COMPLIANT" | "REVIEW_REQUIRED" | "INCONCLUSIVE";
export type Severity = "CRITICAL" | "HIGH" | "MEDIUM" | "LOW" | "INFO";
export type CheckResult = "PASS" | "FAIL" | "WARNING" | "REQUIRES_HUMAN_REVIEW" | "NOT_APPLICABLE";

export interface User {
  id: number;
  username: string;
  full_name: string;
  email: string;
  role: string;
  role_label: string;
  designation: string;
  jurisdiction: string;
  permissions: string[];
}

export interface DemoAccount {
  username: string;
  password: string;
  full_name: string;
  role: string;
  role_label: string;
  designation: string;
}

export interface Meta {
  app: string;
  ruleset: { title: string; version: string; rule_count: number };
  engines: { key: string; label: string }[];
  default_engine: string;
  llm_enabled: boolean;
  dataset_count: number;
  max_upload_mb: number;
  allowed_image_types: string[];
}

export interface InspectionSummary {
  id: number;
  reference: string;
  created_at: string;
  status: string;
  verdict: Verdict;
  verdict_label: string;
  score: number;
  product: string;
  manufacturer: string;
  product_id: number | null;
  category: string;
  category_label: string;
  location: string;
  inspector: string;
  is_demo: boolean;
}

export interface OcrLine {
  index: number;
  text: string;
  raw_text: string;
  confidence: number;
  bbox: [number, number, number, number];
  char_height_px: number;
}

export interface InspectionImage {
  id: number;
  key: string;
  category: string;
  category_label: string;
  filename: string;
  width: number;
  height: number;
  quality: { score: number; blur: number; contrast: number; brightness: number; skew: number };
  plausibility: number | null;
  panel: string | null;
  has_processed: boolean;
  ocr: OcrLine[];
}

export interface Declaration {
  field: string;
  label: string;
  value: string;
  confidence: number;
  source: string;
  raw_text: string;
  image_id: number | null;
  present: boolean;
}

export interface Check {
  id: number;
  rule_id: string;
  title: string;
  category: string;
  legal_reference: string;
  severity: Severity;
  requirement: string;
  applicability: string;
  recommended_action: string;
  applicability_mode: string;
  result: CheckResult;
  field: string;
  field_label: string;
  expected: string;
  detected: string;
  reason: string;
  confidence: number;
}

export interface Evidence {
  id: number;
  caption: string;
  snippet: string;
  image_id: number | null;
  bbox: [number, number, number, number];
  has_crop: boolean;
  user_supplied: boolean;
}

export interface Decision {
  id: number;
  decision: string;
  comment: string;
  reviewer: string;
  created_at: string;
}

export interface Violation {
  id: number;
  ref: string;
  inspection_id: number;
  rule_id: string;
  title: string;
  category: string;
  requirement: string;
  severity: Severity;
  status: string;
  status_label: string;
  field: string;
  field_label: string;
  expected: string;
  detected: string;
  reason: string;
  confidence: number;
  legal_reference: string;
  recommended_action: string;
  created_at: string;
  evidence: Evidence[];
  decisions: Decision[];
  inspection?: InspectionSummary;
}

export interface ReportRow {
  id: number;
  ref?: string;
  report_ref?: string;
  fmt: string;
  filename: string;
  size_bytes: number;
  generated_by: string;
  created_at: string;
  inspection_id: number;
  inspection_ref?: string;
}

export interface ComparisonRow {
  field: string;
  package: string;
  listing: string;
  result: string;
  similarity: number;
  detail: string;
}

export interface Scores {
  overall: number;
  completeness: number;
  content: number;
  readability: number;
  consistency: number;
}

export interface InspectionDetail extends InspectionSummary {
  remarks: string;
  ruleset_version: string;
  ocr_engine: string;
  llm_assisted: boolean;
  processing_ms: number;
  inspector_id: number | null;
  category_confidence: number;
  is_imported: boolean;
  demo_scenario: string;
  scores: Scores;
  product_detail: { brand: string; generic: string; manufacturer: string; net_quantity: string; country_of_origin: string };
  counts: { pass: number; fail: number; review: number; warning: number; na: number };
  meta: {
    reliability: number | null;
    reliability_gate_tripped: boolean;
    illegible_share?: number;
    partial_illegibility?: boolean;
    corrections: [string, string][];
    warnings: string[];
    rationale: string[];
    comparison: {
      consistency_score: number;
      price_exceeds_mrp: boolean;
      package_mrp: number | null;
      listing_mrp: number | null;
      listing_selling_price: number | null;
      notes: string[];
      rows: ComparisonRow[];
    } | null;
    classification: { category: string; confidence: number; is_imported: boolean; import_evidence: string[]; matched_terms: string[] } | null;
  };
  images: InspectionImage[];
  declarations: Declaration[];
  checks: Check[];
  violations: Violation[];
  reports: ReportRow[];
}

export interface SimScore extends Scores {
  verdict: Verdict;
  verdict_label: string;
}

export interface Remediation {
  baseline: SimScore;
  all_fixed: SimScore;
  findings: {
    rule_id: string;
    title: string;
    severity: Severity;
    result: CheckResult;
    field: string;
    field_label: string;
    reason: string;
    fix: string;
    gain: number;
    legal_reference: string;
  }[];
  draft: { field: string; label: string; text: string; source: "detected" | "computed" | "placeholder" }[];
}

export interface CountItem {
  key: string;
  count: number;
}

export interface ActivityPoint {
  date: string;
  COMPLIANT: number;
  NON_COMPLIANT: number;
  REVIEW_REQUIRED: number;
  INCONCLUSIVE: number;
}

export interface RiskRow {
  entity: string;
  inspections: number;
  avg_score: number;
  findings: number;
  findings_per_inspection: number;
  critical_high: number;
  repeat_rules: string;
  days_since: number;
  risk_score: number;
  risk_band: "High" | "Elevated" | "Moderate" | "Low";
  why: string;
  is_demo: boolean;
}

export interface Scenario {
  key: string;
  title: string;
  description: string;
  expected: string;
  calibration: Record<string, unknown> | null;
  images: { index: number; filename: string; category: string }[];
}

export interface DatasetItem {
  item_id: string;
  barcode: string;
  panel: string;
  title: string;
  product_name: string;
  brand: string;
  net_quantity: string;
  country_of_origin: string;
  filename: string;
}
