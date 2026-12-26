export type Severity = "pass" | "info" | "warn" | "fail" | "skip";
export type FaultKind = "missing" | "invalid" | "duplicate" | "outlier";

export interface Issue {
  column: string | null;
  message: string;
  severity: Severity;
  code: string;
  kind: FaultKind | null;
  count: number | null;
  rate: number | null;
  samples: { row: number; value: unknown }[];
  fix: string;
}

export interface CheckResult {
  check_name: string;
  description: string;
  score: number;
  severity: Severity;
  issues: Issue[];
}

export interface ColumnProfile {
  name: string;
  dtype: string;
  role: string;
  missing_rate: number;
  n_unique: number | null;
  stats: Record<string, number | string>;
  histogram: { lo: number; hi: number; counts: number[]; outside: number } | null;
  top_values: [string, number][] | null;
}

export type Lanes = Partial<Record<FaultKind, number[]>>;

export interface Report {
  dataset_source: string;
  n_rows: number;
  n_cols: number;
  n_rows_affected: number;
  score: {
    overall: number;
    grade: string;
    breakdown: Record<string, number>;
  };
  results: CheckResult[];
  gate: { passed: boolean; reasons: string[] };
  waived: Issue[];
  profile: ColumnProfile[];
  fault_map: {
    n_rows: number;
    edges: number[];
    columns: Record<string, Lanes>;
    rows: Lanes;
  } | null;
  metadata: { created_at?: string; has_contract?: boolean; samples_removed?: boolean };
}

export type DriftLevel = "none" | "moderate" | "severe";

export type DriftPlot =
  | { kind: "histogram"; lo: number; hi: number; ref: number[]; cur: number[] }
  | { kind: "categories"; names: string[]; ref: number[]; cur: number[] };

export interface DriftColumn {
  column: string;
  dtype: string;
  severity: DriftLevel;
  psi: number | null;
  js_distance: number | null;
  missing_ref: number;
  missing_cur: number;
  note: string;
  reasons: string[];
  plot: DriftPlot | null;
}

export interface DriftReport {
  reference_source: string;
  current_source: string;
  n_ref_rows: number;
  n_cur_rows: number;
  overall_severity: DriftLevel;
  passed: boolean;
  n_drifted_columns: number;
  schema_diff: {
    added: string[];
    removed: string[];
    type_changed: Record<string, { from: string; to: string }>;
  };
  skipped: Record<string, string>;
  column_results: DriftColumn[];
}

export interface Run {
  id: number;
  created_at: string;
  dataset: string;
  score: number;
  passed: boolean;
  n_rows: number;
  n_serious: number;
}

/** What the page was opened with. A saved report has only `report` or `drift`. */
export interface Boot {
  mode?: "server" | "demo";
  version?: string;
  report?: Report;
  drift?: DriftReport;
  samples?: Sample[];
  pairs?: Pair[];
  /** Demo only: where to get the Python package. */
  wheel?: string;
}

export interface Sample {
  id: string;
  title: string;
  about: string;
  look: string;
  file: string;
  rules: string;
  /** Where a real file comes from. Empty for made-up data. */
  source: string;
}

export interface Pair {
  id: string;
  title: string;
  about: string;
  look: string;
  files: [string, string];
}
