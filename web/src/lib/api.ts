export type Envelope<T> = { ok: true; data: T } | { ok: false; code: string; message: string; detail?: any };

export class ApiError extends Error {
  code: string;
  status: number;
  detail: any;
  constructor(message: string, code: string, status: number, detail?: any) {
    super(message);
    this.code = code;
    this.status = status;
    this.detail = detail;
  }
}

const TOKEN_KEY = "mms.token";

export function getToken(): string {
  return localStorage.getItem(TOKEN_KEY) || "";
}
export function setToken(value: string): void {
  if (value) localStorage.setItem(TOKEN_KEY, value);
  else localStorage.removeItem(TOKEN_KEY);
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers: Record<string, string> = { ...(init.headers as Record<string, string>) };
  if (init.body && !headers["Content-Type"]) headers["Content-Type"] = "application/json";
  const token = getToken();
  if (token) headers["Authorization"] = `Bearer ${token}`;

  const response = await fetch(`/api${path}`, { ...init, headers });
  const text = await response.text();
  let body: any = null;
  try {
    body = text ? JSON.parse(text) : null;
  } catch {
    throw new ApiError(text.slice(0, 300) || "响应不是 JSON", "BAD_RESPONSE", response.status);
  }
  if (!response.ok || !body?.ok) {
    throw new ApiError(
      body?.message || `请求失败（${response.status}）`,
      body?.code || "HTTP_ERROR",
      response.status,
      body?.detail,
    );
  }
  return body.data as T;
}

export const api = {
  get: <T>(path: string) => request<T>(path),
  post: <T>(path: string, body?: unknown) =>
    request<T>(path, { method: "POST", body: body === undefined ? undefined : JSON.stringify(body) }),
  put: <T>(path: string, body?: unknown) =>
    request<T>(path, { method: "PUT", body: body === undefined ? undefined : JSON.stringify(body) }),
  del: <T>(path: string) => request<T>(path, { method: "DELETE" }),
};

// --------------------------------------------------------------------------- //
export type Level = "pass" | "warn" | "block";

export interface CheckResult {
  id: string;
  level: Level;
  message: string;
  count?: number | null;
  detail?: Record<string, any>;
  samples?: Array<Record<string, any>>;
  fix?: string | null;
}

export interface HealthReport {
  verdict: Level;
  generated_at: string;
  dataset_rows: number;
  max_seq_len: number;
  tokens_max: number;
  required_len: number;
  suggested_max_seq_len: number;
  checks: CheckResult[];
}

export interface RunSpec {
  run_id: string;
  task_id: string;
  status: "queued" | "preparing" | "training" | "evaluating" | "done" | "failed" | "cancelled";
  created_at: string;
  updated_at: string;
  fingerprint: string;
  base: { name: string; path: string; format: string; sha256?: string | null; params_m?: number | null };
  engine: { name: string; version: string };
  dataset: {
    rows: number;
    tokens_max: number;
    sha256: string;
    holdout_rows?: number;
    generalization_rows?: number;
    intents: Record<string, number>;
  };
  hyperparams: {
    epochs: number;
    batch_size: number;
    learning_rate: number;
    max_seq_len: number;
    lora_rank: number;
    dtype: string;
    seed: number;
    pad_strategy?: "fixed" | "bucket";
    accumulation_steps?: number;
  };
  eval: Record<string, number>;
  artifacts: string[];
  error?: { code: string; message: string } | null;
}

export interface RunListItem {
  run_id: string;
  task_id: string;
  status: RunSpec["status"];
  created_at: string;
  updated_at: string;
  engine: string;
  base_name: string;
  rows: number;
  epochs: number;
  batch_size: number;
  max_seq_len: number;
  health: Level | null;
  intent_accuracy: number | null;
  param_exact: number | null;
  parse_failure: number | null;
  gatePassed: boolean | null;
  error_code: string | null;
  error_message: string | null;
}

export interface GateResult {
  passed: boolean;
  failed: string[];
  thresholds: Record<string, number>;
}

export interface SplitScore {
  total: number;
  correct: number;
  accuracy: number;
  samples: Array<{ text: string; gt: string; pred?: string | null; raw: string }>;
}

export interface EvalReport {
  run_id: string;
  mode: string;
  /** 0 = 旧版本评测（无 holdout，指标不可与新版对比） */
  split_version: number;
  overall: { intent_accuracy?: number; param_exact?: number; parse_failure?: number };
  per_intent: Array<{ intent: string; total: number; correct: number; accuracy: number }>;
  confusion: Array<{ gt: string; pred: string; count: number }>;
  misclassified: Array<{ text: string; gt: string; pred?: string | null; raw: string }>;
  holdout: SplitScore;
  generalization: SplitScore;
  splits: Record<string, number>;
  gate: GateResult;
  holdout_gate: GateResult;
  /** 发布门禁：holdout + 泛化集都必须存在且达标；旧 eval.json 没有此字段 */
  release_gate?: GateResult;
  evaluated_segments?: string[];
}

export interface CompareResult {
  a: {
    runId: string;
    status: string;
    createdAt: string;
    splitVersion: number;
    gate: GateResult;
    holdoutGate: GateResult;
    releaseGate?: GateResult;
  };
  b: CompareResult["a"];
  metrics: Record<string, { a: number | null; b: number | null; delta: number | null }>;
  perIntent: Array<{
    intent: string;
    a: { total: number; correct: number; accuracy: number } | null;
    b: { total: number; correct: number; accuracy: number } | null;
    delta: number | null;
  }>;
  confusion: Array<{ pair: string; a: number; b: number; delta: number }>;
  splits: {
    a: Record<string, number>;
    b: Record<string, number>;
    holdout: { a: SplitScore; b: SplitScore };
    generalization: { a: SplitScore; b: SplitScore };
  };
  envDiff: Array<{ field: string; a: any; b: any }>;
  comparable: boolean;
}

export interface InferResult {
  ok: boolean;
  runId: string;
  prompt: string;
  text: string;
  pred: { name: string; arguments: Record<string, any> } | null;
  parsed: boolean;
  elapsed_s: number;
  peak_vram_mb: number;
}

export interface MistakeSummary {
  available: number;
  skippedBacktest: number;
}

export interface SchemaTool {
  name: string;
  hasParameters: boolean;
  samples: number;
  keys: string[];
  required: string[];
  properties: Record<string, any>;
  conflicts: Record<string, string[]>;
  schema: Record<string, any> | null;
  catalogParams: string[];
}

export interface SchemaResponse {
  tools: SchemaTool[];
  summary: Record<string, any>;
  fragment: string;
  rows: number;
}

export interface StreamEvent {
  t: string;
  seq?: number;
  ts?: number;
  stage?: string;
  step?: number;
  total_steps?: number;
  loss?: number;
  lr?: number;
  eta_s?: number;
  gpu_mem_mb?: number;
  epoch?: number;
  epochs?: number;
  line?: string;
  message?: string;
  code?: string;
  scope?: string;
  [key: string]: any;
}

export interface TaskSummary {
  id: string;
  name: string;
  kind: string;
  base: string;
  version: number;
  generationMode: string;
  datasetRows: number;
  dataset: { exists?: boolean; rows?: number; per_intent?: Record<string, number>; sha256?: string };
  pendingReview: number;
  tools: number;
  checks: Record<string, number>;
  updatedAt: string | null;
}

export interface TaskDetail extends Omit<TaskSummary, "tools"> {
  yaml: string;
  systemPrompt: string | null;
  tools: Array<Record<string, any>>;
  catalog: string | null;
  build: Record<string, any> | null;
  review: Record<string, any>;
  health: HealthReport | null;
  evaluation?: {
    holdout: string | null;
    holdoutRows: number;
    generalization: { rows: number; per_intent: number };
  };
}

export interface ModelEntry {
  id: string;
  name: string;
  path: string;
  source: string;
  repo: string;
  revision: string;
  format: string;
  sha256?: string | null;
  bytes: number;
  sizeMb: number;
  exists: boolean;
  linked: boolean;
  params_m?: number | null;
  referencedBy: string[];
}

export interface EnvItem {
  id: string;
  label: string;
  level: Level;
  ok: boolean;
  message: string;
  command?: string | null;
  optional?: boolean;
}
export interface EnvGroup {
  id: string;
  label: string;
  ok: boolean;
  warn?: boolean;
  items: EnvItem[];
}

export interface SystemInfo {
  version: string;
  home: string;
  host: string;
  port: number;
  remote: boolean;
  env: Record<string, any>;
  activeRun: { runId: string; status: string } | null;
  queue?: Array<{ runId: string; position: number; taskId: string }>;
  engine: { minimindRepo: string; minimindRepoExists: boolean; llamaCpp: string | null };
  frontendBuilt: boolean;
}

export interface PublishJob {
  jobId: string;
  kind: "export" | "publish";
  runId: string;
  state: "queued" | "running" | "done" | "failed" | "cancelled";
  target?: string | null;
  repo?: string | null;
  formats?: string[];
  uploaded?: string[];
  skipped?: string[];
  files?: Array<{ format?: string; path: string; bytes: number }>;
  url?: string | null;
  error?: string | null;
  startedAt: number;
  endedAt?: number | null;
}

export interface FormatState {
  format: string;
  label: string;
  available: boolean;
  reason: string | null;
  state: string;
  bytes?: number | null;
  files: string[];
  error?: string | null;
  updatedAt?: string | null;
}
