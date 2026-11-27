// Thin typed client for the SurgOS FastAPI backend. Every value rendered by the UI comes from these
// endpoints, which read persisted run results; the UI never computes new scientific numbers itself.

export type Interval = {
  estimate: number | null;
  lo: number | null;
  hi: number | null;
  n_clusters: number;
  n_obs: number;
  method: string;
  level?: number;
  n_available?: number;
  n_total?: number;
  unavailable_reasons?: Record<string, number>;
};

export type RunInfo = {
  run_id: string;
  name: string;
  description?: string;
  created: string;
  finished?: string;
  status: string;
  n_samples: number;
  n_errors: number;
  n_counterfactual_episodes: number;
  models: string[];
  synthetic: boolean;
  all_synthetic?: boolean;
  wall_time_s?: number;
  source?: string;
  metric_config_hash?: string;
};

export type Detection = {
  detection_id: string;
  sample_id: string;
  category: string;
  frame_start: number;
  frame_end: number;
  score: number;
  severity: string;
  detector: string;
  evidence: Record<string, unknown>;
  params: Record<string, unknown>;
  basis: string;
  context: string;
  model?: string;
  dataset?: string;
  synthetic?: boolean;
  reviews?: Review[];
};

export type Review = {
  review_id: number;
  detection_id: string;
  reviewer: string;
  verdict: "confirm" | "reject" | "uncertain";
  corrected_category?: string | null;
  notes?: string | null;
  time_spent_ms?: number | null;
  created: number;
};

export type SampleRow = {
  model: string;
  sample_id: string;
  dataset: string;
  procedure?: string;
  embodiment: string;
  episode_id: string;
  episode_key: string;
  seed: number | null;
  synthetic: boolean;
  status: string;
  error?: string;
  frames: number;
  resolution: [number, number] | null;
  scalars: Record<string, number | null>;
  availability: Record<string, string>;
  n_failures: number;
  has_labels: boolean;
};

export class ApiError extends Error {
  status: number;
  body: unknown;
  constructor(status: number, message: string, body: unknown) {
    super(message);
    this.status = status;
    this.body = body;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const r = await fetch(path, { ...init, headers: { "Content-Type": "application/json", ...(init?.headers || {}) } });
  const text = await r.text();
  let body: unknown = text;
  try {
    body = text ? JSON.parse(text) : null;
  } catch {
    /* non-JSON */
  }
  if (!r.ok) {
    const detail = (body as { detail?: string; reason?: string })?.detail || (body as { reason?: string })?.reason || r.statusText;
    throw new ApiError(r.status, String(detail), body);
  }
  return body as T;
}

const qs = (p: Record<string, string | number | boolean | undefined | null>) =>
  Object.entries(p)
    .filter(([, v]) => v !== undefined && v !== null && v !== "")
    .map(([k, v]) => `${encodeURIComponent(k)}=${encodeURIComponent(String(v))}`)
    .join("&");

export const api = {
  health: () => request<{ version: string; workspace: string; n_runs: number }>("/api/health"),
  overview: () => request<any>("/api/overview"),
  runs: () => request<RunInfo[]>("/api/runs"),
  run: (rid: string) => request<{ manifest: any; summary: any; has_baseline: boolean; has_report: boolean }>(`/api/runs/${rid}`),
  samples: (rid: string, model?: string) => request<SampleRow[]>(`/api/runs/${rid}/samples?${qs({ model })}`),
  sample: (rid: string, model: string, sample: string) => request<any>(`/api/runs/${rid}/sample?${qs({ model, sample })}`),
  actions: (rid: string, model: string, sample: string, cf?: string) => request<any>(`/api/runs/${rid}/actions?${qs({ model, sample, cf })}`),
  counterfactual: (rid: string, model?: string) => request<any[]>(`/api/runs/${rid}/counterfactual?${qs({ model })}`),
  failures: (rid: string, model?: string) => request<Detection[]>(`/api/runs/${rid}/failures?${qs({ model })}`),
  addReview: (rid: string, body: object) => request<{ review_id: number }>(`/api/runs/${rid}/reviews`, { method: "POST", body: JSON.stringify(body) }),
  addManualEvent: (rid: string, body: object) => request<{ event_id: number }>(`/api/runs/${rid}/manual_events`, { method: "POST", body: JSON.stringify(body) }),
  manualEvents: (rid: string) => request<any[]>(`/api/runs/${rid}/manual_events`),
  logSession: (rid: string, body: object) => request<{ session_id: number }>(`/api/runs/${rid}/sessions`, { method: "POST", body: JSON.stringify(body) }),
  agreement: (rid: string) => request<any>(`/api/runs/${rid}/reviews/agreement`),
  benchmark: (p: { dataset?: string; embodiment?: string; include_synthetic?: boolean }) => request<any[]>(`/api/benchmark?${qs(p)}`),
  compare: (p: { run_a: string; model_a: string; run_b: string; model_b: string; force?: boolean }) => request<any>(`/api/compare?${qs(p)}`),
  baseline: (rid: string) => request<any>(`/api/runs/${rid}/baseline`),
  computeBaseline: (rid: string) => request<any>(`/api/runs/${rid}/baseline`, { method: "POST" }),
  demo: () => request<any>(`/api/demo`, { method: "POST" }),
  job: (jid: string) => request<any>(`/api/jobs/${jid}`),
  docs: () => request<string[]>(`/api/docs`),
  doc: (name: string) => request<{ name: string; markdown: string }>(`/api/docs/${name}`),
  categories: () => request<Record<string, string>>(`/api/categories`),
  frameUrl: (rid: string, model: string, sample: string, t: number, kind: string, overlay: boolean) =>
    `/api/runs/${rid}/frame?${qs({ model, sample, t, kind, overlay: overlay ? "masks" : "none" })}`,
  heatmapUrl: (rid: string, model: string, sample: string, t: number) => `/api/runs/${rid}/heatmap?${qs({ model, sample, t })}`,
  exportUrl: (rid: string, what: string) => `/api/runs/${rid}/export/${what}`,
  reportUrl: (rid: string) => `/api/runs/${rid}/report`,
};
