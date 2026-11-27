import type { ReactNode } from "react";
import type { Interval, RunInfo } from "../lib/api";
import { fmtCI, METRIC_LABELS, shortModel } from "../lib/util";

export function Card(props: { title?: ReactNode; sub?: ReactNode; actions?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={`card ${props.className || ""}`}>
      {(props.title || props.actions) && (
        <header className="card-head">
          <div>
            {props.title && <h3>{props.title}</h3>}
            {props.sub && <div className="card-sub">{props.sub}</div>}
          </div>
          {props.actions && <div className="card-actions">{props.actions}</div>}
        </header>
      )}
      <div className="card-body">{props.children}</div>
    </section>
  );
}

export function PageHeader(props: { title: string; sub?: ReactNode; children?: ReactNode }) {
  return (
    <div className="page-head">
      <div>
        <h1>{props.title}</h1>
        {props.sub && <p className="page-sub">{props.sub}</p>}
      </div>
      {props.children && <div className="page-controls">{props.children}</div>}
    </div>
  );
}

export function SyntheticBadge({ on, title }: { on: boolean | undefined; title?: string }) {
  if (!on) return <span className="badge badge-real" title={title || "Results computed on real recorded data"}>real data</span>;
  return (
    <span className="badge badge-synth" title={title || "SYNTHETIC validation data, verifies implementation only; not model results"}>
      SYNTHETIC
    </span>
  );
}

export function SyntheticBanner({ show }: { show: boolean | undefined }) {
  if (!show) return null;
  return (
    <div className="banner banner-synth" role="note">
      <b>Synthetic data.</b> The selected results come from the SurgOS synthetic validation benchmark. They verify implementation behaviour on data with known ground truth and are <b>not</b> results of any real world model.
    </div>
  );
}

export function OriginTag({ origin }: { origin?: string }) {
  if (!origin) return null;
  const title = origin === "upstream" ? "Defined by NVIDIA Cosmos-H-Surgical-Simulator evaluation" : origin === "surgos" ? "Proposed by SurgOS (not externally validated)" : "Established metric";
  return (
    <span className={`tag tag-${origin}`} title={title}>
      {origin}
    </span>
  );
}

export function Unavailable({ reason, compact }: { reason?: string | null; compact?: boolean }) {
  return (
    <span className={`unavail ${compact ? "compact" : ""}`} title={reason || "unavailable"}>
      unavailable{!compact && reason ? <span className="unavail-reason">: {reason}</span> : null}
    </span>
  );
}

export function MetricValue({ iv, digits = 3, showN = true }: { iv?: Interval; digits?: number; showN?: boolean }) {
  if (!iv) return <span className="muted">-</span>;
  const { est, ci } = fmtCI(iv, digits);
  if (iv.estimate === null || iv.estimate === undefined) {
    const reasons = iv.unavailable_reasons ? Object.entries(iv.unavailable_reasons).map(([r, n]) => `${n}× ${r}`).join("\n") : "";
    return <Unavailable compact reason={reasons || "no available values"} />;
  }
  return (
    <span className="metric-value" title={`${iv.method}; ${iv.n_clusters} episodes, ${iv.n_obs} samples${iv.unavailable_reasons && Object.keys(iv.unavailable_reasons).length ? "\nunavailable: " + JSON.stringify(iv.unavailable_reasons) : ""}`}>
      <span className="mono">{est}</span>
      {ci && <span className="ci mono"> {ci}</span>}
      {showN && iv.n_available !== undefined && iv.n_total !== undefined && iv.n_available < iv.n_total && <span className="nbadge">{iv.n_available}/{iv.n_total}</span>}
    </span>
  );
}

export function MetricName({ k, origin }: { k: string; origin?: string }) {
  const m = METRIC_LABELS[k];
  return (
    <span title={m?.hint}>
      {m?.label || k}
      {m?.unit && <span className="muted"> ({m.unit})</span>} <OriginTag origin={origin} />
    </span>
  );
}

export function Select<T extends string>(props: { label: string; value: T; options: { value: T; label: string }[]; onChange: (v: T) => void; width?: number }) {
  return (
    <label className="select">
      <span>{props.label}</span>
      <select value={props.value} onChange={(e) => props.onChange(e.target.value as T)} style={{ width: props.width }}>
        {props.options.map((o) => (
          <option key={o.value} value={o.value}>
            {o.label}
          </option>
        ))}
      </select>
    </label>
  );
}

export function RunPicker(props: { runs: RunInfo[]; runId: string; onRun: (r: string) => void; models?: string[]; model?: string; onModel?: (m: string) => void }) {
  return (
    <>
      <Select label="Run" value={props.runId} onChange={props.onRun} width={280} options={props.runs.map((r) => ({ value: r.run_id, label: `${r.name}${r.synthetic ? " [SYNTHETIC]" : ""} · ${r.run_id.slice(0, 15)}` }))} />
      {props.models && props.onModel && <Select label="Model" value={props.model || ""} onChange={props.onModel} options={props.models.map((m) => ({ value: m, label: shortModel(m) + (m.startsWith("SYNTHETIC") ? " (synthetic)" : "") }))} />}
    </>
  );
}

export function Loading({ what }: { what?: string }) {
  return <div className="state loading">Loading{what ? ` ${what}` : ""}…</div>;
}

export function ErrorBox({ error }: { error?: Error }) {
  if (!error) return null;
  return <div className="state error">Error: {error.message}</div>;
}

export function Empty({ children }: { children: ReactNode }) {
  return <div className="state empty">{children}</div>;
}

export function KV({ items }: { items: [ReactNode, ReactNode][] }) {
  return (
    <dl className="kv">
      {items.map(([k, v], i) => (
        <div key={i}>
          <dt>{k}</dt>
          <dd>{v}</dd>
        </div>
      ))}
    </dl>
  );
}

export function Stat(props: { label: string; value: ReactNode; sub?: ReactNode }) {
  return (
    <div className="stat">
      <div className="stat-label">{props.label}</div>
      <div className="stat-value">{props.value}</div>
      {props.sub && <div className="stat-sub">{props.sub}</div>}
    </div>
  );
}
