import { useState } from "react";
import { useSearchParams } from "react-router-dom";
import { Markdown } from "../components/Markdown";
import { Card, Empty, ErrorBox, KV, Loading, PageHeader, RunPicker, SyntheticBadge, SyntheticBanner } from "../components/ui";
import { api } from "../lib/api";
import { useRunSelection } from "../lib/useRunSelection";
import { fmt, relTime, shortModel, useAsync, useInterval } from "../lib/util";

const EXPORTS = [
  ["csv", "Per-sample results (CSV)"],
  ["summary", "Run summary (JSON)"],
  ["samples", "Per-sample records (JSONL)"],
  ["counterfactual", "Counterfactual analysis (JSON)"],
  ["baseline", "Baseline comparison (JSON)"],
  ["manifest", "Reproducibility manifest (JSON)"],
  ["config", "Experiment configuration (JSON)"],
];

export default function Reports() {
  const sel = useRunSelection();
  const [params, setParams] = useSearchParams();
  const run = useAsync(() => (sel.runId ? api.run(sel.runId) : Promise.resolve(null)), [sel.runId]);
  const baseline = useAsync(() => (sel.runId && run.data?.has_baseline ? api.baseline(sel.runId) : Promise.resolve(null)), [sel.runId, run.data?.has_baseline]);
  const docs = useAsync(() => api.docs(), []);
  const doc = params.get("doc") || "";
  const docBody = useAsync(() => (doc ? api.doc(doc) : Promise.resolve(null)), [doc]);
  const [job, setJob] = useState<any>(null);
  const [reportKey, setReportKey] = useState(0);
  useInterval(
    async () => {
      if (!job) return;
      const j = await api.job(job.job_id);
      setJob(j);
      if (j.status !== "running") run.reload();
    },
    job?.status === "running" ? 1500 : null,
  );
  const m = run.data?.manifest;
  return (
    <div className="page">
      <PageHeader title="Research Reports" sub="Publication-quality figures, exports, the reproducibility manifest, baseline comparison and methods documentation.">
        <RunPicker runs={sel.runs} runId={sel.runId} onRun={sel.setRun} />
      </PageHeader>
      <ErrorBox error={run.error} />
      {!sel.runs.length && !sel.runsLoading && <Empty>No runs available.</Empty>}
      {run.loading && <Loading what="run" />}
      {m && (
        <>
          <SyntheticBanner show={m.synthetic} />
          <div className="grid-2">
            <Card title="Report & exports" sub={<>{m.name} <SyntheticBadge on={m.synthetic} /></>}>
              <div className="row">
                <a className="btn" href={api.reportUrl(sel.runId) + (reportKey ? "?rebuild=true" : "")} target="_blank" rel="noreferrer">
                  Open self-contained HTML report
                </a>
                <button className="btn btn-ghost" onClick={async () => { await fetch(api.reportUrl(sel.runId) + "?rebuild=true"); setReportKey((k) => k + 1); run.reload(); }}>
                  Rebuild report & figures
                </button>
              </div>
              <ul className="exports">
                {EXPORTS.map(([k, label]) => (
                  <li key={k}>
                    <a href={api.exportUrl(sel.runId, k)} download>
                      {label}
                    </a>
                    {k === "baseline" && !run.data?.has_baseline && <span className="muted small"> (not computed)</span>}
                  </li>
                ))}
              </ul>
            </Card>
            <Card title="Reproducibility manifest" sub="Recorded automatically for every run.">
              <KV
                items={[
                  ["Run ID", <code>{m.run_id}</code>],
                  ["Created / finished", `${relTime(m.created)} → ${relTime(m.finished)}`],
                  ["Status", m.status],
                  ["Config hash / metric config", <code>{m.config_hash} / {m.metric_config_hash}</code>],
                  ["Seed", String(m.seed)],
                  ["SurgOS / Python", `${m.surgos_version} / ${m.environment?.python}`],
                  ["Platform", m.environment?.platform],
                  ["Repository commit", <code>{m.environment?.repository?.commit?.slice(0, 12) || "-"}{m.environment?.repository?.dirty ? " (modified)" : ""}</code>],
                  ["Packages", <span className="small">{Object.entries(m.environment?.packages || {}).filter(([, v]) => v).map(([k, v]) => `${k} ${v}`).join(" · ")}</span>],
                  ["Inputs", <span className="small">{(m.inputs || []).map((i: any) => `${i.bundle_id} (${i.n_samples} samples, ${Object.keys(i.file_sha256 || {}).length} files hashed)`).join("; ") || m.imported_file}</span>],
                ]}
              />
            </Card>
          </div>
          <Card
            title="Baseline (upstream NVIDIA workflow) vs SurgOS"
            sub="Upstream metric code executed unmodified on the same inputs. Shared-metric agreement, failure localisation, detection accuracy against labels, review-effort proxy and runtime."
            actions={
              !run.data?.has_baseline && m.source !== "upstream-json" ? (
                <button className="btn" disabled={job?.status === "running"} onClick={async () => setJob(await api.computeBaseline(sel.runId))}>
                  {job?.status === "running" ? "Computing…" : "Compute baseline comparison"}
                </button>
              ) : null
            }
          >
            {job?.status === "error" && <div className="state error">{job.error}</div>}
            {baseline.data ? <BaselineView b={baseline.data} /> : run.data?.has_baseline ? <Loading /> : <Empty>Not computed yet for this run.</Empty>}
          </Card>
          {run.data?.has_report && (
            <Card title="Figures" sub="PNG previews; PDF versions are saved next to them in the run's reports/figures directory.">
              <div className="figs" key={reportKey}>
                {["metric_bars", "horizon_l1", "horizon_ssim", "horizon_tcd_px", "horizon_drift_px", "failures_by_category", "counterfactual"].map((f) => (
                  <img key={f} src={`/api/runs/${sel.runId}/figure/${f}.png?k=${reportKey}`} alt={f} onError={(e) => ((e.target as HTMLImageElement).style.display = "none")} />
                ))}
              </div>
            </Card>
          )}
        </>
      )}
      <Card title="Methods documentation & limitations" sub="Rendered from the SurgOS docs directory.">
        <div className="doc-layout">
          <ul className="doc-nav">
            {(docs.data || []).map((d) => (
              <li key={d} className={d === doc ? "active" : ""}>
                <a href="#" onClick={(e) => { e.preventDefault(); setParams((p) => { const n = new URLSearchParams(p); n.set("doc", d); return n; }); }}>
                  {d.replace(/\.md$/, "").replace(/_/g, " ")}
                </a>
              </li>
            ))}
          </ul>
          <div className="doc-body">{doc ? docBody.data ? <Markdown source={docBody.data.markdown} /> : <Loading /> : <div className="muted">Select a document (METRICS, METHODS, EXPERIMENTAL_PROTOCOL, BASELINE_COMPARISON, ATTRIBUTION, VALIDATION_STATUS, …).</div>}</div>
        </div>
      </Card>
    </div>
  );
}

function BaselineView({ b }: { b: any }) {
  return (
    <>
      <div className="muted small">
        Upstream: <code>{b.upstream.path}</code> · sha256 <code>{b.upstream.source_sha256.slice(0, 16)}…</code> · {b.upstream.functions.length} functions executed unmodified
      </div>
      <div className="table-wrap">
      <table className="table">
        <thead>
          <tr>
            <th>Model</th>
            <th>Parity (samples)</th>
            <th>Max |Δ| FDS / GATC / TCD</th>
            <th>Event-level F1: SurgOS vs upstream-L1</th>
            <th>Sample-level F1: SurgOS vs FDS top-k (oracle k)</th>
            <th>Frames to find 80% of events (proxy)</th>
            <th>s/sample: upstream vs SurgOS full</th>
          </tr>
        </thead>
        <tbody>
          {Object.entries(b.per_model).map(([m, e]: any) => {
            const dv = e.detection_vs_labels;
            const a = dv?.event_level_category_agnostic;
            const s = dv?.sample_level;
            const ef = e.review_effort_proxy?.levels?.["80%"];
            return (
              <tr key={m}>
                <td>{shortModel(m)}</td>
                <td className="mono">
                  {e.parity.samples_all_agree}/{e.n_samples}
                </td>
                <td className="mono small">
                  {fmt(e.parity.max_abs_diff.mean_l1)} / {fmt(e.parity.max_abs_diff.gatc)} / {fmt(e.parity.max_abs_diff.tcd)}
                </td>
                <td className="mono">{a ? `${fmt(a.surgos.f1, 2)} vs ${fmt(a.baseline_upstream_l1.f1, 2)}` : "no labels"}</td>
                <td className="mono">{s ? `${fmt(s.surgos_any_detection.f1, 2)} vs ${fmt(s.baseline_fds_top_k_oracle.f1, 2)}` : "-"}</td>
                <td className="mono">{ef ? `${ef.surgos_frames} vs ${ef.baseline_frames} (${ef.relative_reduction != null ? `${fmt(ef.relative_reduction * 100, 0)}% fewer` : "-"})` : "-"}</td>
                <td className="mono">
                  {fmt(e.runtime.upstream_metric_code_s_per_sample, 3)} vs {fmt(e.runtime.surgos_full_pipeline_s_per_sample, 3)}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      </div>
      {b.decision_reliability && Object.keys(b.decision_reliability).length > 0 && <DecisionReliability dr={b.decision_reliability} />}
      <div className="grid-2 tight">
        <div>
          <div className="kv-title">Automated research steps ({b.automation_counts.upstream_automated} upstream vs {b.automation_counts.surgos_automated} SurgOS, of {b.automation_counts.steps})</div>
          <table className="table compact">
            <tbody>
              {b.automation_checklist.map((s: any) => (
                <tr key={s.step}>
                  <td>{s.step}</td>
                  <td>{s.upstream ? "✓" : "-"}</td>
                  <td>{s.surgos ? "✓" : "-"}</td>
                  <td className="muted small">{s.note}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div>
          <div className="kv-title">Interval estimation on identical FDS values</div>
          <table className="table compact">
            <thead>
              <tr>
                <th>Model</th>
                <th>Upstream _ci95 (rows independent)</th>
                <th>SurgOS episode-cluster bootstrap</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(b.per_model).map(([m, e]: any) => (
                <tr key={m}>
                  <td>{shortModel(m)}</td>
                  <td className="mono small">
                    [{fmt(e.interval_estimation_fds.upstream_ci95_normal_rows_independent[0], 4)}, {fmt(e.interval_estimation_fds.upstream_ci95_normal_rows_independent[1], 4)}] (n={e.interval_estimation_fds.upstream_n_rows})
                  </td>
                  <td className="mono small">
                    [{fmt(e.interval_estimation_fds.surgos_cluster_bootstrap.lo, 4)}, {fmt(e.interval_estimation_fds.surgos_cluster_bootstrap.hi, 4)}] (n={e.interval_estimation_fds.surgos_cluster_bootstrap.n_clusters} episodes)
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="kv-title">Caveats</div>
          <ul className="plain small">
            {b.caveats.map((c: string) => (
              <li key={c}>• {c}</li>
            ))}
          </ul>
        </div>
      </div>
    </>
  );
}

const RULES: [string, string][] = [
  ["nvidia_rank", "NVIDIA: rank by mean"],
  ["nvidia_ci", "NVIDIA: _ci95 non-overlap"],
  ["surgos_paired", "SurgOS: paired episode test"],
];

function DecisionReliability({ dr }: { dr: Record<string, any> }) {
  return (
    <div style={{ margin: "14px 0" }}>
      <div className="kv-title">Decision reliability, which model is better?</div>
      <div className="muted small" style={{ marginBottom: 6 }}>
        All subsets of k episodes. Correct/abstain: verdict on the real data vs the all-episode winner. False alarm: winner declared after randomly swapping which model produced each episode (no true difference). NVIDIA rules run NVIDIA's unmodified aggregation code.
      </div>
      {Object.entries(dr).map(([pair, d]) =>
        Object.entries(d.metrics).map(([metric, r]: any) => {
          const ks = Object.keys(r.by_k).map(Number).filter((k) => k === d.n_episodes || k === 6 || k === 3);
          return (
            <div key={pair + metric} style={{ marginBottom: 10 }}>
              <div className="small">
                <b>{pair}</b> · {metric} · all-episode winner: {r.full_data_winner ? shortModel(d[r.full_data_winner]) : "none"}
              </div>
              <table className="table compact">
                <thead>
                  <tr>
                    <th>Rule</th>
                    {ks.map((k) => (
                      <th key={k}>k={k}: correct / abstain</th>
                    ))}
                    {ks.map((k) => (
                      <th key={"f" + k}>k={k}: false alarm</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {RULES.map(([rule, label]) => (
                    <tr key={rule}>
                      <td>{label}</td>
                      {ks.map((k) => (
                        <td key={k} className="mono">
                          {fmt(r.by_k[k].real[rule].correct * 100, 0)}% / {fmt(r.by_k[k].real[rule].abstain * 100, 0)}%
                        </td>
                      ))}
                      {ks.map((k) => (
                        <td key={"f" + k} className="mono">
                          {fmt(r.by_k[k].null_false_alarm_rate[rule] * 100, 0)}%
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          );
        }),
      )}
      <div className="muted small">{(Object.values(dr)[0] as any).note}</div>
    </div>
  );
}
