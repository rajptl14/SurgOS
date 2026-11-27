import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { BarCI, LineChart } from "../components/charts";
import { Card, Empty, ErrorBox, Loading, MetricName, MetricValue, PageHeader, RunPicker, Select, SyntheticBadge, SyntheticBanner } from "../components/ui";
import { api } from "../lib/api";
import { useRunSelection } from "../lib/useRunSelection";
import { fmt, METRIC_LABELS, MODEL_COLORS, shortModel, useAsync } from "../lib/util";

const TABLE_METRICS = ["fds_mean_l1", "mean_ssim", "mean_psnr", "gatc", "tcd_px", "arc", "arc_trimmed", "traj_mean_drift_px", "presence_recall", "n_failures"];
const HORIZONS = [
  { value: "l1", label: "Per-frame L1 (FDS term)" },
  { value: "ssim", label: "SSIM" },
  { value: "psnr", label: "PSNR (dB)" },
  { value: "gatc", label: "GATC per frame" },
  { value: "tcd_px", label: "TCD per frame (px)" },
  { value: "drift_px", label: "Tool drift (px)" },
];

export default function Benchmark() {
  const sel = useRunSelection();
  const [dataset, setDataset] = useState("");
  const [emb, setEmb] = useState("");
  const [synth, setSynth] = useState(true);
  const [metric, setMetric] = useState("fds_mean_l1");
  const [horizon, setHorizon] = useState("l1");
  const bench = useAsync(() => api.benchmark({ dataset: dataset || undefined, embodiment: emb || undefined, include_synthetic: synth }), [dataset, emb, synth]);
  const run = useAsync(() => (sel.runId ? api.run(sel.runId) : Promise.resolve(null)), [sel.runId]);
  const allRows = useAsync(() => api.benchmark({}), []);
  const datasets = useMemo(() => Array.from(new Set((allRows.data || []).flatMap((r) => r.datasets))).sort(), [allRows.data]);
  const embs = useMemo(() => Array.from(new Set((allRows.data || []).flatMap((r) => r.embodiments))).sort(), [allRows.data]);
  const summary = run.data?.summary;
  const specs = summary?.metric_specs || {};
  const rows = bench.data || [];

  return (
    <div className="page">
      <PageHeader title="Benchmark Explorer" sub="Model comparisons with episode-level uncertainty, filtered by procedure and embodiment. Every cell links to the run it came from.">
        <Select label="Dataset" value={dataset} onChange={(v) => { setDataset(v); setEmb(""); }} options={[{ value: "", label: "all" }, ...datasets.map((x) => ({ value: x, label: x }))]} />
        <Select label="Embodiment" value={emb} onChange={(v) => { setEmb(v); setDataset(""); }} options={[{ value: "", label: "all" }, ...embs.map((x) => ({ value: x, label: x }))]} />
        <label className="check">
          <input type="checkbox" checked={synth} onChange={(e) => setSynth(e.target.checked)} /> include synthetic runs
        </label>
      </PageHeader>
      <ErrorBox error={bench.error} />
      {bench.loading && <Loading what="benchmark" />}
      {!bench.loading && !rows.length && <Empty>No results match the filters.</Empty>}
      {rows.length > 0 && (
        <>
          <SyntheticBanner show={rows.some((r) => r.synthetic)} />
          <Card title="Model × metric" sub={`${dataset ? `dataset ${dataset}` : emb ? `embodiment ${emb}` : "all data"} · estimate [95% CI] · small badge = available/total samples when some are unavailable`}>
            <div className="table-wrap">
              <table className="table">
                <thead>
                  <tr>
                    <th>Model</th>
                    <th>Run</th>
                    <th>Episodes</th>
                    {TABLE_METRICS.map((m) => (
                      <th key={m} className={m === metric ? "selected" : ""} onClick={() => setMetric(m)} style={{ cursor: "pointer" }}>
                        <MetricName k={m} origin={specs[m]?.origin} />
                        {specs[m]?.higher_is_better === true ? " ↑" : specs[m]?.higher_is_better === false ? " ↓" : ""}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {rows.map((r) => (
                    <tr key={r.run_id + r.model}>
                      <td>
                        {shortModel(r.model)} <SyntheticBadge on={r.synthetic} />
                        <div className="muted small mono">{r.checkpoint_id}</div>
                      </td>
                      <td className="small">
                        <Link to={`/benchmark?run=${r.run_id}`} title={r.run_id}>
                          {r.run_name}
                        </Link>
                        {r.source !== "surgos" && <div className="badge">{r.source}</div>}
                      </td>
                      <td className="mono">{r.n_episodes}</td>
                      {TABLE_METRICS.map((m) => (
                        <td key={m} className={m === metric ? "selected" : ""}>
                          <MetricValue iv={r.metrics[m]} />
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
          <div className="grid-2">
            <Card title={METRIC_LABELS[metric]?.label || metric} sub={METRIC_LABELS[metric]?.hint}>
              <BarCI items={rows.map((r, i) => ({ label: shortModel(r.model), est: r.metrics[metric]?.estimate ?? null, lo: r.metrics[metric]?.lo, hi: r.metrics[metric]?.hi, color: MODEL_COLORS[i % MODEL_COLORS.length], note: JSON.stringify(r.metrics[metric]?.unavailable_reasons || {}) }))} height={200} />
            </Card>
            <Card title="Prediction-horizon degradation" sub="Per-frame mean across episodes with 95% episode-cluster bootstrap band (selected run)." actions={<><RunPicker runs={sel.runs} runId={sel.runId} onRun={sel.setRun} /><Select label="Quantity" value={horizon} onChange={setHorizon} options={HORIZONS} /></>}>
              {summary ? (
                <LineChart
                  series={summary.models
                    .map((m: string, i: number) => {
                      const h = summary.per_model[m].horizon?.[horizon];
                      if (!h?.available) return null;
                      return { name: shortModel(m), color: MODEL_COLORS[i % MODEL_COLORS.length], y: h.mean, lo: h.lo, hi: h.hi, x0: h.frame_index_offset ?? 1 };
                    })
                    .filter(Boolean)}
                  xLabel="frame index"
                  height={220}
                  vlines={[12.5, 24.5, 36.5, 48.5, 60.5]}
                  emptyText="Not available for this run (e.g. imported upstream JSON stores no per-frame curves, or masks are missing)."
                />
              ) : (
                <Loading />
              )}
            </Card>
          </div>
          {summary && <RunStats summary={summary} runId={sel.runId} />}
          <CrossRunCompare runs={sel.runs} />
        </>
      )}
    </div>
  );
}

function RunStats({ summary, runId }: { summary: any; runId: string }) {
  const [pair, setPair] = useState(0);
  const p = summary.paired?.[pair];
  return (
    <div className="grid-2">
      <Card title="Paired comparisons (same episodes)" sub="Difference b − a per episode (seeds averaged within episode). Bootstrap CI, sign-flip test, Holm correction across metrics within the pair.">
        {!summary.paired?.length ? (
          <Empty>Only one model in this run.</Empty>
        ) : (
          <>
            <Select label="Pair" value={String(pair)} onChange={(v) => setPair(Number(v))} options={summary.paired.map((x: any, i: number) => ({ value: String(i), label: `${shortModel(x.b)} − ${shortModel(x.a)}` }))} />
            <Compat c={p.compatibility} />
            <table className="table compact">
              <thead>
                <tr>
                  <th>Metric</th>
                  <th>n ep.</th>
                  <th>Mean diff [95% CI]</th>
                  <th>d_z</th>
                  <th>p (Holm)</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(p.metrics)
                  .filter(([, c]: any) => c.available || c.n_shared_clusters > 0)
                  .map(([k, c]: any) => (
                  <tr key={k}>
                    <td>
                      <MetricName k={k} />
                    </td>
                    {c.available ? (
                      <>
                        <td className="mono">{c.n_shared_clusters}</td>
                        <td className="mono">
                          {fmt(c.mean_diff_b_minus_a)} <span className="ci">[{fmt(c.diff_ci.lo)}, {fmt(c.diff_ci.hi)}]</span>
                        </td>
                        <td className="mono">{fmt(c.cohen_dz, 2)}</td>
                        <td className="mono">{fmt(c.p_sign_flip_holm, 4)}</td>
                      </>
                    ) : (
                      <td colSpan={4} className="muted small">
                        {c.reason}
                      </td>
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
            {Object.values(p.metrics).some((c: any) => !c.available && !c.n_shared_clusters) && (
              <div className="muted small">
                Not compared (no available values): {Object.entries(p.metrics).filter(([, c]: any) => !c.available && !c.n_shared_clusters).map(([k]) => METRIC_LABELS[k]?.label || k).join(", ")}
              </div>
            )}
          </>
        )}
      </Card>
      <Card title="Variance structure & composition" sub="Is seed noise large relative to episode differences? Do pooled and per-dataset rankings agree?">
        <table className="table compact">
          <thead>
            <tr>
              <th>Model</th>
              <th title="between-episode share of variance (ICC1)">ICC FDS</th>
              <th>ICC ARC</th>
              <th title="pooled mean vs mean of per-dataset means">FDS micro / macro</th>
            </tr>
          </thead>
          <tbody>
            {summary.models.map((m: string) => {
              const e = summary.per_model[m];
              const vc = e.variance_components;
              const comp = e.composition?.fds_mean_l1;
              return (
                <tr key={m}>
                  <td>{shortModel(m)}</td>
                  <td className="mono">{vc?.fds_mean_l1?.available ? fmt(vc.fds_mean_l1.icc1, 2) : "-"}</td>
                  <td className="mono">{vc?.arc?.available ? fmt(vc.arc.icc1, 2) : "-"}</td>
                  <td className="mono">
                    {fmt(comp?.micro_mean)} / {fmt(comp?.macro_mean)}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
        {Object.entries(summary.ranking_consistency || {}).map(([k, r]: any) =>
          r.available ? (
            <div key={k} className="small">
              <b>{METRIC_LABELS[k]?.label || k}</b>: best model agrees across {r.shared_groups.length} datasets in {fmt((r.best_model_agreement ?? 0) * 100, 0)}% of groups · macro ranking {r.macro_ranking?.map(shortModel).join(" > ")}
            </div>
          ) : null,
        )}
        <div className="muted small" style={{ marginTop: 6 }}>
          Run <code>{runId}</code>
        </div>
      </Card>
    </div>
  );
}

function Compat({ c }: { c: any }) {
  if (!c) return null;
  return (
    <div className={`compat ${c.compatible ? "ok" : "bad"}`}>
      {c.compatible ? "Comparable settings" : "Not comparable"} · {c.shared_episodes.length} shared episodes ({fmt(c.episode_overlap * 100, 0)}%)
      {c.blocking.map((b: string) => (
        <div key={b}>✖ {b}</div>
      ))}
      {c.warnings.map((w: string) => (
        <div key={w}>⚠ {w}</div>
      ))}
    </div>
  );
}

function CrossRunCompare({ runs }: { runs: any[] }) {
  const [a, setA] = useState({ run: runs[0]?.run_id || "", model: runs[0]?.models?.[0] || "" });
  const [b, setB] = useState({ run: runs[0]?.run_id || "", model: runs[0]?.models?.[1] || runs[0]?.models?.[0] || "" });
  const [res, setRes] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  const go = async (force = false) => {
    setErr(null);
    try {
      setRes(await api.compare({ run_a: a.run, model_a: a.model, run_b: b.run, model_b: b.model, force }));
    } catch (e: any) {
      if (e.status === 409) setRes({ ...e.body, refused: true });
      else setErr(e.message);
    }
  };
  const ra = runs.find((r) => r.run_id === a.run);
  const rb = runs.find((r) => r.run_id === b.run);
  return (
    <Card title="Cross-run comparison" sub="Pairs (episode, seed) units across runs. Refused when evaluation settings are incompatible (different metric configuration, synthetic vs real, no shared episodes, different resolution/preprocessing).">
      <div className="row">
        <Select label="Run A" value={a.run} onChange={(v) => setA({ run: v, model: runs.find((r) => r.run_id === v)?.models?.[0] || "" })} options={runs.map((r) => ({ value: r.run_id, label: r.name + " · " + r.run_id.slice(0, 15) }))} width={220} />
        <Select label="Model A" value={a.model} onChange={(v) => setA({ ...a, model: v })} options={(ra?.models || []).map((m: string) => ({ value: m, label: shortModel(m) }))} />
        <Select label="Run B" value={b.run} onChange={(v) => setB({ run: v, model: runs.find((r) => r.run_id === v)?.models?.[0] || "" })} options={runs.map((r) => ({ value: r.run_id, label: r.name + " · " + r.run_id.slice(0, 15) }))} width={220} />
        <Select label="Model B" value={b.model} onChange={(v) => setB({ ...b, model: v })} options={(rb?.models || []).map((m: string) => ({ value: m, label: shortModel(m) }))} />
        <button className="btn" onClick={() => go(false)}>
          Compare
        </button>
      </div>
      {err && <div className="state error">{err}</div>}
      {res && (
        <>
          <Compat c={res.compatibility} />
          {res.refused ? (
            <div className="row">
              <span className="muted">{res.reason}</span>
              <button className="btn btn-ghost" onClick={() => go(true)}>
                Compute anyway (labelled as forced)
              </button>
            </div>
          ) : (
            <table className="table compact">
              <thead>
                <tr>
                  <th>Metric</th>
                  <th>n ep.</th>
                  <th>B − A [95% CI]</th>
                  <th>p (sign-flip, unadjusted)</th>
                </tr>
              </thead>
              <tbody>
                {res.forced && (
                  <tr>
                    <td colSpan={4} className="warn-text">
                      FORCED comparison of incompatible settings: interpret with caution.
                    </td>
                  </tr>
                )}
                {Object.entries(res.metrics).map(([k, c]: any) => (
                  <tr key={k}>
                    <td>
                      <MetricName k={k} />
                    </td>
                    {c.available ? (
                      <>
                        <td className="mono">{c.n_shared_clusters}</td>
                        <td className="mono">
                          {fmt(c.mean_diff_b_minus_a)} <span className="ci">[{fmt(c.diff_ci.lo)}, {fmt(c.diff_ci.hi)}]</span>
                        </td>
                        <td className="mono">{fmt(c.p_sign_flip, 4)}</td>
                      </>
                    ) : (
                      <td colSpan={3} className="muted small">
                        {c.reason}
                      </td>
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </>
      )}
    </Card>
  );
}
