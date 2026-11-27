import { useEffect, useMemo, useRef, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { Card, Empty, ErrorBox, Loading, PageHeader, RunPicker, Select, SyntheticBadge, SyntheticBanner } from "../components/ui";
import { api, type Detection } from "../lib/api";
import { useRunSelection } from "../lib/useRunSelection";
import { CATEGORY_COLORS, fmt, shortModel, useAsync, useLocalStorage } from "../lib/util";

/** Active-time stopwatch: counts only while the tab is visible. */
function useActiveTimer(key: string) {
  const acc = useRef(0);
  const since = useRef<number | null>(performance.now());
  const [, force] = useState(0);
  useEffect(() => {
    acc.current = 0;
    since.current = document.visibilityState === "visible" ? performance.now() : null;
    const onVis = () => {
      if (document.visibilityState === "visible") since.current = performance.now();
      else if (since.current !== null) {
        acc.current += performance.now() - since.current;
        since.current = null;
      }
    };
    document.addEventListener("visibilitychange", onVis);
    const id = window.setInterval(() => force((x) => x + 1), 1000);
    return () => {
      document.removeEventListener("visibilitychange", onVis);
      window.clearInterval(id);
    };
  }, [key]);
  return () => Math.round(acc.current + (since.current !== null ? performance.now() - since.current : 0));
}

function MiniPlayer({ runId, model, sample, start, end, frames }: { runId: string; model: string; sample: string; start: number; end: number; frames: number }) {
  const lo = Math.max(0, start - 3);
  const hi = Math.min(frames - 1, end + 3);
  const [t, setT] = useState(lo);
  const [play, setPlay] = useState(true);
  useEffect(() => setT(lo), [lo, sample]);
  useEffect(() => {
    if (!play) return;
    const id = window.setInterval(() => setT((x) => (x >= hi ? lo : x + 1)), 300);
    return () => window.clearInterval(id);
  }, [play, lo, hi]);
  const inWin = t >= start && t <= end;
  return (
    <div>
      <div className="panels two">
        {["gt", "pred"].map((k) => (
          <figure key={k} className={`panel ${inWin ? "flagged" : ""}`}>
            <figcaption>
              {k === "gt" ? "Ground truth" : "Prediction"} · frame {t}
            </figcaption>
            <img src={api.frameUrl(runId, model, sample, t, k, true)} alt={`${k} ${t}`} />
          </figure>
        ))}
      </div>
      <div className="controls">
        <button className="btn btn-ghost" onClick={() => setPlay((p) => !p)}>
          {play ? "Pause" : "Play"}
        </button>
        <input type="range" min={lo} max={hi} value={t} onChange={(e) => { setPlay(false); setT(Number(e.target.value)); }} className="scrub" />
        <span className="mono small">
          window {lo}-{hi} (flagged {start}-{end})
        </span>
      </div>
    </div>
  );
}

export default function Review() {
  const sel = useRunSelection();
  const [params, setParams] = useSearchParams();
  const { runId, model } = sel;
  const [reviewer, setReviewer] = useLocalStorage("surgos.reviewer", "");
  const [studyId, setStudyId] = useLocalStorage("surgos.study", "");
  const [blind, setBlind] = useState(false);
  const [cat, setCat] = useState("");
  const [status, setStatus] = useState("unreviewed");
  const fails = useAsync<Detection[]>(() => (runId ? api.failures(runId, model || undefined) : Promise.resolve([])), [runId, model]);
  const agree = useAsync(() => (runId ? api.agreement(runId) : Promise.resolve(null)), [runId, fails.data]);
  const cats = useAsync(() => api.categories(), []);
  const selId = params.get("det");
  const list = useMemo(() => {
    let l = (fails.data || []).slice().sort((a, b) => b.score - a.score);
    if (cat) l = l.filter((d) => d.category === cat);
    if (status === "unreviewed") l = l.filter((d) => !(d.reviews || []).some((r) => r.reviewer === reviewer));
    if (status === "reviewed") l = l.filter((d) => (d.reviews || []).some((r) => r.reviewer === reviewer));
    return l;
  }, [fails.data, cat, status, reviewer]);
  const det = (fails.data || []).find((d) => d.detection_id === selId) || list[0];
  const timer = useActiveTimer(det?.detection_id || "none");
  const [verdictCat, setVerdictCat] = useState("");
  const [notes, setNotes] = useState("");
  const [msg, setMsg] = useState<string | null>(null);
  useEffect(() => {
    setVerdictCat("");
    setNotes("");
    setMsg(null);
  }, [det?.detection_id]);
  const sampleFrames = useAsync(() => (det && runId ? api.sample(runId, det.model || model, det.sample_id).then((s) => s.frames as number) : Promise.resolve(0)), [det?.sample_id, det?.model, runId]);

  const submit = async (verdict: "confirm" | "reject" | "uncertain") => {
    if (!reviewer.trim()) {
      setMsg("Enter a reviewer ID first.");
      return;
    }
    if (!det) return;
    await api.addReview(runId, {
      detection_id: det.detection_id,
      reviewer,
      verdict,
      sample_id: det.sample_id,
      model: det.model,
      corrected_category: verdictCat || null,
      notes: notes || null,
      time_spent_ms: timer(),
      study_id: studyId || null,
      condition: studyId ? "surgos" : null,
    });
    setMsg(`Saved: ${verdict}`);
    const idx = list.findIndex((d) => d.detection_id === det.detection_id);
    const nxt = list[idx + 1] || list[idx - 1];
    fails.reload();
    if (nxt) setParams((p) => { const n = new URLSearchParams(p); n.set("det", nxt.detection_id); return n; }, { replace: true });
  };

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || blind) return;
      if (e.key === "c") submit("confirm");
      if (e.key === "r") submit("reject");
      if (e.key === "u") submit("uncertain");
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  const synthetic = (fails.data || []).some((d) => d.synthetic);
  return (
    <div className="page">
      <PageHeader title="Failure Review" sub="Verify or reject automatically flagged candidate failures. Verdicts, corrections, notes and active review time are stored persistently per reviewer.">
        <RunPicker runs={sel.runs} runId={runId} onRun={sel.setRun} models={sel.run?.models} model={model} onModel={sel.setModel} />
        <label className="select">
          <span>Reviewer ID</span>
          <input value={reviewer} onChange={(e) => setReviewer(e.target.value)} placeholder="e.g. reviewer-01" style={{ width: 130 }} />
        </label>
        <label className="select">
          <span>Study ID (optional)</span>
          <input value={studyId} onChange={(e) => setStudyId(e.target.value)} placeholder="none" style={{ width: 120 }} />
        </label>
        <label className="check" title="Baseline condition of the reviewer study: hides SurgOS detections; reviewer marks failures manually">
          <input type="checkbox" checked={blind} onChange={(e) => setBlind(e.target.checked)} /> blind (baseline condition)
        </label>
      </PageHeader>
      <SyntheticBanner show={synthetic} />
      <ErrorBox error={fails.error} />
      {blind ? (
        <BlindReview runId={runId} model={model} reviewer={reviewer} studyId={studyId} samples={sel.modelSamples} categories={Object.keys(cats.data || {})} />
      ) : (
        <div className="review-layout">
          <Card title={`Candidate failures (${list.length})`} className="review-list" actions={<><Select label="Category" value={cat} onChange={setCat} options={[{ value: "", label: "all" }, ...Object.keys(cats.data || {}).map((c) => ({ value: c, label: c.replace(/_/g, " ") }))]} /><Select label="Status" value={status} onChange={setStatus} options={[{ value: "unreviewed", label: "not reviewed by me" }, { value: "reviewed", label: "reviewed by me" }, { value: "all", label: "all" }]} /></>}>
            {fails.loading && <Loading />}
            {!fails.loading && !list.length && <Empty>No detections match. {status === "unreviewed" && "You have reviewed everything in this filter."}</Empty>}
            <ul className="det-list">
              {list.slice(0, 400).map((d) => {
                const mine = (d.reviews || []).find((r) => r.reviewer === reviewer);
                return (
                  <li key={d.detection_id} className={d.detection_id === det?.detection_id ? "active" : ""} onClick={() => setParams((p) => { const n = new URLSearchParams(p); n.set("det", d.detection_id); return n; }, { replace: true })}>
                    <span className="cat-dot" style={{ background: CATEGORY_COLORS[d.category] }} />
                    <div className="det-main">
                      <div>
                        <b>{d.category.replace(/_/g, " ")}</b> <span className={`sev sev-${d.severity}`}>{d.severity}</span>
                        {d.context !== "prediction" && <span className="badge">{d.context}</span>}
                      </div>
                      <div className="muted small mono">
                        {d.sample_id} · f{d.frame_start}-{d.frame_end} · {shortModel(d.model || "")}
                      </div>
                    </div>
                    <div className="det-side">
                      {mine && <span className={`verdict-chip v-${mine.verdict}`}>{mine.verdict}</span>}
                      <span className="muted small">{(d.reviews || []).length} rev.</span>
                    </div>
                  </li>
                );
              })}
            </ul>
          </Card>
          <div className="review-main">
            {det ? (
              <Card
                title={
                  <>
                    <span className="cat-dot" style={{ background: CATEGORY_COLORS[det.category] }} /> {det.category.replace(/_/g, " ")} <SyntheticBadge on={det.synthetic} />
                  </>
                }
                sub={`${det.sample_id} · ${det.model} · frames ${det.frame_start}-${det.frame_end} · detector ${det.detector} v${(det as any).version} · ${det.basis} indicator`}
              >
                {det.context === "prediction" || det.context?.startsWith("counterfactual") ? (
                  sampleFrames.data ? (
                    det.context === "prediction" ? <MiniPlayer runId={runId} model={det.model || model} sample={det.sample_id} start={det.frame_start} end={det.frame_end} frames={sampleFrames.data} /> : <div className="muted small">Counterfactual-context detection: open the Simulation Viewer and select the counterfactual panel to inspect.</div>
                  ) : (
                    <Loading what="frames" />
                  )
                ) : null}
                <div className="grid-2 tight">
                  <div>
                    <div className="kv-title">Evidence</div>
                    <pre className="evidence">{JSON.stringify(det.evidence, null, 1).slice(0, 1200)}</pre>
                    <div className="kv-title">Thresholds</div>
                    <pre className="evidence">{JSON.stringify(det.params)}</pre>
                  </div>
                  <div>
                    <div className="kv-title">Your verdict</div>
                    <div className="verdict-buttons">
                      <button className="btn btn-ok" onClick={() => submit("confirm")} title="c">
                        Confirm failure
                      </button>
                      <button className="btn btn-bad" onClick={() => submit("reject")} title="r">
                        Reject (false alarm)
                      </button>
                      <button className="btn btn-ghost" onClick={() => submit("uncertain")} title="u">
                        Uncertain
                      </button>
                    </div>
                    <Select label="Correct category (optional)" value={verdictCat} onChange={setVerdictCat} options={[{ value: "", label: "keep detector category" }, ...Object.keys(cats.data || {}).map((c) => ({ value: c, label: c.replace(/_/g, " ") }))]} />
                    <label className="select" style={{ display: "block", marginTop: 8 }}>
                      <span>Notes</span>
                      <textarea value={notes} onChange={(e) => setNotes(e.target.value)} rows={3} style={{ width: "100%" }} />
                    </label>
                    <div className="muted small">
                      Active time on this item: <span className="mono">{(timer() / 1000).toFixed(0)} s</span> · shortcuts: c / r / u
                    </div>
                    {msg && <div className="ok-text small">{msg}</div>}
                    <div className="kv-title" style={{ marginTop: 10 }}>
                      All reviews
                    </div>
                    {(det.reviews || []).length ? (
                      <ul className="plain small">
                        {(det.reviews || []).map((r) => (
                          <li key={r.review_id}>
                            <b>{r.reviewer}</b>: <span className={`verdict-chip v-${r.verdict}`}>{r.verdict}</span>
                            {r.corrected_category && ` → ${r.corrected_category}`} {r.time_spent_ms != null && <span className="muted">({(r.time_spent_ms / 1000).toFixed(0)} s)</span>}
                            {r.notes && <div className="muted">“{r.notes}”</div>}
                          </li>
                        ))}
                      </ul>
                    ) : (
                      <div className="muted small">none yet</div>
                    )}
                  </div>
                </div>
              </Card>
            ) : (
              <Empty>Select a detection.</Empty>
            )}
            <AgreementPanel data={agree.data} runId={runId} />
          </div>
        </div>
      )}
    </div>
  );
}

function AgreementPanel({ data, runId }: { data: any; runId: string }) {
  if (!data) return <Loading what="agreement" />;
  const a = data.agreement;
  const e = data.effort;
  return (
    <Card title="Reviewer agreement & effort" sub="Computed from the latest verdict per reviewer and detection." actions={<a className="btn btn-ghost" href={`/api/runs/${runId}/reviews/export`}>Export reviews (CSV)</a>}>
      <div className="stats-row small-stats">
        <div className="stat"><div className="stat-label">Reviewers</div><div className="stat-value">{a.n_reviewers}</div></div>
        <div className="stat"><div className="stat-label">Detections reviewed</div><div className="stat-value">{a.n_reviewed_detections}</div><div className="stat-sub">{a.n_multiply_reviewed} by ≥2 reviewers</div></div>
        <div className="stat"><div className="stat-label">Krippendorff alpha (nominal)</div><div className="stat-value mono">{fmt(a.krippendorff_alpha_nominal, 2)}</div></div>
        <div className="stat"><div className="stat-label">Median time / verdict</div><div className="stat-value mono">{e.median_ms_per_verdict != null ? `${(e.median_ms_per_verdict / 1000).toFixed(1)} s` : "-"}</div><div className="stat-sub">total {(e.total_review_ms / 60000).toFixed(1)} min</div></div>
      </div>
      {a.pairwise.length > 0 && (
        <table className="table compact">
          <thead><tr><th>Pair</th><th>n</th><th>% agreement</th><th>Cohen κ</th></tr></thead>
          <tbody>{a.pairwise.map((p: any) => <tr key={p.a + p.b}><td>{p.a} · {p.b}</td><td className="mono">{p.n}</td><td className="mono">{fmt(p.percent_agreement * 100, 0)}%</td><td className="mono">{fmt(p.cohen_kappa, 2)}</td></tr>)}</tbody>
        </table>
      )}
      {Object.keys(a.human_verified_precision).length > 0 && (
        <table className="table compact">
          <thead><tr><th>Category</th><th>Confirmed</th><th>Rejected</th><th>Human-verified precision [Wilson 95%]</th></tr></thead>
          <tbody>
            {Object.entries(a.human_verified_precision).map(([c, v]: any) => (
              <tr key={c}><td>{c.replace(/_/g, " ")}</td><td className="mono">{v.confirmed}</td><td className="mono">{v.rejected}</td><td className="mono">{fmt(v.precision, 2)} <span className="ci">[{fmt(v.wilson95[0], 2)}, {fmt(v.wilson95[1], 2)}]</span></td></tr>
            ))}
          </tbody>
        </table>
      )}
      <div className="muted small">Agreement statistics are only meaningful with ≥2 independent reviewers on the same items; see docs/REVIEWER_STUDY_PROTOCOL.md.</div>
    </Card>
  );
}

function BlindReview({ runId, model, reviewer, studyId, samples, categories }: { runId: string; model: string; reviewer: string; studyId: string; samples: any[]; categories: string[] }) {
  const [sid, setSid] = useState(samples[0]?.sample_id || "");
  const [t, setT] = useState(0);
  const [range, setRange] = useState<[number, number] | null>(null);
  const [cat, setCat] = useState(categories[0] || "discontinuity");
  const [msg, setMsg] = useState<string | null>(null);
  const started = useRef(Date.now() / 1000);
  const timer = useActiveTimer(sid);
  const s = samples.find((x) => x.sample_id === sid);
  const T = s?.frames || 0;
  useEffect(() => {
    started.current = Date.now() / 1000;
    setT(0);
    setRange(null);
  }, [sid]);
  const finish = async () => {
    if (!reviewer) return setMsg("Enter a reviewer ID first.");
    await api.logSession(runId, { sample_id: sid, model, reviewer, started: started.current, finished: Date.now() / 1000, active_ms: timer(), condition: studyId ? "baseline" : null, study_id: studyId || null });
    setMsg("Session saved.");
    const i = samples.findIndex((x) => x.sample_id === sid);
    if (samples[i + 1]) setSid(samples[i + 1].sample_id);
  };
  const mark = async () => {
    if (!reviewer) return setMsg("Enter a reviewer ID first.");
    if (!range) return setMsg("Set start and end frames first.");
    await api.addManualEvent(runId, { sample_id: sid, model, reviewer, category: cat, frame_start: Math.min(...range), frame_end: Math.max(...range), study_id: studyId || null, condition: studyId ? "baseline" : null });
    setMsg(`Marked ${cat} at frames ${Math.min(...range)}-${Math.max(...range)}`);
    setRange(null);
  };
  return (
    <Card title="Blind review (baseline condition)" sub="SurgOS detections are hidden. Inspect the full episode and mark any failures you find; active time is logged per sample when you finish it.">
      <div className="row">
        <Select label="Sample" value={sid} onChange={setSid} width={280} options={samples.map((x) => ({ value: x.sample_id, label: x.sample_id }))} />
        <span className="muted small">FDS (upstream): {fmt(s?.scalars?.fds_mean_l1)} · active {(timer() / 1000).toFixed(0)} s</span>
      </div>
      {s && T > 0 && (
        <>
          <div className="panels two">
            {["gt", "pred"].map((k) => (
              <figure key={k} className="panel">
                <figcaption>{k === "gt" ? "Ground truth" : "Prediction"} · frame {t}</figcaption>
                <img src={api.frameUrl(runId, model, sid, t, k, false)} alt={k} />
              </figure>
            ))}
          </div>
          <div className="controls">
            <button className="btn btn-ghost" onClick={() => setT((x) => Math.max(0, x - 1))}>◀</button>
            <button className="btn btn-ghost" onClick={() => setT((x) => Math.min(T - 1, x + 1))}>▶</button>
            <input type="range" min={0} max={T - 1} value={t} onChange={(e) => setT(Number(e.target.value))} className="scrub" />
            <button className="btn btn-ghost" onClick={() => setRange([t, range?.[1] ?? t])}>Set start ({range?.[0] ?? "-"})</button>
            <button className="btn btn-ghost" onClick={() => setRange([range?.[0] ?? t, t])}>Set end ({range?.[1] ?? "-"})</button>
            <Select label="Category" value={cat} onChange={setCat} options={categories.map((c) => ({ value: c, label: c.replace(/_/g, " ") }))} />
            <button className="btn" onClick={mark}>Mark failure</button>
            <button className="btn btn-ok" onClick={finish}>Finish sample</button>
          </div>
          {msg && <div className="ok-text small">{msg}</div>}
        </>
      )}
    </Card>
  );
}
