import { useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { LineChart, Timeline } from "../components/charts";
import { Card, Empty, ErrorBox, KV, Loading, PageHeader, RunPicker, Select, SyntheticBadge, SyntheticBanner, Unavailable } from "../components/ui";
import { api } from "../lib/api";
import { useRunSelection } from "../lib/useRunSelection";
import { CATEGORY_COLORS, fmt, METRIC_LABELS, useAsync } from "../lib/util";

const SPEEDS = ["0.25", "0.5", "1", "2", "4"];

function usePreload(urls: string[]) {
  const [loaded, setLoaded] = useState(0);
  useEffect(() => {
    let live = true;
    setLoaded(0);
    const imgs: HTMLImageElement[] = [];
    let i = 0;
    const next = () => {
      if (!live || i >= urls.length) return;
      const img = new Image();
      img.onload = img.onerror = () => {
        if (!live) return;
        setLoaded((n) => n + 1);
        next();
      };
      img.src = urls[i++];
      imgs.push(img);
    };
    for (let k = 0; k < 6; k++) next();
    return () => {
      live = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [urls.join("|")]);
  return loaded;
}

export default function Viewer() {
  const sel = useRunSelection({ needSample: true });
  const { runId, model, sampleId } = sel;
  const detail = useAsync(() => (runId && model && sampleId ? api.sample(runId, model, sampleId) : Promise.resolve(null)), [runId, model, sampleId]);
  const acts = useAsync(() => (runId && model && sampleId ? api.actions(runId, model, sampleId).catch(() => null) : Promise.resolve(null)), [runId, model, sampleId]);
  const d = detail.data;
  const T: number = d?.frames || 0;
  const fps: number = d?.fps || 10;
  const [t, setT] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState("1");
  const [overlay, setOverlay] = useState(true);
  const [third, setThird] = useState("heatmap");
  const [selDet, setSelDet] = useState<string | null>(null);
  const timer = useRef<number | null>(null);

  useEffect(() => {
    setT(0);
    setPlaying(false);
    setSelDet(null);
  }, [sampleId, model, runId]);

  useEffect(() => {
    if (!playing || !T) return;
    timer.current = window.setInterval(() => setT((x) => (x + 1 >= T ? 0 : x + 1)), 1000 / (fps * Number(speed)));
    return () => {
      if (timer.current) window.clearInterval(timer.current);
    };
  }, [playing, speed, T, fps]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement)?.tagName === "INPUT" || (e.target as HTMLElement)?.tagName === "SELECT" || (e.target as HTMLElement)?.tagName === "TEXTAREA") return;
      if (e.key === " ") {
        e.preventDefault();
        setPlaying((p) => !p);
      } else if (e.key === "ArrowRight") setT((x) => Math.min(T - 1, x + 1));
      else if (e.key === "ArrowLeft") setT((x) => Math.max(0, x - 1));
      else if (e.key === "Home") setT(0);
      else if (e.key === "End") setT(T - 1);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [T]);

  const access = d?.frame_access;
  const url = (kind: string, k: number) => api.frameUrl(runId, model, sampleId, k, kind, overlay && kind !== "heatmap");
  const thirdUrl = (k: number) => (third === "heatmap" ? api.heatmapUrl(runId, model, sampleId, k) : third.startsWith("cf:") ? url(third, k) : "");
  const preUrls = useMemo(() => (access && T ? Array.from({ length: T }, (_, k) => [url("gt", k), url("pred", k), ...(third !== "none" ? [thirdUrl(k)] : [])]).flat() : []), [access, T, runId, model, sampleId, overlay, third]);
  const loaded = usePreload(preUrls);

  const fid = d?.metrics?.fidelity;
  const dets = (d?.failures || []) as any[];
  const labels = (d?.labels?.events || []).map((e: any) => ({ ...e, category: e.category || e.categories?.[0] }));
  const cfList = (d?.counterfactuals_available || []) as any[];
  const arc = d?.metrics?.arc;
  const k = t - 1 - (acts.data?.action_lag || 0); // action index driving frame t
  const activeDet = dets.find((x) => x.detection_id === selDet);

  return (
    <div className="page">
      <PageHeader title="Surgical Simulation Viewer" sub="Frame-synchronised ground truth and prediction with instrument overlays, failure markers, error heatmaps and the action driving each frame.">
        <RunPicker runs={sel.runs} runId={runId} onRun={sel.setRun} models={sel.run?.models} model={model} onModel={sel.setModel} />
        <Select label="Sample" value={sampleId} onChange={sel.setSample} width={250} options={sel.modelSamples.map((s) => ({ value: s.sample_id, label: `${s.sample_id}${s.n_failures ? ` · ${s.n_failures}⚑` : ""}` }))} />
      </PageHeader>
      <ErrorBox error={sel.runsError || detail.error} />
      {!sel.runs.length && !sel.runsLoading && <Empty>No runs available. Start the synthetic demo from Research Overview.</Empty>}
      {detail.loading && <Loading what="sample" />}
      {d && (
        <>
          <SyntheticBanner show={d.synthetic} />
          <div className="viewer-meta">
            <SyntheticBadge on={d.synthetic} /> <b>{d.dataset}</b> · episode {d.episode_id}{d.seed !== null && d.seed !== undefined ? ` · seed ${d.seed}` : ""} · {d.embodiment} · {T} frames {d.resolution && `· ${d.resolution[1]}×${d.resolution[0]} px`} · {fps} fps
            {d.alignment?.truncated && <span className="warn-text"> · videos truncated to common length</span>}
          </div>
          {!access ? (
            <Empty>Frame access unavailable for this run (imported results without videos). Metrics are shown below.</Empty>
          ) : (
            <div className="panels">
              <figure className="panel">
                <figcaption>Ground truth{overlay && d.segmentation?.gt?.source && <span className="muted"> · masks: {d.segmentation.gt.source}</span>}</figcaption>
                <img src={url("gt", t)} alt={`ground truth frame ${t}`} />
              </figure>
              <figure className="panel">
                <figcaption>
                  Prediction <span className="muted">· {model}</span>
                </figcaption>
                <img src={url("pred", t)} alt={`predicted frame ${t}`} />
              </figure>
              {third !== "none" && (
                <figure className="panel">
                  <figcaption>{third === "heatmap" ? "Absolute error |pred − GT| (fixed scale 0-128 levels)" : `Counterfactual · ${third.slice(3)}`}</figcaption>
                  <img src={thirdUrl(t)} alt={third} />
                </figure>
              )}
            </div>
          )}
          <div className="controls">
            <button className="btn" onClick={() => setPlaying((p) => !p)} disabled={!access}>
              {playing ? "Pause" : "Play"}
            </button>
            <button className="btn btn-ghost" onClick={() => setT((x) => Math.max(0, x - 1))} title="Previous frame (←)">
              ◀
            </button>
            <button className="btn btn-ghost" onClick={() => setT((x) => Math.min(T - 1, x + 1))} title="Next frame (→)">
              ▶
            </button>
            <input type="range" min={0} max={Math.max(0, T - 1)} value={t} onChange={(e) => setT(Number(e.target.value))} className="scrub" aria-label="frame" />
            <span className="mono frame-label">
              frame {t}/{T - 1}
              {t === 0 && <span className="muted"> (conditioning)</span>}
              {t > 0 && <span className="muted"> · chunk {Math.floor((t - 1) / 12) + 1}</span>}
            </span>
            <Select label="Speed" value={speed} onChange={setSpeed} options={SPEEDS.map((s) => ({ value: s, label: `${s}×` }))} />
            <label className="check">
              <input type="checkbox" checked={overlay} onChange={(e) => setOverlay(e.target.checked)} /> instrument overlay
            </label>
            <Select
              label="Third panel"
              value={third}
              onChange={setThird}
              options={[{ value: "heatmap", label: "Error heatmap" }, { value: "none", label: "None" }, ...cfList.map((c) => ({ value: `cf:${c.cf_id}`, label: `CF: ${c.cf_id}${c.generated_by !== "cosmos" ? ` (${c.generated_by})` : ""}` }))]}
            />
            {access && preUrls.length > 0 && loaded < preUrls.length && <span className="muted small">buffering {Math.round((100 * loaded) / preUrls.length)}%</span>}
          </div>
          <Card title="Failure timeline" sub="Candidate failures (heuristic indicators) per category; dotted lines mark autoregressive chunk boundaries. Click a marker to inspect.">
            <Timeline frames={T} t={t} onSeek={setT} detections={dets} labels={labels} selected={selDet} onSelect={setSelDet} />
            {activeDet && (
              <div className="det-detail">
                <span className="cat-dot" style={{ background: CATEGORY_COLORS[activeDet.category] }} />
                <b>{activeDet.category.replace(/_/g, " ")}</b> frames {activeDet.frame_start}-{activeDet.frame_end} · score {fmt(activeDet.score, 2)} ({activeDet.severity}) · detector <code>{activeDet.detector}</code> · basis: {activeDet.basis}
                <pre className="evidence">{JSON.stringify(activeDet.evidence, null, 1).slice(0, 800)}</pre>
                <Link to={`/review?run=${runId}&model=${encodeURIComponent(model)}&det=${activeDet.detection_id}`}>Review this detection →</Link>
              </div>
            )}
          </Card>
          <div className="grid-2">
            <Card title="Frame-level error" sub="Upstream FDS per-frame L1 and SSIM vs ground truth (frame index of the prediction). Click to seek.">
              {fid ? (
                <>
                  <LineChart
                    series={[{ name: "L1 ([-1,1] scale)", color: "#b33a3a", y: fid.per_frame.l1, x0: 1 }]}
                    cursor={t}
                    onPick={setT}
                    vlines={[12.5, 24.5, 36.5, 48.5, 60.5]}
                    xLabel="frame"
                    height={160}
                    markers={dets.map((x) => ({ x0: x.frame_start, x1: x.frame_end, color: CATEGORY_COLORS[x.category] || "#999", label: x.category }))}
                  />
                  <LineChart series={[{ name: "SSIM", color: "#2f5d8a", y: fid.per_frame.ssim, x0: 1 }]} cursor={t} onPick={setT} vlines={[12.5, 24.5, 36.5, 48.5, 60.5]} xLabel="frame" height={140} />
                </>
              ) : (
                <Unavailable reason="fidelity not computed" />
              )}
            </Card>
            <Card title={`Action at frame ${t}`} sub={k >= 0 ? `Action timestep ${k} (chunk ${Math.floor(k / 12) + 1}, step ${(k % 12) + 1}/12) drives frame ${t} under the configured alignment (lag ${acts.data?.action_lag ?? 0}).` : "Frame 0 is the conditioning frame; no action applies."}>
              <ActionAtStep acts={acts.data} k={k} arc={arc} />
            </Card>
          </div>
          <Card title="Sample metrics" sub="Values from the run's result files; unavailable measurements show the reason instead of a number.">
            <div className="metric-grid">
              {Object.entries(d.scalars || {}).map(([key, v]) => (
                <div key={key} className="metric-cell" title={METRIC_LABELS[key]?.hint}>
                  <div className="mc-label">{METRIC_LABELS[key]?.label || key}</div>
                  <div className="mc-value mono">{v === null ? <Unavailable compact reason={reasonFor(key, d.availability)} /> : key === "n_failures" ? String(v) : fmt(v as number)}</div>
                </div>
              ))}
            </div>
            <KV
              items={[
                ["Segmentation (GT)", JSON.stringify(d.segmentation?.gt)],
                ["Segmentation (pred)", JSON.stringify(d.segmentation?.pred)],
                ["Action validation", d.action_validation ? (d.action_validation.ok ? "ok" : `errors: ${d.action_validation.errors.join("; ")}`) + (d.action_validation.warnings?.length ? ` · warnings: ${d.action_validation.warnings.join("; ")}` : "") : "-"],
                ["Detector availability", <span className="small">{Object.entries(d.detector_availability || {}).map(([a, b]) => `${a}: ${b}`).join(" · ")}</span>],
              ]}
            />
          </Card>
        </>
      )}
    </div>
  );
}

function reasonFor(key: string, avail: Record<string, string> = {}): string {
  const map: Record<string, string> = { gatc: "gatc", tcd_px: "tcd", arc: "arc", arc_trimmed: "arc", arc_gain: "arc", arc_gt_reference: "arc", traj_mean_drift_px: "trajectory", presence_recall: "trajectory", presence_precision: "trajectory" };
  return avail[map[key]] || "unavailable";
}

function ActionAtStep({ acts, k, arc }: { acts: any; k: number; arc: any }) {
  if (!acts) return <Loading what="actions" />;
  if (!acts.available) return <Unavailable reason={acts.reason} />;
  if (k < 0 || k >= (acts.normalized || acts.physical).length) return <div className="muted">No action for this frame.</div>;
  const emb = acts.embodiment;
  const phys = acts.physical_available ? acts.physical[k] : null;
  const norm = acts.normalized ? acts.normalized[k] : null;
  const poseGroups = emb.groups.filter((g: any) => g.kind === "pose_rel_xyz_rot6d" || g.kind === "delta_xyz");
  return (
    <div>
      {!acts.physical_available && <div className="banner banner-warn">No normalization statistics: physical units unavailable; showing normalized values only.</div>}
      <table className="table compact">
        <thead>
          <tr>
            <th>Channel</th>
            <th>x</th>
            <th>y</th>
            <th>z</th>
            <th>Expected Δpx (ARC)</th>
            <th>Observed Δpx (pred)</th>
            <th>Observed Δpx (GT)</th>
          </tr>
        </thead>
        <tbody>
          {poseGroups.map((g: any) => {
            const v = phys || norm;
            const pa = arc?.per_arm?.[g.arm];
            const ps = pa?.available ? pa.per_step : null;
            const p = (a: any) => (a && a[k] && a[k][0] !== null ? `(${fmt(a[k][0], 2)}, ${fmt(a[k][1], 2)})` : "-");
            return (
              <tr key={g.name}>
                <td>
                  {g.name} <span className="muted small">{g.kind === "delta_xyz" ? "per-step Δ" : "cumulative in chunk"}</span>
                </td>
                {[0, 1, 2].map((i) => (
                  <td key={i} className="mono">
                    {fmt(v[g.start + i], 4)}
                  </td>
                ))}
                <td className="mono">{ps ? p(ps.expected_px) : <Unavailable compact reason={pa?.reason || arc?.reason} />}</td>
                <td className="mono">{ps ? p(ps.observed_pred_px) : "-"}</td>
                <td className="mono">{ps ? p(ps.observed_gt_px) : "-"}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <div className="muted small">
        {phys ? `Physical units (${emb.translation_frame}).` : "Normalized (z-scored) model input."} Image displacements are pixels on the evaluated frame grid (x right, y down). See Action Analysis for full trajectories.
      </div>
    </div>
  );
}
