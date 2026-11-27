import { useMemo, useState } from "react";
import { ActionHeatmap, LineChart, Scatter } from "../components/charts";
import { Card, Empty, ErrorBox, KV, Loading, PageHeader, RunPicker, Select, SyntheticBanner, Unavailable } from "../components/ui";
import { api } from "../lib/api";
import { useRunSelection } from "../lib/useRunSelection";
import { fmt, useAsync } from "../lib/util";

const AX = ["x", "y", "z"];
const AX_COL = ["#c0612b", "#2f5d8a", "#4f8a3a"];

function col(arr: (number | null)[][] | undefined, i: number) {
  return (arr || []).map((v) => (v && v[i] !== null && v[i] !== undefined ? v[i] : null));
}

export default function ActionAnalysis() {
  const sel = useRunSelection({ needSample: true });
  const { runId, model, sampleId } = sel;
  const [cf, setCf] = useState("");
  const [space, setSpace] = useState<"physical" | "normalized">("normalized");
  const detail = useAsync(() => (runId && sampleId ? api.sample(runId, model, sampleId) : Promise.resolve(null)), [runId, model, sampleId]);
  const acts = useAsync(() => (runId && sampleId ? api.actions(runId, model, sampleId, cf || undefined).catch((e) => ({ available: false, reason: e.message })) : Promise.resolve(null)), [runId, model, sampleId, cf]);
  const cfRows = useAsync(() => (runId ? api.counterfactual(runId, model) : Promise.resolve([])), [runId, model]);
  const d = detail.data;
  const a = acts.data;
  const arc = d?.metrics?.arc;
  const cfEpisode = useMemo(() => (cfRows.data || []).find((r: any) => r.episode_key === d?.episode_key), [cfRows.data, d?.episode_key]);
  const cfOptions = (d?.counterfactuals_available || []) as any[];

  const mat = a?.available ? (space === "physical" && a.physical_available ? a.physical : a.normalized || a.physical) : null;
  const poseGroups = a?.available ? a.embodiment.groups.filter((g: any) => g.kind === "pose_rel_xyz_rot6d" || g.kind === "delta_xyz") : [];

  return (
    <div className="page">
      <PageHeader title="Action Analysis" sub="Action vectors, commanded instrument motion, Action-Response Consistency (ARC) and counterfactual action comparisons. Image-space and robot-space quantities are labelled separately.">
        <RunPicker runs={sel.runs} runId={runId} onRun={sel.setRun} models={sel.run?.models} model={model} onModel={sel.setModel} />
        <Select label="Sample" value={sampleId} onChange={(v) => { sel.setSample(v); setCf(""); }} width={250} options={sel.modelSamples.map((s) => ({ value: s.sample_id, label: s.sample_id }))} />
      </PageHeader>
      <ErrorBox error={detail.error} />
      {!sel.runs.length && !sel.runsLoading && <Empty>No runs available.</Empty>}
      {(detail.loading || acts.loading) && <Loading what="actions" />}
      {d && a && (
        <>
          <SyntheticBanner show={d.synthetic} />
          {!a.available ? (
            <Card title="Action vectors">
              <Unavailable reason={a.reason} />
            </Card>
          ) : (
            <>
              <Card
                title="Unified 44-D action sequence"
                sub={`${a.embodiment.tag} · native ${a.embodiment.native_dim ?? "variable"}D + ${a.embodiment.padding ?? "?"} zero-padded dims · stored as ${a.space}${a.physical_available ? "" : " (no normalization statistics)"}`}
                actions={<Select label="Values" value={space} onChange={(v) => setSpace(v as any)} options={[{ value: "normalized", label: "normalized z-scores (model input)" }, { value: "physical", label: a.physical_available ? "physical units (per-channel colour scale)" : "physical (unavailable)" }]} />}
              >
                {space === "physical" && !a.physical_available && <div className="banner banner-warn">Physical units unavailable without normalization statistics, showing normalized model input.</div>}
                <ActionHeatmap values={mat} groups={a.embodiment.groups} nativeDim={a.embodiment.native_dim} title="" fixedScale={space === "normalized" || !a.physical_available ? 3 : undefined} />
                <div className="validation">
                  <b>Validation:</b> {a.validation.ok ? <span className="ok-text">passed</span> : <span className="err-text">{a.validation.errors.join("; ")}</span>}
                  {a.validation.warnings.map((w: string) => (
                    <div key={w} className="warn-text small">
                      ⚠ {w}
                    </div>
                  ))}
                </div>
              </Card>
              <div className="grid-2">
                {poseGroups.map((g: any) => {
                  const pa = arc?.per_arm?.[g.arm];
                  const ps = pa?.per_step;
                  const du = ps?.commanded_du as number[][] | undefined;
                  return (
                    <Card key={g.name} title={`Arm ${g.arm}: commanded vs observed motion`} sub={`Robot-space command (${a.embodiment.translation_frame}) mapped to image space by the GT-fitted response map J.`}>
                      {du ? (
                        <LineChart series={AX.map((ax, i) => ({ name: `commanded Δ${ax} (robot units)`, color: AX_COL[i], y: du.map((v) => v[i]) }))} xLabel="action timestep" yLabel="per-step Δ" height={150} vlines={[11.5, 23.5, 35.5, 47.5, 59.5]} />
                      ) : (
                        <div className="muted small">Commanded per-step translation is shown once ARC is computable for this arm.</div>
                      )}
                      {ps ? (
                        <>
                          <LineChart
                            series={[
                              { name: "expected Δx (J·Δu)", color: "#1d2430", y: col(ps.expected_px, 0), dashed: true },
                              { name: "observed Δx pred", color: "#c0612b", y: col(ps.observed_pred_px, 0) },
                              { name: "observed Δx GT", color: "#4f8a3a", y: col(ps.observed_gt_px, 0) },
                            ]}
                            xLabel="action timestep"
                            yLabel="Δx (px)"
                            height={150}
                            vlines={[11.5, 23.5, 35.5, 47.5, 59.5]}
                          />
                          <LineChart
                            series={[
                              { name: "expected Δy", color: "#1d2430", y: col(ps.expected_px, 1), dashed: true },
                              { name: "observed Δy pred", color: "#c0612b", y: col(ps.observed_pred_px, 1) },
                              { name: "observed Δy GT", color: "#4f8a3a", y: col(ps.observed_gt_px, 1) },
                            ]}
                            xLabel="action timestep"
                            yLabel="Δy (px)"
                            height={150}
                            vlines={[11.5, 23.5, 35.5, 47.5, 59.5]}
                          />
                        </>
                      ) : null}
                      <ArmARC pa={pa} arcReason={arc?.reason} />
                    </Card>
                  );
                })}
                {!poseGroups.length && (
                  <Card title="Instrument motion">
                    <Unavailable reason={`${a.embodiment.tag} has no Cartesian translation channels (image-space ARC not defined)`} />
                  </Card>
                )}
              </div>
              <Card title="Counterfactual action comparison" sub="Original vs perturbed action sequence for this episode, and the model's measured response (episode-level, pooled over seeds).">
                {cfOptions.length === 0 ? (
                  <Empty>No counterfactual predictions for this sample. Counterfactual analysis needs predictions from an action-conditioned world model under perturbed actions (e.g. Cosmos via the GPU adapter, surgos.adapters.cosmos).</Empty>
                ) : (
                  <>
                    <div className="row">
                      <Select label="Perturbation" value={cf} onChange={setCf} options={[{ value: "", label: "select…" }, ...cfOptions.map((c) => ({ value: c.cf_id, label: `${c.cf_id} (${c.generated_by})` }))]} />
                      {cfOptions[0]?.generated_by !== "cosmos" && <span className="badge badge-synth">counterfactuals generated by {cfOptions[0]?.generated_by}, not Cosmos outputs</span>}
                    </div>
                    {cf && a.cf && (
                      <div className="grid-2">
                        {poseGroups.map((g: any) => {
                          const orig = (a.physical || a.normalized) as number[][];
                          const pert = (a.cf.physical || a.cf.normalized) as number[][];
                          return (
                            <LineChart
                              key={g.name}
                              title={`${g.name}: x / y ${a.cf.physical ? "(physical)" : "(normalized)"}`}
                              series={[
                                { name: "original x", color: AX_COL[0], y: orig.map((r) => r[g.start]) },
                                { name: "perturbed x", color: AX_COL[0], y: pert.map((r) => r[g.start]), dashed: true },
                                { name: "original y", color: AX_COL[1], y: orig.map((r) => r[g.start + 1]) },
                                { name: "perturbed y", color: AX_COL[1], y: pert.map((r) => r[g.start + 1]), dashed: true },
                              ]}
                              height={170}
                              xLabel="action timestep"
                              vlines={[11.5, 23.5, 35.5, 47.5, 59.5]}
                            />
                          );
                        })}
                      </div>
                    )}
                    {cfEpisode ? (
                      <>
                        <table className="table">
                          <thead>
                            <tr>
                              <th>Perturbation</th>
                              <th title="cross-seed divergence perturbed vs original ÷ cross-seed divergence among original replicates">Separability</th>
                              <th title="differential ARC: perturbed − original instrument motion vs commanded difference">cARC</th>
                              <th>cARC gain</th>
                              <th title="share of change inside instrument regions ÷ area share">Locality</th>
                              <th>Divergence</th>
                              <th>Verdict (heuristic)</th>
                            </tr>
                          </thead>
                          <tbody>
                            {cfEpisode.results.map((r: any) => (
                              <tr key={r.cf_id} className={r.cf_id === cf ? "selected" : ""} onClick={() => setCf(r.cf_id)}>
                                <td>
                                  <code>{r.cf_id}</code>
                                </td>
                                <td className="mono">{fmt(r.separability, 2)}</td>
                                <td className="mono">{r.carc.available ? fmt(r.carc.carc, 2) : <Unavailable compact reason={r.carc.reason} />}</td>
                                <td className="mono">{r.carc.available ? fmt(r.carc.gain, 2) : "-"}</td>
                                <td className="mono">{fmt(r.locality, 2)}</td>
                                <td className="mono">{fmt(r.between_same_seed, 4)}</td>
                                <td title={r.verdict_reason}>
                                  <span className={`verdict v-${r.verdict}`}>{r.verdict}</span>
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                        <div className="grid-2">
                          <LineChart
                            title="Per-frame divergence from original prediction (same seed)"
                            series={cfEpisode.results.map((r: any, i: number) => ({ name: r.cf_id, color: ["#2f5d8a", "#c0612b", "#4f8a3a", "#8a3a7a", "#6b6b6b", "#b0902a", "#2a8a86"][i % 7], y: r.curve_same_seed, x0: 1 }))}
                            xLabel="frame"
                            yLabel="mean |Δ| ([-1,1])"
                            height={190}
                          />
                          <div>
                            <div className="chart-title">Dose-response (scale perturbations)</div>
                            {cfEpisode.dose_response?.available ? (
                              <>
                                <Scatter points={cfEpisode.dose_response.points.map((p: any) => ({ x: p.magnitude, y: p.divergence * 10 }))} xLabel="|α − 1|" yLabel="divergence ×10" />
                                <div className="small">
                                  Spearman ρ = <b className="mono">{fmt(cfEpisode.dose_response.spearman_rho, 2)}</b> <span className="muted">({cfEpisode.dose_response.note})</span>
                                </div>
                              </>
                            ) : (
                              <Unavailable reason={cfEpisode.dose_response?.reason} />
                            )}
                            <div className="small muted" style={{ marginTop: 8 }}>
                              Seeds: {cfEpisode.seeds.join(", ")} · generated by {cfEpisode.generated_by.join(", ")}
                            </div>
                          </div>
                        </div>
                      </>
                    ) : (
                      <Loading what="counterfactual results" />
                    )}
                  </>
                )}
              </Card>
            </>
          )}
        </>
      )}
    </div>
  );
}

function ArmARC({ pa, arcReason }: { pa: any; arcReason?: string }) {
  if (!pa) return <Unavailable reason={arcReason || "ARC not computed"} />;
  const gate = pa.gate || {};
  const r2 = gate.r2_gt_crossfit ?? gate.r2_gt_insample;
  const lagP = pa.lag_curve_pred ? Object.entries(pa.lag_curve_pred).sort((a, b) => Number(a[0]) - Number(b[0])) : [];
  const lagG = pa.lag_curve_gt_insample ? Object.entries(pa.lag_curve_gt_insample).sort((a, b) => Number(a[0]) - Number(b[0])) : [];
  return (
    <div className="arc-box">
      {!pa.available && (
        <div className="banner banner-warn">
          ARC unavailable for this arm: {pa.reason}
        </div>
      )}
      <KV
        items={[
          ["Response map J (px per unit)", pa.J ? <code className="small">{pa.J.map((r: number[]) => `[${r.map((x) => fmt(x, 1)).join(", ")}]`).join(" ")}</code> : "-"],
          [`GT fit R² (${gate.crossfit ? "leave-one-chunk-out" : "in-sample"})`, <span className="mono">{fmt(r2, 3)}</span>],
          ["Valid GT transitions", <span className="mono">{gate.n_valid_gt ?? "-"}</span>],
          ["Median expected motion", <span className="mono">{fmt(gate.median_expected_px, 2)} px</span>],
          ["Motion SNR vs boundary sensitivity", <span className="mono">{fmt(gate.motion_snr, 2)}</span>],
        ]}
      />
      {pa.available && (
        <table className="table compact">
          <thead>
            <tr>
              <th />
              <th>ARC</th>
              <th>ARC trimmed</th>
              <th>Gain</th>
              <th>Direction</th>
              <th>NRE</th>
              <th>Coverage</th>
            </tr>
          </thead>
          <tbody>
            {[
              ["Prediction", pa.pred],
              ["Ground truth (reference)", pa.gt],
            ].map(([lab, s]: any) => (
              <tr key={lab}>
                <td>{lab}</td>
                <td className="mono">
                  {fmt(s.arc, 3)}
                  {s.arc_ci95 && s.arc_ci95[0] !== null && <span className="ci"> [{fmt(s.arc_ci95[0], 2)}, {fmt(s.arc_ci95[1], 2)}]</span>}
                </td>
                <td className="mono">{fmt(s.arc_trimmed, 3)}</td>
                <td className="mono">{fmt(s.gain, 2)}</td>
                <td className="mono">{fmt(s.direction, 2)}</td>
                <td className="mono">{fmt(s.nre, 2)}</td>
                <td className="mono">{s.coverage !== undefined ? `${Math.round(100 * s.coverage)}%` : "-"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {lagP.length > 0 && (
        <LineChart
          title={`Temporal correspondence: ARC vs action lag (best: pred ${pa.best_lag_pred}, GT ${pa.best_lag_gt})`}
          series={[
            { name: "prediction", color: "#c0612b", y: lagP.map(([, v]) => v as number | null), x0: Number(lagP[0][0]) },
            { name: "GT (in-sample J)", color: "#4f8a3a", y: lagG.map(([, v]) => v as number | null), x0: Number(lagG[0][0]), dashed: true },
          ]}
          xLabel="lag (frames)"
          yLabel="ARC"
          height={140}
          yDomain={[-1, 1]}
        />
      )}
    </div>
  );
}
