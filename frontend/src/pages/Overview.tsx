import { useState } from "react";
import { Link } from "react-router-dom";
import { HBar } from "../components/charts";
import { Card, Empty, ErrorBox, Loading, MetricValue, PageHeader, Stat, SyntheticBadge, SyntheticBanner } from "../components/ui";
import { api } from "../lib/api";
import { CATEGORY_COLORS, fmt, relTime, shortModel, useAsync, useInterval } from "../lib/util";

export default function Overview() {
  const ov = useAsync(() => api.overview(), []);
  const [job, setJob] = useState<any>(null);
  useInterval(
    async () => {
      if (!job || job.status !== "running") return;
      const j = await api.job(job.job_id);
      setJob(j);
      if (j.status !== "running") ov.reload();
    },
    job?.status === "running" ? 1500 : null,
  );
  const d = ov.data;
  return (
    <div className="page">
      <PageHeader
        title="Research Overview"
        sub="Experiments, models, dataset coverage, prediction quality and failure distributions across all registered SurgOS runs."
      >

      </PageHeader>
      {job && (
        <div className={`banner ${job.status === "error" ? "banner-err" : "banner-info"}`}>
          Job {job.job_id}: {job.status}
          {job.progress && `, ${job.progress.stage} ${job.progress.i}/${job.progress.n}`}
          {job.error && `, ${job.error}`}
        </div>
      )}
      <ErrorBox error={ov.error} />
      {ov.loading && !d && <Loading what="overview" />}
      {d && d.n_runs === 0 && (
        <Empty>
          No runs registered yet. Run <code>scripts/run_openh_eval.sh</code> (real Open-H data, CPU) or <code>surgos run config.yaml</code>, then reload.
        </Empty>
      )}
      {d && d.n_runs > 0 && (
        <>
          <SyntheticBanner show={d.any_synthetic} />
          <div className="stats-row">
            <Stat label="Experiments" value={d.n_runs} sub={d.all_synthetic ? "all synthetic" : d.any_synthetic ? "some synthetic" : "real data"} />
            <Stat label="Models evaluated" value={d.n_models} sub={d.models.map(shortModel).slice(0, 4).join(", ")} />
            <Stat label="Samples evaluated" value={d.n_samples} sub={`${d.datasets.length} datasets · ${d.embodiments.length} embodiments`} />
            <Stat label="Candidate failures" value={d.n_failures} sub="heuristic indicators" />
          </div>
          <Card title="Prediction quality by run and model" sub="Episode-level means with 95% episode-cluster bootstrap intervals. Hover a value for method and n.">
              <div className="table-wrap">
              <table className="table">
                <thead>
                  <tr>
                    <th>Run / model</th>
                    <th>Episodes</th>
                    <th>FDS ↓</th>
                    <th>SSIM ↑</th>
                    <th>GATC ↑</th>
                    <th>ARC ↑</th>
                    <th>Failures</th>
                  </tr>
                </thead>
                <tbody>
                  {d.snapshot.map((s: any) => (
                    <tr key={s.run_id + s.model}>
                      <td>
                        <Link to={`/benchmark?run=${s.run_id}`}>{shortModel(s.model)}</Link> <SyntheticBadge on={s.synthetic} />
                        <div className="muted small">{s.run_name}</div>
                      </td>
                      <td className="mono">{s.n_episodes}</td>
                      <td>
                        <MetricValue iv={s.fds_mean_l1} showN={false} />
                      </td>
                      <td>
                        <MetricValue iv={s.mean_ssim} showN={false} />
                      </td>
                      <td>
                        <MetricValue iv={s.gatc} showN={false} />
                      </td>
                      <td>
                        <MetricValue iv={s.arc} />
                      </td>
                      <td className="mono">{s.n_failures}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            </Card>
          <div className="grid-2">
            <Card title="Failure distribution" sub="Candidate failure indicators summed over all runs. Heuristic, not validated clinical hazards.">
              <HBar
                items={Object.entries(d.failures_by_category as Record<string, number>)
                  .sort((a, b) => b[1] - a[1])
                  .map(([k, v]) => ({ label: k.replace(/_/g, " "), value: v, color: CATEGORY_COLORS[k] }))}
              />
            </Card>
            <Card title="Dataset coverage">
              <DatasetCoverage d={d} />
            </Card>
          </div>
            <Card title="Run history">
              <table className="table">
                <thead>
                  <tr>
                    <th>Run</th>
                    <th>Created</th>
                    <th>Status</th>
                    <th>Samples</th>
                    <th>CF episodes</th>
                    <th>Wall time</th>
                  </tr>
                </thead>
                <tbody>
                  {d.runs.map((r: any) => (
                    <tr key={r.run_id}>
                      <td>
                        <Link to={`/reports?run=${r.run_id}`}>{r.name}</Link> <SyntheticBadge on={r.synthetic} />
                        <div className="muted small mono">{r.run_id}</div>
                      </td>
                      <td className="small">{relTime(r.created)}</td>
                      <td>
                        <span className={`status status-${r.status}`}>{r.status}</span>
                      </td>
                      <td className="mono">
                        {r.n_samples}
                        {r.n_errors ? <span className="err-text"> ({r.n_errors} err)</span> : null}
                      </td>
                      <td className="mono">{r.n_counterfactual_episodes ?? "-"}</td>
                      <td className="mono">{r.wall_time_s !== undefined ? `${fmt(r.wall_time_s, 1)} s` : "-"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </Card>
        </>
      )}
    </div>
  );
}

function DatasetCoverage({ d }: { d: any }) {
  const groups: [string, string[]][] = [
    ["Datasets / procedures", d.datasets],
    ["Embodiments", d.embodiments],
    ["Models", d.models],
  ];
  return (
    <>
      <div className="cov">
        {groups.map(([title, items]) => (
          <div key={title}>
            <div className="kv-title">{title}</div>
            {items.map((x) => (
              <span key={x} className="chip">
                {x}
              </span>
            ))}
          </div>
        ))}
      </div>
      <p className="muted small" style={{ marginTop: 12 }}>
        Real Cosmos predictions are added by importing upstream inference outputs (<code>surgos import-upstream-inference</code>) or generating them with the GPU adapter; see Research Reports → docs.
      </p>
    </>
  );
}
