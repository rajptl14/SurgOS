import { useCallback, useEffect, useRef, useState } from "react";
import type { Interval } from "./api";

export function fmt(v: number | null | undefined, digits = 3): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "-";
  const a = Math.abs(v);
  if (a !== 0 && (a >= 1000 || a < 1e-3)) return v.toExponential(2);
  if (a >= 100) return v.toFixed(1);
  return v.toFixed(digits);
}

export function fmtCI(iv: Interval | undefined | null, digits = 3): { est: string; ci: string | null } {
  if (!iv || iv.estimate === null || iv.estimate === undefined) return { est: "-", ci: null };
  return { est: fmt(iv.estimate, digits), ci: iv.lo !== null && iv.lo !== undefined ? `[${fmt(iv.lo, digits)}, ${fmt(iv.hi, digits)}]` : null };
}

export const METRIC_LABELS: Record<string, { label: string; unit?: string; hint: string }> = {
  fds_mean_l1: { label: "FDS (mean L1)", hint: "Upstream Frame Decay Score: mean per-frame L1 on [-1,1] scale, conditioning frame excluded. Lower is better." },
  mean_ssim: { label: "SSIM", hint: "Mean per-frame SSIM (upstream definition, data_range 2). Higher is better." },
  mean_psnr: { label: "PSNR", unit: "dB", hint: "Mean per-frame PSNR on uint8 (capped at 100 dB). Higher is better." },
  l1_slope: { label: "L1 slope", hint: "Upstream least-squares slope of per-frame L1." },
  l1_early_c1: { label: "L1 early", hint: "Upstream per-chunk L1, frames 1-12." },
  l1_mid_c2c3: { label: "L1 mid", hint: "Upstream per-chunk L1, frames 13-36." },
  l1_late_c4c6: { label: "L1 late", hint: "Upstream per-chunk L1, frames 37-72." },
  gatc: { label: "GATC", hint: "Upstream GT-Anchored Tool Consistency in [-1,1]. Requires instrument masks. Higher is better." },
  tcd_px: { label: "TCD", unit: "px", hint: "Upstream Tool Centroid Distance (Hungarian-matched, image space). Lower is better." },
  arc: { label: "ARC", hint: "SurgOS Action-Response Consistency in [-1,1]: does the instrument move as commanded? Image space." },
  arc_trimmed: { label: "ARC (trimmed)", hint: "ARC excluding transitions with outlying residuals (robust z > 5)." },
  arc_gain: { label: "ARC gain", hint: "Observed / expected motion magnitude along the commanded direction (1 = correct scale)." },
  arc_gt_reference: { label: "ARC on GT", hint: "ARC computed on ground truth with cross-fitted response map, a per-episode reference ceiling." },
  traj_mean_drift_px: { label: "Tool drift", unit: "px", hint: "Mean distance between matched GT and predicted instrument tracks (image space)." },
  presence_recall: { label: "Tool presence recall", hint: "Fraction of frames with a GT instrument where the prediction also shows one." },
  presence_precision: { label: "Tool presence precision", hint: "Fraction of frames with a predicted instrument where GT also shows one." },
  n_failures: { label: "Candidate failures", hint: "Heuristic failure indicators per sample (not validated clinical hazards)." },
};

export const CATEGORY_COLORS: Record<string, string> = {
  discontinuity: "#c0612b",
  chunk_boundary_discontinuity: "#e09a3b",
  fidelity_drop: "#b33a3a",
  progressive_divergence: "#8a3a7a",
  tool_disappearance: "#2f5d8a",
  trajectory_jump: "#2a8a86",
  inconsistent_tool_motion: "#4f8a3a",
  detail_loss: "#7d6b4f",
  motion_freeze: "#5d6b8a",
  perturbation_failure: "#9a2a5a",
};

export const MODEL_COLORS = ["#2f5d8a", "#c0612b", "#4f8a3a", "#8a3a7a", "#6b6b6b", "#b0902a", "#2a8a86"];

export function useAsync<T>(fn: () => Promise<T>, deps: unknown[]): { data: T | undefined; error: Error | undefined; loading: boolean; reload: () => void } {
  const [data, setData] = useState<T>();
  const [error, setError] = useState<Error>();
  const [loading, setLoading] = useState(true);
  const [tick, setTick] = useState(0);
  useEffect(() => {
    let live = true;
    setLoading(true);
    setError(undefined);
    fn()
      .then((d) => live && setData(d))
      .catch((e) => live && setError(e))
      .finally(() => live && setLoading(false));
    return () => {
      live = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, tick]);
  const reload = useCallback(() => setTick((t) => t + 1), []);
  return { data, error, loading, reload };
}

export function useInterval(cb: () => void, ms: number | null) {
  const ref = useRef(cb);
  ref.current = cb;
  useEffect(() => {
    if (ms === null) return;
    const id = window.setInterval(() => ref.current(), ms);
    return () => window.clearInterval(id);
  }, [ms]);
}

export function useLocalStorage(key: string, initial: string): [string, (v: string) => void] {
  const [v, setV] = useState(() => localStorage.getItem(key) ?? initial);
  const set = (x: string) => {
    localStorage.setItem(key, x);
    setV(x);
  };
  return [v, set];
}

export function shortModel(m: string): string {
  return m.replace(/^SYNTHETIC-/, "");
}

export function relTime(iso?: string): string {
  if (!iso) return "-";
  const d = new Date(iso);
  return d.toLocaleString(undefined, { year: "numeric", month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
}
