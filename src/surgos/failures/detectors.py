"""Temporal reliability: heuristic candidate-failure detectors with frame-level localization.

Every detection is a CANDIDATE model error indicator produced by a documented heuristic. None
is a validated clinical hazard. Detections carry the detector name, version, thresholds and the
evidence values that triggered them, so a reviewer can audit (and accept/reject) each one.

Frame indices refer to the stitched video (frame 0 = conditioning frame). With Cosmos'
autoregressive stitching (chunk 0 = frames 0..12, chunk c>0 adds 12 new frames), chunk
boundary transitions are t -> t+1 with t+1 = 13, 25, 37, ...
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from surgos.metrics.fidelity import theil_sen_trend
from surgos.metrics.tracking import robust_z

DETECTOR_VERSION = "1.0"

CATEGORIES = {
    "discontinuity": "Abrupt frame-to-frame change in the prediction not present in ground truth",
    "chunk_boundary_discontinuity": "Discontinuity at an autoregressive chunk boundary",
    "fidelity_drop": "Sudden increase of prediction error vs. ground truth",
    "progressive_divergence": "Sustained, increasing error over the prediction horizon",
    "tool_disappearance": "Instrument visible in ground truth but missing in the prediction",
    "trajectory_jump": "Implausible instrument jump in the predicted trajectory",
    "inconsistent_tool_motion": "Instrument moves against the commanded direction",
    "detail_loss": "Loss of image detail (blur / texture collapse) relative to early prediction",
    "motion_freeze": "Prediction frozen while ground truth / actions indicate motion",
    "perturbation_failure": "Failure appearing only under a counterfactual action perturbation",
}


@dataclass
class FailureConfig:
    disc_z: float = 4.0
    disc_min_abs: float = 0.02  # mean |dI| on [0,1]
    disc_gt_ratio: float = 2.0
    drop_z: float = 4.0
    drop_min_delta_l1: float = 0.03
    div_min_total_increase: float = 0.08  # slope * horizon on [-1,1] L1 scale
    div_l1_margin: float = 0.05
    vanish_min_frames: int = 2
    vanish_presence_thr: float = 0.4
    jump_z: float = 5.0
    jump_min_px: float = 8.0
    motion_window: int = 4
    motion_min_expected_px: float = 4.0
    motion_local_arc: float = -0.2
    motion_gt_local_arc: float = 0.3
    detail_ratio: float = 0.5
    detail_min_frames: int = 2
    freeze_ratio: float = 0.15
    freeze_gt_min: float = 0.001
    consolidate_gap: int = 3
    freeze_min_frames: int = 3
    chunk_size: int = 12


@dataclass
class Detection:
    sample_id: str
    category: str
    frame_start: int
    frame_end: int  # inclusive
    score: float
    detector: str
    evidence: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)
    basis: str = "heuristic"
    version: str = DETECTOR_VERSION
    context: str = "prediction"  # or "counterfactual:<cf_id>"
    detection_id: str = ""

    def __post_init__(self) -> None:
        if not self.detection_id:
            h = hashlib.sha1(f"{self.sample_id}|{self.context}|{self.category}|{self.frame_start}|{self.frame_end}|{self.detector}".encode()).hexdigest()[:12]
            self.detection_id = f"det-{h}"

    @property
    def severity(self) -> str:
        return "high" if self.score >= 2.0 else "medium" if self.score >= 1.0 else "low"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["severity"] = self.severity
        return d


def _runs(flags: np.ndarray, min_len: int = 1, max_gap: int = 1) -> list[tuple[int, int]]:
    """Index runs of True (inclusive), merging gaps <= max_gap."""
    idx = np.where(flags)[0]
    if idx.size == 0:
        return []
    runs, s, e = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - e <= max_gap + 1:
            e = i
        else:
            runs.append((int(s), int(e)))
            s = e = i
    runs.append((int(s), int(e)))
    return [r for r in runs if r[1] - r[0] + 1 >= min_len]


def frame_diff(video: np.ndarray) -> np.ndarray:
    """e_t = mean |V_t - V_{t-1}| on [0,1], for t = 1..T-1 (index 0 -> transition 0->1)."""
    v = video.astype(np.float32) / 255.0
    return np.abs(np.diff(v, axis=0)).mean(axis=(1, 2, 3))


def _lap_var(fr: np.ndarray) -> float:
    g = cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def detect_discontinuities(sample_id, pred, gt=None, cfg=FailureConfig(), context="prediction") -> list[Detection]:
    e = frame_diff(pred)
    g = frame_diff(gt) if gt is not None else None
    resid = e - g if g is not None else e
    z = robust_z(resid)
    flags = (z > cfg.disc_z) & (e > cfg.disc_min_abs)
    if g is not None:
        flags &= e > cfg.disc_gt_ratio * (g + 1e-4)
    out = []
    for s, en in _runs(flags, 1, 0):
        frames = list(range(s + 1, en + 2))  # transition index i -> frame i+1
        boundary = any(f > 1 and (f - 1) % cfg.chunk_size == 0 for f in frames)
        cat = "chunk_boundary_discontinuity" if boundary else "discontinuity"
        zmax = float(np.nanmax(z[s : en + 1]))
        out.append(
            Detection(
                sample_id,
                cat,
                frames[0],
                frames[-1],
                zmax / cfg.disc_z,
                "frame_diff_robust_z",
                evidence={
                    "max_robust_z": zmax,
                    "pred_frame_diff": float(e[s : en + 1].max()),
                    "gt_frame_diff": None if g is None else float(g[s : en + 1].max()),
                    "gt_referenced": g is not None,
                },
                params={"z": cfg.disc_z, "min_abs": cfg.disc_min_abs, "gt_ratio": cfg.disc_gt_ratio},
                context=context,
            )
        )
    return out


def detect_fidelity_drops(sample_id, l1: np.ndarray, ssim: np.ndarray | None, cfg=FailureConfig()) -> list[Detection]:
    if l1.size < 4:
        return []
    d = np.diff(l1, prepend=l1[0])
    z = robust_z(d)
    flags = (z > cfg.drop_z) & (d > cfg.drop_min_delta_l1)
    out = []
    for s, e in _runs(flags, 1, 0):
        out.append(
            Detection(
                sample_id,
                "fidelity_drop",
                s + 1,
                e + 1,
                float(np.nanmax(z[s : e + 1])) / cfg.drop_z,
                "l1_jump_robust_z",
                evidence={
                    "delta_l1": float(d[s : e + 1].max()),
                    "l1_after": float(l1[e]),
                    "ssim_after": None if ssim is None or ssim.size <= e else float(ssim[e]),
                },
                params={"z": cfg.drop_z, "min_delta": cfg.drop_min_delta_l1},
            )
        )
    return out


def detect_progressive_divergence(sample_id, l1: np.ndarray, cfg=FailureConfig()) -> list[Detection]:
    tr = theil_sen_trend(l1)
    if tr.slope is None or not tr.increasing:
        return []
    total = tr.slope * l1.size
    if total < cfg.div_min_total_increase:
        return []
    early = float(np.median(l1[: min(cfg.chunk_size, l1.size)]))
    above = np.where(l1 > early + cfg.div_l1_margin)[0]
    start = int(above[0]) + 1 if above.size else 1
    return [
        Detection(
            sample_id,
            "progressive_divergence",
            start,
            int(l1.size),
            total / cfg.div_min_total_increase,
            "theil_sen_trend",
            evidence={"slope_per_frame": tr.slope, "slope_ci": [tr.lo, tr.hi], "total_increase": total, "early_median_l1": early},
            params={"min_total_increase": cfg.div_min_total_increase, "margin": cfg.div_l1_margin},
        )
    ]


def detect_tool_disappearance(sample_id, traj: dict | None, gatc: dict | None, cfg=FailureConfig()) -> list[Detection]:
    out = []
    if traj is not None and traj.get("available"):
        gtc = np.array(traj["presence"]["per_frame_gt_count"])
        prc = np.array(traj["presence"]["per_frame_pred_count"])
        flags = (gtc - prc) >= 1
        for s, e in _runs(flags, cfg.vanish_min_frames, 0):
            out.append(
                Detection(
                    sample_id,
                    "tool_disappearance",
                    s,
                    e,
                    float((gtc[s : e + 1] - prc[s : e + 1]).mean()) * (e - s + 1) / cfg.vanish_min_frames,
                    "instance_count_deficit",
                    evidence={"gt_count": gtc[s : e + 1].tolist(), "pred_count": prc[s : e + 1].tolist()},
                    params={"min_frames": cfg.vanish_min_frames},
                )
            )
        return out
    if gatc is not None and gatc.get("available"):
        p = np.array([np.nan if v is None else v for v in gatc["presence_per_frame"]], float)
        flags = np.nan_to_num(p, nan=1.0) < cfg.vanish_presence_thr
        for s, e in _runs(flags, cfg.vanish_min_frames, 0):
            out.append(
                Detection(
                    sample_id,
                    "tool_disappearance",
                    s + 1,
                    e + 1,
                    float(cfg.vanish_presence_thr / max(np.nanmin(p[s : e + 1]), 0.05)),
                    "gatc_presence_penalty",
                    evidence={"min_presence": float(np.nanmin(p[s : e + 1])), "note": "GT masks only (no predicted masks)"},
                    params={"presence_thr": cfg.vanish_presence_thr, "min_frames": cfg.vanish_min_frames},
                )
            )
    return out


def detect_trajectory_jumps(sample_id, traj: dict | None, cfg=FailureConfig()) -> list[Detection]:
    if traj is None or not traj.get("available"):
        return []
    out = []
    for pr in traj["pairs"]:
        for f in pr["jump_frames"]:
            out.append(
                Detection(
                    sample_id,
                    "trajectory_jump",
                    int(f),
                    int(f),
                    1.0,
                    "track_speed_robust_z",
                    evidence={"gt_track": pr["gt_track"], "pred_track": pr["pred_track"]},
                    params={"z": cfg.jump_z, "min_px": cfg.jump_min_px},
                )
            )
    # Fragmentation: a GT track's matched prediction disappears and a new predicted track appears
    # far away within 1 frame -> teleport larger than the tracker gate.
    p_tracks = traj.get("pred_tracks", [])
    starts = {}
    for t in p_tracks:
        xs = [i for i, p in enumerate(t["xy"]) if p[0] is not None]
        if xs:
            starts[t["track_id"]] = (xs[0], xs[-1], t["xy"])
    for a, (_s1, e1, xy1) in starts.items():
        for b, (s2, _e2, xy2) in starts.items():
            if a == b or not (0 <= s2 - e1 <= 1) or s2 == 0:
                continue
            d = float(np.hypot(xy2[s2][0] - xy1[e1][0], xy2[s2][1] - xy1[e1][1]))
            if d > 3 * cfg.jump_min_px:
                out.append(
                    Detection(
                        sample_id,
                        "trajectory_jump",
                        int(s2),
                        int(s2),
                        d / (3 * cfg.jump_min_px),
                        "track_fragmentation",
                        evidence={"from_track": a, "to_track": b, "jump_px": d},
                        params={"min_px": 3 * cfg.jump_min_px},
                    )
                )
    return out


def detect_inconsistent_motion(sample_id, arc: dict | None, cfg=FailureConfig()) -> list[Detection]:
    if arc is None or not arc.get("available"):
        return []
    out = []
    w = cfg.motion_window
    for arm, r in arc["per_arm"].items():
        if not r.get("available"):
            continue
        ps = r["per_step"]
        xh = np.asarray(ps["expected_px"], float)
        ob = np.array([[np.nan, np.nan] if v[0] is None else v for v in ps["observed_pred_px"]], float)
        og = np.array([[np.nan, np.nan] if v[0] is None else v for v in ps["observed_gt_px"]], float)
        N = len(xh)
        flags = np.zeros(N, bool)
        local = np.full(N, np.nan)
        for k in range(0, N - w + 1):
            sl = slice(k, k + w)
            e, d, g = xh[sl], ob[sl], og[sl]
            m = np.isfinite(d).all(1)
            if m.sum() < w - 1 or np.linalg.norm(e[m], axis=1).sum() < cfg.motion_min_expected_px:
                continue
            num = float(np.sum(d[m] * e[m]))
            den = float(np.sqrt(np.sum(d[m] ** 2) * np.sum(e[m] ** 2)))
            la = num / den if den > 1e-9 else 0.0
            mg = np.isfinite(g).all(1)
            gnum, gden = float(np.sum(g[mg] * e[mg])), float(np.sqrt(np.sum(g[mg] ** 2) * np.sum(e[mg] ** 2)))
            gla = gnum / gden if gden > 1e-9 else None
            local[k] = la
            if la < cfg.motion_local_arc and (gla is None or gla >= cfg.motion_gt_local_arc):
                flags[sl] = True
        lag = arc.get("lag", 0)
        for s, e in _runs(flags, 1, 0):
            out.append(
                Detection(
                    sample_id,
                    "inconsistent_tool_motion",
                    s + 1 + lag,
                    e + 1 + lag,
                    float(-np.nanmin(local[max(0, s - w + 1) : e + 1]) / abs(cfg.motion_local_arc))
                    if np.isfinite(local[max(0, s - w + 1) : e + 1]).any()
                    else 1.0,
                    "windowed_arc",
                    evidence={
                        "arm": arm,
                        "min_local_arc": float(np.nanmin(local[max(0, s - w + 1) : e + 1])) if np.isfinite(local[max(0, s - w + 1) : e + 1]).any() else None,
                    },
                    params={"window": w, "local_arc": cfg.motion_local_arc, "gt_local_arc": cfg.motion_gt_local_arc},
                )
            )
    return out


def detect_detail_loss(sample_id, pred, gt=None, cfg=FailureConfig(), context="prediction") -> list[Detection]:
    lp = np.array([_lap_var(f) for f in pred[1:]])
    if gt is not None:
        lg = np.array([_lap_var(f) for f in gt[1 : len(pred)]])
        ratio = lp[: lg.size] / (lg + 1e-6)
    else:
        ratio = lp
    ref = float(np.median(ratio[: min(cfg.chunk_size, ratio.size)]))
    if ref <= 1e-9:
        return []
    rel = ratio / ref
    out = []
    for s, e in _runs(rel < cfg.detail_ratio, cfg.detail_min_frames, 0):
        out.append(
            Detection(
                sample_id,
                "detail_loss",
                s + 1,
                e + 1,
                float(cfg.detail_ratio / max(rel[s : e + 1].min(), 0.05)),
                "laplacian_variance_ratio",
                evidence={"min_relative_detail": float(rel[s : e + 1].min()), "gt_referenced": gt is not None},
                params={"ratio": cfg.detail_ratio, "min_frames": cfg.detail_min_frames},
                context=context,
            )
        )
    return out


def detect_motion_freeze(sample_id, pred, gt, cfg=FailureConfig()) -> list[Detection]:
    if gt is None:
        return []
    e, g = frame_diff(pred), frame_diff(gt[: len(pred)])
    n = min(e.size, g.size)
    e, g = e[:n], g[:n]
    # frozen: the prediction changes far less than both its own typical frame change and the GT
    # change, while GT is moving. Whole-frame means dilute instrument motion, hence the low gt_min.
    typical = float(np.median(e)) if e.size else 0.0
    flags = (g > cfg.freeze_gt_min) & (e < cfg.freeze_ratio * np.minimum(g, typical if typical > 0 else g))
    out = []
    for s, en in _runs(flags, cfg.freeze_min_frames, 0):
        out.append(
            Detection(
                sample_id,
                "motion_freeze",
                s + 1,
                en + 1,
                float((en - s + 1) / cfg.freeze_min_frames),
                "frame_diff_ratio",
                evidence={"pred_motion": float(e[s : en + 1].mean()), "gt_motion": float(g[s : en + 1].mean())},
                params={"ratio": cfg.freeze_ratio, "gt_min": cfg.freeze_gt_min, "min_frames": cfg.freeze_min_frames},
            )
        )
    return out


def run_detectors(
    sample_id: str,
    gt: np.ndarray | None,
    pred: np.ndarray,
    fidelity: dict | None = None,
    gatc: dict | None = None,
    traj: dict | None = None,
    arc: dict | None = None,
    cfg: FailureConfig | None = None,
) -> tuple[list[Detection], dict]:
    """Run all applicable detectors. Returns (detections, detector availability map)."""
    cfg = cfg or FailureConfig()
    dets: list[Detection] = []
    avail = {}
    dets += detect_discontinuities(sample_id, pred, gt, cfg)
    avail["discontinuity"] = "gt-referenced" if gt is not None else "prediction-only"
    if fidelity is not None:
        l1 = np.asarray(fidelity["per_frame"]["l1"], float)
        ss = np.asarray(fidelity["per_frame"]["ssim"], float)
        dets += detect_fidelity_drops(sample_id, l1, ss, cfg)
        dets += detect_progressive_divergence(sample_id, l1, cfg)
        avail["fidelity_drop"] = avail["progressive_divergence"] = "available"
    else:
        avail["fidelity_drop"] = avail["progressive_divergence"] = "unavailable: no ground truth"
    if (traj and traj.get("available")) or (gatc and gatc.get("available")):
        dets += detect_tool_disappearance(sample_id, traj, gatc, cfg)
        avail["tool_disappearance"] = "instance masks" if traj and traj.get("available") else "GT masks + GATC presence"
    else:
        avail["tool_disappearance"] = "unavailable: no instrument masks"
    if traj and traj.get("available"):
        dets += detect_trajectory_jumps(sample_id, traj, cfg)
        avail["trajectory_jump"] = "available"
    else:
        avail["trajectory_jump"] = "unavailable: no instrument masks for prediction"
    if arc and arc.get("available"):
        dets += detect_inconsistent_motion(sample_id, arc, cfg)
        avail["inconsistent_tool_motion"] = "available"
    else:
        avail["inconsistent_tool_motion"] = "unavailable: " + (arc or {}).get("reason", "ARC not computed")
    dets += detect_detail_loss(sample_id, pred, gt, cfg)
    avail["detail_loss"] = "gt-referenced" if gt is not None else "prediction-only"
    if gt is not None:
        dets += detect_motion_freeze(sample_id, pred, gt, cfg)
        avail["motion_freeze"] = "available"
    else:
        avail["motion_freeze"] = "unavailable: no ground truth"
    dets = consolidate(dets, cfg.consolidate_gap)
    dets.sort(key=lambda d: (d.frame_start, d.category))
    return dets, avail


def consolidate(dets: list[Detection], gap: int = 3) -> list[Detection]:
    """Merge detections of the same category/context separated by <= ``gap`` frames into one event
    (e.g. an instrument jump out and back produces two raw jumps but is one reviewable event)."""
    out: list[Detection] = []
    key = lambda d: (d.context, d.category)
    for k in sorted({key(d) for d in dets}):
        group = sorted([d for d in dets if key(d) == k], key=lambda d: d.frame_start)
        cur = group[0]
        merged = [cur]
        for d in group[1:]:
            if d.frame_start - cur.frame_end <= gap:
                cur = Detection(
                    cur.sample_id,
                    cur.category,
                    cur.frame_start,
                    max(cur.frame_end, d.frame_end),
                    max(cur.score, d.score),
                    cur.detector if cur.detector == d.detector else f"{cur.detector}+{d.detector}",
                    evidence={"merged": [m.evidence for m in [*merged, d]]},
                    params=cur.params,
                    context=cur.context,
                )
                merged.append(d)
            else:
                out.append(cur if len(merged) > 1 else merged[0])
                cur, merged = d, [d]
        out.append(cur)
    return out


def counterfactual_failures(sample_id: str, cf_id: str, base_pred: np.ndarray, cf_pred: np.ndarray, cfg: FailureConfig | None = None) -> list[Detection]:
    """GT-free detectors on a counterfactual prediction, keeping only events absent from the base prediction."""
    cfg = cfg or FailureConfig()
    ctx = f"counterfactual:{cf_id}"
    base = detect_discontinuities(sample_id, base_pred, None, cfg) + detect_detail_loss(sample_id, base_pred, None, cfg)
    cand = detect_discontinuities(sample_id, cf_pred, None, cfg, ctx) + detect_detail_loss(sample_id, cf_pred, None, cfg, ctx)
    out = []
    for d in cand:
        overlap = any(b.category == d.category and not (b.frame_end < d.frame_start - 1 or b.frame_start > d.frame_end + 1) for b in base)
        if not overlap:
            out.append(
                Detection(
                    sample_id,
                    "perturbation_failure",
                    d.frame_start,
                    d.frame_end,
                    d.score,
                    f"cf:{d.detector}",
                    evidence={**d.evidence, "underlying_category": d.category, "cf_id": cf_id},
                    params=d.params,
                    context=ctx,
                )
            )
    return out
