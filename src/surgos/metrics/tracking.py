"""Instrument tracking, trajectory geometry and motion-smoothness analysis (image space).

Coordinate frame: all quantities are in IMAGE PIXELS, origin top-left, x right, y down,
measured on the evaluated frame grid (no resizing). Nothing here is a robot-space quantity.

Tracking uncertainty: for every observation SurgOS reports a *boundary sensitivity*
``sigma_px`` = max displacement of the centroid when the mask is eroded or dilated by one
pixel. It is a proxy for segmentation-boundary uncertainty, not a calibrated standard error; it is
exactly 0 for centrally symmetric masks (e.g. a disk), so it underestimates uncertainty for such shapes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from surgos.segmentation import MaskSet

_K3 = np.ones((3, 3), np.uint8)


@dataclass
class Observation:
    t: int
    instance_id: int
    xy: np.ndarray  # (2,)
    area: int
    sigma_px: float


@dataclass
class Track:
    track_id: int
    T: int
    xy: np.ndarray = field(default=None)  # (T, 2) NaN when absent
    area: np.ndarray = field(default=None)
    sigma: np.ndarray = field(default=None)

    def __post_init__(self) -> None:
        if self.xy is None:
            self.xy = np.full((self.T, 2), np.nan)
            self.area = np.zeros(self.T)
            self.sigma = np.full(self.T, np.nan)

    @property
    def present(self) -> np.ndarray:
        return np.isfinite(self.xy[:, 0])

    def last_seen(self, before: int) -> int | None:
        idx = np.where(self.present[:before])[0]
        return int(idx[-1]) if idx.size else None

    def to_dict(self) -> dict:
        return {
            "track_id": self.track_id,
            "xy": [[None, None] if not np.isfinite(p[0]) else [float(p[0]), float(p[1])] for p in self.xy],
            "sigma_px": [None if not np.isfinite(s) else float(s) for s in self.sigma],
            "area": [int(a) for a in self.area],
        }


def _centroid(m: np.ndarray) -> np.ndarray | None:
    M = cv2.moments(m, binaryImage=True)
    if M["m00"] == 0:
        return None
    return np.array([M["m10"] / M["m00"], M["m01"] / M["m00"]])


def observe(ms: MaskSet, min_area_px: int = 50) -> list[list[Observation]]:
    obs: list[list[Observation]] = []
    for t in range(ms.T):
        frame_obs = []
        for iid in ms.instance_ids(t):
            m = (ms.labels[t] == iid).astype(np.uint8)
            area = int(m.sum())
            if area < min_area_px:
                continue
            c = _centroid(m)
            if c is None:
                continue
            sig = 0.0
            for alt in (cv2.erode(m, _K3), cv2.dilate(m, _K3)):
                ca = _centroid(alt)
                if ca is not None:
                    sig = max(sig, float(np.linalg.norm(ca - c)))
            frame_obs.append(Observation(t, iid, c, area, sig))
        obs.append(frame_obs)
    return obs


def track(
    obs: list[list[Observation]],
    max_jump_px: float = 60.0,
    max_gap: int = 3,
    use_ids: bool = False,
) -> list[Track]:
    """Associate per-frame observations into tracks.

    ``use_ids=True`` trusts temporally consistent instance ids (e.g. annotations, synthetic
    oracle). Otherwise frame-to-frame Hungarian assignment on centroid distance with gating at
    ``max_jump_px``; a track may be re-acquired after up to ``max_gap`` missing frames. Gating
    means a genuine teleport larger than ``max_jump_px`` starts a new track, the trajectory
    jump detector therefore also inspects track fragmentation.
    """
    T = len(obs)
    tracks: list[Track] = []
    if use_ids:
        by_id: dict[int, Track] = {}
        for t, fo in enumerate(obs):
            for o in fo:
                tr = by_id.setdefault(o.instance_id, Track(o.instance_id, T))
                tr.xy[t], tr.area[t], tr.sigma[t] = o.xy, o.area, o.sigma_px
        return [by_id[k] for k in sorted(by_id)]
    active: list[Track] = []
    next_id = 1
    for t, fo in enumerate(obs):
        cands = []
        for tr in active:
            ls = tr.last_seen(t)
            if ls is not None and t - ls <= max_gap + 1:
                cands.append(tr)
        assigned = set()
        if cands and fo:
            C = np.full((len(cands), len(fo)), 1e9)
            for i, tr in enumerate(cands):
                ls = tr.last_seen(t)
                for j, o in enumerate(fo):
                    d = float(np.linalg.norm(tr.xy[ls] - o.xy))
                    gap = t - ls
                    if d <= max_jump_px * gap:
                        C[i, j] = d
            r, c = linear_sum_assignment(C)
            for i, j in zip(r, c):
                if C[i, j] < 1e9:
                    tr = cands[i]
                    o = fo[j]
                    tr.xy[t], tr.area[t], tr.sigma[t] = o.xy, o.area, o.sigma_px
                    assigned.add(j)
        for j, o in enumerate(fo):
            if j in assigned:
                continue
            tr = Track(next_id, T)
            next_id += 1
            tr.xy[t], tr.area[t], tr.sigma[t] = o.xy, o.area, o.sigma_px
            tracks.append(tr)
            active.append(tr)
    return tracks


def match_tracks(gt: list[Track], pred: list[Track], max_mean_dist: float = 1e9) -> list[tuple[int, int, float]]:
    """Global one-to-one matching of predicted to GT tracks by mean co-visible centroid distance.

    Returns (gt_index, pred_index, mean_distance). Pairs with no co-visible frames are not matched.
    """
    if not gt or not pred:
        return []
    C = np.full((len(gt), len(pred)), 1e9)
    for i, g in enumerate(gt):
        for j, p in enumerate(pred):
            both = g.present & p.present
            if both.sum() == 0:
                continue
            d = np.linalg.norm(g.xy[both] - p.xy[both], axis=1).mean()
            # penalise pairs that overlap in few frames relative to GT visibility
            frac = both.sum() / max(1, g.present.sum())
            C[i, j] = d / max(frac, 1e-3)
    r, c = linear_sum_assignment(C)
    out = []
    for i, j in zip(r, c):
        if C[i, j] >= 1e9:
            continue
        both = gt[i].present & pred[j].present
        md = float(np.linalg.norm(gt[i].xy[both] - pred[j].xy[both], axis=1).mean())
        if md <= max_mean_dist:
            out.append((int(i), int(j), md))
    return out


def robust_z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float)
    f = np.isfinite(x)
    out = np.full_like(x, np.nan)
    if f.sum() < 3:
        return out
    med = np.median(x[f])
    mad = np.median(np.abs(x[f] - med)) * 1.4826
    scale = mad if mad > 1e-9 else (np.std(x[f]) if np.std(x[f]) > 1e-9 else 1.0)
    out[f] = (x[f] - med) / scale
    return out


def motion_profile(xy: np.ndarray) -> dict:
    """Speed / acceleration / jerk magnitudes (px per frame^k), NaN across gaps."""
    v = np.diff(xy, axis=0)
    a = np.diff(v, axis=0)
    j = np.diff(a, axis=0)
    return {
        "speed": np.linalg.norm(v, axis=1),
        "accel": np.linalg.norm(a, axis=1),
        "jerk": np.linalg.norm(j, axis=1),
    }


def _nanrms(x: np.ndarray) -> float | None:
    x = x[np.isfinite(x)]
    return float(np.sqrt(np.mean(x**2))) if x.size else None


def trajectory_analysis(
    gt_masks: MaskSet,
    pred_masks: MaskSet,
    min_area_px: int = 50,
    max_jump_px: float = 60.0,
    jump_z: float = 5.0,
    jump_min_px: float = 8.0,
) -> dict:
    """Track instruments in GT and prediction and compare trajectories (image space)."""
    T = min(gt_masks.T, pred_masks.T)
    g_obs, p_obs = observe(gt_masks.slice(0, T), min_area_px), observe(pred_masks.slice(0, T), min_area_px)
    g_tr = track(g_obs, max_jump_px, use_ids=gt_masks.consistent_ids)
    p_tr = track(p_obs, max_jump_px, use_ids=pred_masks.consistent_ids)
    # drop trivially short tracks (spurious detections)
    g_tr = [t for t in g_tr if t.present.sum() >= 3]
    p_tr = [t for t in p_tr if t.present.sum() >= 2]
    pairs = match_tracks(g_tr, p_tr)

    n_gt = np.array([len(f) for f in g_obs])
    n_pr = np.array([len(f) for f in p_obs])
    gt_has, pr_has = n_gt > 0, n_pr > 0
    tp = int((gt_has & pr_has).sum())
    presence = {
        "frames_gt_tool": int(gt_has.sum()),
        "frames_pred_tool": int(pr_has.sum()),
        "recall": tp / gt_has.sum() if gt_has.sum() else None,
        "precision": tp / pr_has.sum() if pr_has.sum() else None,
        "count_agreement": float(np.mean(n_gt == n_pr)) if T else None,
        "per_frame_gt_count": n_gt.tolist(),
        "per_frame_pred_count": n_pr.tolist(),
    }
    pair_out = []
    drift_all = []
    for gi, pj, md in pairs:
        g, p = g_tr[gi], p_tr[pj]
        d = np.linalg.norm(g.xy - p.xy, axis=1)  # NaN where either missing
        drift_all.append(d)
        gm, pm = motion_profile(g.xy), motion_profile(p.xy)
        pz = robust_z(pm["speed"])
        jumps = [
            int(t + 1)
            for t in np.where((pz > jump_z) & (pm["speed"] > jump_min_px))[0]
            # exclude jumps that GT also exhibits (real fast motion)
            if not (np.isfinite(gm["speed"][t]) and gm["speed"][t] > 0.5 * pm["speed"][t])
        ]
        both = g.present & p.present
        rec = float((both.sum()) / g.present.sum()) if g.present.sum() else None
        gj, pjr = _nanrms(gm["jerk"]), _nanrms(pm["jerk"])
        fin = np.isfinite(d)
        slope = float(np.polyfit(np.where(fin)[0], d[fin], 1)[0]) if fin.sum() >= 3 else None
        pair_out.append(
            {
                "gt_track": g.track_id,
                "pred_track": p.track_id,
                "mean_drift_px": md,
                "median_drift_px": float(np.nanmedian(d)) if fin.any() else None,
                "final_drift_px": float(d[fin][-1]) if fin.any() else None,
                "drift_slope_px_per_frame": slope,
                "drift_per_frame": [None if not np.isfinite(x) else float(x) for x in d],
                "presence_recall": rec,
                "jerk_rms_gt": gj,
                "jerk_rms_pred": pjr,
                "jerk_ratio": (pjr / gj) if (gj and pjr is not None and gj > 1e-9) else None,
                "jump_frames": jumps,
                "mean_sigma_px_gt": float(np.nanmean(g.sigma)) if np.isfinite(g.sigma).any() else None,
                "mean_sigma_px_pred": float(np.nanmean(p.sigma)) if np.isfinite(p.sigma).any() else None,
            }
        )
    if drift_all:
        D = np.vstack(drift_all)
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            per_frame = np.nanmean(D, axis=0)
        mean_drift = float(np.nanmean(D)) if np.isfinite(D).any() else None
    else:
        per_frame = np.full(T, np.nan)
        mean_drift = None
    unmatched_gt = [g_tr[i].track_id for i in range(len(g_tr)) if i not in {a for a, _, _ in pairs}]
    return {
        "available": True,
        "coordinate_frame": "image pixels (x right, y down), evaluated frame grid",
        "segmentation": {"gt": gt_masks.provenance(), "pred": pred_masks.provenance()},
        "n_gt_tracks": len(g_tr),
        "n_pred_tracks": len(p_tr),
        "pairs": pair_out,
        "unmatched_gt_tracks": unmatched_gt,
        "mean_drift_px": mean_drift,
        "drift_per_frame": [None if not np.isfinite(x) else float(x) for x in per_frame],
        "presence": presence,
        "gt_tracks": [t.to_dict() for t in g_tr],
        "pred_tracks": [t.to_dict() for t in p_tr],
    }
