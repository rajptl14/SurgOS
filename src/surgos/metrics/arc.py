"""Action-Response Consistency (ARC), proposed by SurgOS.

Question: when the robot is commanded to move an instrument, does the predicted video show
that instrument moving accordingly?

Full definition, assumptions and limitations: docs/METRICS.md §ARC. Summary:

1. For each arm ``a`` with a translational channel, commanded per-step translation
   ``du_k`` (physical units, embodiment frame; ``ActionSequence.incremental_translation``).
2. Observed image displacement of the arm's instrument ``dx_k = x(k+1+lag) - x(k+lag)``
   (pixels; centroid of the tracked instrument mask).
3. Response map ``J_a`` (2x3) mapping commanded translation to expected image displacement:
   * ``gt-fitted`` (default): ridge least squares on the GROUND-TRUTH video of the same
     episode. This absorbs unknown camera intrinsics, depth and axis conventions, under a
     locally-linear (approximately constant depth/pose) assumption.
   * ``calibrated``: ``J = diag(fx, fy) / Z @ A`` from a user-supplied pinhole model.
4. Identifiability gate on GT: cross-fitted (leave-one-chunk-out) R^2 >= ``min_r2``, at least
   ``min_transitions`` valid transitions and median expected motion >= ``min_expected_px``.
   If the gate fails ARC is UNAVAILABLE for that arm, with the reason, never imputed.
5. With expected motion ``xh_k = J du_k`` and observed ``dx_k`` over valid transitions V:

       ARC  = sum_V <dx_k, xh_k> / sqrt(sum_V |dx_k|^2 * sum_V |xh_k|^2)        in [-1, 1]
       Gain = sum_V <dx_k, xh_k> / sum_V |xh_k|^2                                (1 = correct scale)
       Dir  = sum_W |xh_k| cos(dx_k, xh_k) / sum_W |xh_k|,  W = {k: |xh_k| >= tau}
       NRE  = sqrt(sum_V |dx_k - xh_k|^2 / sum_V |xh_k|^2)

   ARC is the uncentred vector correlation between commanded-expected and observed motion:
   +1 = the instrument moves exactly along the commanded direction profile (any global scale),
   0 = motion unrelated to the command (or no motion), -1 = systematically reversed.
   ARC is also computed on GT itself with cross-fitted J, giving a per-episode reference
   ceiling ``ARC_gt`` that reflects tracking noise and model mis-specification.
6. Temporal correspondence: ARC is evaluated for lags in [-L, L]; the best lag is reported.
7. Uncertainty: chunk-block bootstrap CI (transitions within a chunk are autocorrelated) and a
   motion-SNR term comparing expected motion with segmentation boundary sensitivity.

ARC is IMAGE-SPACE ONLY. It does not measure robot-space (3D) tool pose; monocular predicted
video does not determine it. Rotation and gripper channels are not covered by ARC.
"""

from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass, field

import numpy as np

from surgos.io.actions import ActionSequence, ActionValidationError
from surgos.metrics.tracking import Track, match_tracks, observe, track
from surgos.segmentation import MaskSet


@dataclass
class ARCConfig:
    action_lag: int | None = None  # None -> use ActionSequence.action_lag
    max_lag: int = 3
    ridge: float = 1e-6
    min_transitions: int = 8
    min_r2: float = 0.25
    min_expected_px: float = 0.5
    direction_tau_px: float = 0.5
    min_area_px: int = 50
    max_jump_px: float = 60.0
    max_area_change: float = 0.4
    n_boot: int = 500
    seed: int = 0


@dataclass
class ResponseModel:
    """Per-arm response maps fitted on GT; reused for counterfactual evaluation."""

    J: dict[str, np.ndarray] = field(default_factory=dict)
    gt_track: dict[str, int] = field(default_factory=dict)  # arm -> index into gt tracks
    mode: str = "gt-fitted"
    lag: int = 0

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "lag": self.lag,
            "J": {a: m.tolist() for a, m in self.J.items()},
            "gt_track_index": self.gt_track,
        }


# ----------------------------------------------------------------------
# primitives
# ----------------------------------------------------------------------
def transitions(xy: np.ndarray, n_actions: int, lag: int, area: np.ndarray | None = None, max_area_change: float = 0.4) -> np.ndarray:
    """Observed displacement dx_k = x(k+1+lag) - x(k+lag) for k < n_actions; NaN where invalid.

    Validity gate: if mask areas are given, transitions whose relative area change exceeds
    ``max_area_change`` are invalid (instrument entering/leaving the view or being occluded makes
    the centroid move for reasons other than instrument motion).
    """
    T = xy.shape[0]
    dx = np.full((n_actions, 2), np.nan)
    for k in range(n_actions):
        f0, f1 = k + lag, k + 1 + lag
        if 0 <= f0 < T and 0 <= f1 < T:
            if area is not None:
                a0, a1 = float(area[f0]), float(area[f1])
                if max(a0, a1) <= 0 or abs(a1 - a0) / max(a0, a1) > max_area_change:
                    continue
            dx[k] = xy[f1] - xy[f0]
    return dx


def track_transitions(tr: Track, n_actions: int, lag: int, max_area_change: float = 0.4) -> np.ndarray:
    return transitions(tr.xy, n_actions, lag, tr.area, max_area_change)


def fit_response_map(du: np.ndarray, dx: np.ndarray, ridge: float = 1e-6) -> tuple[np.ndarray | None, int]:
    """Ridge LS for dx ≈ J du (no intercept). Returns (J (2x3), n_used)."""
    m = np.isfinite(dx).all(1) & np.isfinite(du).all(1)
    if m.sum() < 3:
        return None, int(m.sum())
    U, X = du[m], dx[m]
    G = U.T @ U
    lam = ridge * max(np.trace(G) / 3.0, 1e-12)
    J = np.linalg.solve(G + lam * np.eye(3), U.T @ X).T
    return J, int(m.sum())


def _r2_uncentred(dx: np.ndarray, pred: np.ndarray) -> float | None:
    m = np.isfinite(dx).all(1) & np.isfinite(pred).all(1)
    if m.sum() == 0:
        return None
    sst = float(np.sum(dx[m] ** 2))
    if sst <= 1e-12:
        return None
    return 1.0 - float(np.sum((dx[m] - pred[m]) ** 2)) / sst


def crossfit_predictions(du: np.ndarray, dx: np.ndarray, chunk_ids: np.ndarray, ridge: float) -> tuple[np.ndarray, bool]:
    """Leave-one-chunk-out predictions xh_k. Falls back to in-sample if < 2 usable chunks."""
    out = np.full_like(dx, np.nan)
    chunks = np.unique(chunk_ids)
    ok = 0
    for c in chunks:
        train = chunk_ids != c
        J, _n = fit_response_map(du[train], dx[train], ridge)
        if J is None:
            continue
        ok += 1
        out[chunk_ids == c] = du[chunk_ids == c] @ J.T
    if ok < 2:
        J, _ = fit_response_map(du, dx, ridge)
        if J is None:
            return out, False
        return du @ J.T, False
    return out, True


def response_stats(dx: np.ndarray, xh: np.ndarray, tau_px: float = 0.5) -> dict:
    m = np.isfinite(dx).all(1) & np.isfinite(xh).all(1)
    n = int(m.sum())
    res = {"n_valid": n, "coverage": n / max(1, len(dx))}
    if n == 0:
        return {**res, "arc": None, "arc_trimmed": None, "n_trimmed": 0, "gain": None, "direction": None, "nre": None, "rmse_px": None}
    d, e = dx[m], xh[m]
    sdd, see, sde = float(np.sum(d * d)), float(np.sum(e * e)), float(np.sum(d * e))
    arc = sde / np.sqrt(sdd * see) if sdd > 1e-12 and see > 1e-12 else (0.0 if see > 1e-12 else None)
    gain = sde / see if see > 1e-12 else None
    en = np.linalg.norm(e, axis=1)
    dn = np.linalg.norm(d, axis=1)
    w = en >= tau_px
    if w.any():
        cos = np.where(dn[w] > 1e-9, np.sum(d[w] * e[w], axis=1) / (dn[w] * en[w] + 1e-12), 0.0)
        direction = float(np.sum(en[w] * cos) / np.sum(en[w]))
    else:
        direction = None
    nre = float(np.sqrt(np.sum((d - e) ** 2) / see)) if see > 1e-12 else None
    # Trimmed ARC: ARC is energy-weighted, so a single large jump (e.g. an instrument teleport)
    # can dominate it. arc_trimmed excludes transitions whose residual |dx - xh| has robust z > 5.
    # It is reported alongside, never instead of, ARC.
    r = np.linalg.norm(d - e, axis=1)
    med = np.median(r)
    mad = 1.4826 * np.median(np.abs(r - med))
    keep = (r - med) / mad <= 5.0 if mad > 1e-9 else np.ones_like(r, bool)
    arc_trim = None
    if keep.sum() >= 3:
        dk, ek = d[keep], e[keep]
        a_, b_ = float(np.sum(dk * dk)), float(np.sum(ek * ek))
        arc_trim = float(np.sum(dk * ek) / np.sqrt(a_ * b_)) if a_ > 1e-12 and b_ > 1e-12 else None
    return {
        **res,
        "arc_trimmed": arc_trim,
        "n_trimmed": int((~keep).sum()),
        "arc": None if arc is None else float(arc),
        "gain": None if gain is None else float(gain),
        "direction": direction,
        "nre": nre,
        "rmse_px": float(np.sqrt(np.mean(np.sum((d - e) ** 2, axis=1)))),
    }


def block_bootstrap_arc(dx, xh, chunk_ids, n_boot=500, seed=0, alpha=0.05) -> tuple[float | None, float | None]:
    m = np.isfinite(dx).all(1) & np.isfinite(xh).all(1)
    chunks = np.unique(chunk_ids[m])
    if chunks.size < 2:
        return None, None
    rng = np.random.default_rng(seed)
    per = {c: (dx[m & (chunk_ids == c)], xh[m & (chunk_ids == c)]) for c in chunks}
    sums = {c: (np.sum(d * d), np.sum(e * e), np.sum(d * e)) for c, (d, e) in per.items()}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(chunks, size=chunks.size, replace=True)
        sdd = sum(sums[c][0] for c in pick)
        see = sum(sums[c][1] for c in pick)
        sde = sum(sums[c][2] for c in pick)
        if sdd > 1e-12 and see > 1e-12:
            vals.append(sde / np.sqrt(sdd * see))
    if len(vals) < 10:
        return None, None
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def calibrated_map(calibration: dict) -> np.ndarray:
    """J from a pinhole model: J = diag(fx, fy)/Z @ A, A (2x3) maps embodiment axes to image axes.

    calibration = {"fx": .., "fy": .., "depth": Z (same length unit as actions),
                   "axes": [[1,0,0],[0,1,0]]  # default: OpenCV camera frame (x right, y down)}
    Valid only for small motions of a tool at approximately constant depth Z.
    """
    A = np.asarray(calibration.get("axes", [[1, 0, 0], [0, 1, 0]]), dtype=float)
    if A.shape != (2, 3):
        raise ValueError("calibration.axes must be 2x3")
    Z = float(calibration["depth"])
    if Z <= 0:
        raise ValueError("calibration.depth must be positive")
    return np.diag([float(calibration["fx"]), float(calibration["fy"])]) @ A / Z


# ----------------------------------------------------------------------
# main entry point
# ----------------------------------------------------------------------
def _unavailable(reason: str, **kw) -> dict:
    return {"available": False, "reason": reason, **kw}


def compute_arc(
    actions: ActionSequence | None,
    gt_masks: MaskSet | None,
    pred_masks: MaskSet | None,
    cfg: ARCConfig | None = None,
    calibration: dict | None = None,
    arm_track_map: dict | None = None,
) -> tuple[dict, ResponseModel | None, list[Track], list[Track]]:
    """Compute ARC for one sample. Returns (result, response_model, gt_tracks, pred_tracks)."""
    cfg = cfg or ARCConfig()
    if actions is None:
        return _unavailable("no action sequence supplied"), None, [], []
    if gt_masks is None:
        return _unavailable("no ground-truth instrument masks (ARC needs GT to fit/verify the response map)"), None, [], []
    if pred_masks is None:
        return _unavailable("no predicted-video instrument masks"), None, [], []
    if not actions.has_physical():
        return _unavailable("actions are normalized and no normalization statistics are available"), None, [], []
    arms = actions.translational_arms()
    if not arms:
        return _unavailable(f"embodiment {actions.embodiment} has no Cartesian translation channels"), None, [], []
    if any(actions.spec.pose_group_for_arm(a).kind == "joints_relative" for a in arms):  # type: ignore[union-attr]
        return _unavailable("joint-space actions: no image-space translation model"), None, [], []

    lag = actions.action_lag if cfg.action_lag is None else cfg.action_lag
    N = actions.n
    try:
        du = {a: actions.incremental_translation(a) for a in arms}
    except ActionValidationError as e:
        return _unavailable(str(e)), None, [], []
    chunk_ids = np.arange(N) // actions.chunk_size

    g_tr = [t for t in track(observe(gt_masks, cfg.min_area_px), cfg.max_jump_px, use_ids=gt_masks.consistent_ids) if t.present.sum() >= 3]
    p_tr = [t for t in track(observe(pred_masks, cfg.min_area_px), cfg.max_jump_px, use_ids=pred_masks.consistent_ids) if t.present.sum() >= 2]
    if not g_tr:
        return _unavailable("no instrument tracks in ground truth"), None, g_tr, p_tr

    # ---- arm -> GT track assignment -------------------------------------------------
    gt_dx = [track_transitions(t, N, lag, cfg.max_area_change) for t in g_tr]
    mode = "calibrated" if calibration else "gt-fitted"
    assignment: dict[str, int] = {}
    if arm_track_map:
        idx = {t.track_id: i for i, t in enumerate(g_tr)}
        for a, tid in arm_track_map.items():
            if a in du and int(tid) in idx:
                assignment[a] = idx[int(tid)]
        assign_method = "provided"
    else:
        # choose the injective arm->track assignment maximising total in-sample R^2
        r2 = np.full((len(arms), len(g_tr)), -np.inf)
        for i, a in enumerate(arms):
            for j, dx in enumerate(gt_dx):
                if calibration:
                    pred = du[a] @ calibrated_map(calibration).T
                else:
                    J, _n = fit_response_map(du[a], dx, cfg.ridge)
                    if J is None:
                        continue
                    pred = du[a] @ J.T
                v = _r2_uncentred(dx, pred)
                if v is not None:
                    r2[i, j] = v
        best, best_score = None, -np.inf
        # bound the search: consider the 6 most persistent GT tracks
        cand = sorted(range(len(g_tr)), key=lambda j: -int(g_tr[j].present.sum()))[:6]
        k = min(len(arms), len(cand))
        for arm_sub in itertools.combinations(range(len(arms)), k):
            for perm in itertools.permutations(cand, k):
                s = sum(max(r2[i, j], -1.0) for i, j in zip(arm_sub, perm))
                if s > best_score:
                    best, best_score = list(zip(arm_sub, perm)), s
        for i, j in best or []:
            if np.isfinite(r2[i, j]):
                assignment[arms[i]] = j
        assign_method = "max-r2"

    pairs = {gi: pj for gi, pj, _ in match_tracks(g_tr, p_tr)}
    model = ResponseModel(mode=mode, lag=lag)
    per_arm: dict[str, dict] = {}
    for a in arms:
        if a not in assignment:
            per_arm[a] = _unavailable("no GT instrument track associated with this arm")
            continue
        gi = assignment[a]
        dx_gt = gt_dx[gi]
        if calibration:
            J = calibrated_map(calibration)
            xh_gt, crossfit = du[a] @ J.T, False
        else:
            J, _n_fit = fit_response_map(du[a], dx_gt, cfg.ridge)
            if J is None:
                per_arm[a] = _unavailable("too few tracked GT transitions to fit the response map")
                continue
            xh_gt, crossfit = crossfit_predictions(du[a], dx_gt, chunk_ids, cfg.ridge)
        xh_full = du[a] @ J.T
        r2_gt = _r2_uncentred(dx_gt, xh_gt)
        n_valid_gt = int((np.isfinite(dx_gt).all(1) & np.isfinite(xh_gt).all(1)).sum())
        med_exp = float(np.median(np.linalg.norm(xh_full, axis=1)))
        sig = g_tr[gi].sigma[np.isfinite(g_tr[gi].sigma)]
        snr = med_exp / (np.sqrt(2) * float(np.median(sig))) if sig.size and np.median(sig) > 1e-9 else None
        gate = {
            "r2_gt_crossfit" if crossfit else "r2_gt_insample": r2_gt,
            "n_valid_gt": n_valid_gt,
            "median_expected_px": med_exp,
            "motion_snr": snr,
            "crossfit": crossfit,
        }
        reasons = []
        if n_valid_gt < cfg.min_transitions:
            reasons.append(f"only {n_valid_gt} valid GT transitions (< {cfg.min_transitions})")
        if r2_gt is None or r2_gt < cfg.min_r2:
            reasons.append(f"GT response map not identifiable (R^2={r2_gt if r2_gt is None else round(r2_gt, 3)} < {cfg.min_r2})")
        if med_exp < cfg.min_expected_px:
            reasons.append(f"commanded motion too small (median {med_exp:.2f}px < {cfg.min_expected_px}px)")
        gt_stats = response_stats(dx_gt, xh_gt, cfg.direction_tau_px)
        entry = {
            "gt_track_id": g_tr[gi].track_id,
            "J": J.tolist(),
            "gate": gate,
            "gt": gt_stats,
            "assignment": assign_method,
        }
        if reasons:
            per_arm[a] = {**_unavailable("; ".join(reasons)), **entry}
            continue
        model.J[a] = J
        model.gt_track[a] = gi
        if gi not in pairs:
            per_arm[a] = {**_unavailable("instrument for this arm not found/tracked in the predicted video"), **entry, "pred": {"coverage": 0.0}}
            continue
        pt = p_tr[pairs[gi]]
        dx_pr = track_transitions(pt, N, lag, cfg.max_area_change)
        st = response_stats(dx_pr, xh_full, cfg.direction_tau_px)
        lo, hi = block_bootstrap_arc(dx_pr, xh_full, chunk_ids, cfg.n_boot, cfg.seed)
        lag_curve = {}
        for L in range(-cfg.max_lag, cfg.max_lag + 1):
            lag_curve[L] = response_stats(track_transitions(pt, N, lag + L, cfg.max_area_change), xh_full, cfg.direction_tau_px)["arc"]
        lag_curve_gt = {}
        for L in range(-cfg.max_lag, cfg.max_lag + 1):
            lag_curve_gt[L] = response_stats(track_transitions(g_tr[gi], N, lag + L, cfg.max_area_change), xh_full, cfg.direction_tau_px)["arc"]
        finite = {k: v for k, v in lag_curve.items() if v is not None}
        best_lag = max(finite, key=finite.get) if finite else None
        finite_gt = {k: v for k, v in lag_curve_gt.items() if v is not None}
        per_arm[a] = {
            "available": True,
            **entry,
            "pred_track_id": pt.track_id,
            "pred": {**st, "arc_ci95": [lo, hi]},
            "lag_curve_pred": {str(k): v for k, v in lag_curve.items()},
            "lag_curve_gt_insample": {str(k): v for k, v in lag_curve_gt.items()},
            "best_lag_pred": best_lag,
            "best_lag_gt": max(finite_gt, key=finite_gt.get) if finite_gt else None,
            "per_step": {
                "expected_px": [[float(x), float(y)] for x, y in xh_full],
                "observed_pred_px": [[None, None] if not np.isfinite(v[0]) else [float(v[0]), float(v[1])] for v in dx_pr],
                "observed_gt_px": [[None, None] if not np.isfinite(v[0]) else [float(v[0]), float(v[1])] for v in dx_gt],
                "commanded_du": du[a].tolist(),
            },
        }

    avail = {a: r for a, r in per_arm.items() if r.get("available")}
    if not avail:
        reasons = "; ".join(f"{a}: {r.get('reason')}" for a, r in per_arm.items())
        return _unavailable(f"ARC unavailable for all arms ({reasons})", per_arm=per_arm, mode=mode), None, g_tr, p_tr

    # energy-weighted aggregate over arms (equivalent to pooling all transitions)
    sdd = see = sde = 0.0
    for r in avail.values():
        xh = np.asarray(r["per_step"]["expected_px"], float)
        ob = np.array([[np.nan, np.nan] if v[0] is None else v for v in r["per_step"]["observed_pred_px"]], float)
        m = np.isfinite(ob).all(1)
        sdd += float(np.sum(ob[m] ** 2))
        see += float(np.sum(xh[m] ** 2))
        sde += float(np.sum(ob[m] * xh[m]))
    arc_pooled = sde / np.sqrt(sdd * see) if sdd > 1e-12 and see > 1e-12 else (0.0 if see > 1e-12 else None)
    gt_vals = [r["gt"]["arc"] for r in avail.values() if r["gt"]["arc"] is not None]
    result = {
        "available": True,
        "mode": mode,
        "lag": lag,
        "arc": None if arc_pooled is None else float(arc_pooled),
        "gain": float(sde / see) if see > 1e-12 else None,
        "arc_trimmed": (
            float(np.mean([r["pred"]["arc_trimmed"] for r in avail.values() if r["pred"].get("arc_trimmed") is not None]))
            if any(r["pred"].get("arc_trimmed") is not None for r in avail.values())
            else None
        ),
        "arc_gt_reference": float(np.mean(gt_vals)) if gt_vals else None,
        "arms_available": sorted(avail),
        "arms_unavailable": {a: r.get("reason") for a, r in per_arm.items() if not r.get("available")},
        "per_arm": per_arm,
        "config": asdict(cfg),
        "coordinate_note": "image-space response; commanded translation in embodiment frame, mapped by J",
    }
    return result, model, g_tr, p_tr
