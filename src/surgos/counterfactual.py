"""Counterfactual action perturbations and sensitivity analysis (SurgOS).

Perturbations operate on the PHYSICAL action representation whenever direction or magnitude
semantics matter, then are mapped back to the model-facing (normalized) space. This matters
because the Cosmos action MLP consumes mean-std normalized values: the normalized vector 0 is
the dataset-mean command, NOT zero motion. A "zero-motion" baseline is only constructible when
normalization statistics are available.

Every perturbation declares validity for a given embodiment/action space; invalid requests
raise :class:`InvalidPerturbation` rather than producing a meaningless input.

Sensitivity measures (docs/METRICS.md §Counterfactual):

* D(A, B)            per-frame mean |A_t - B_t| on [-1, 1] scale (same scale as FDS L1)
* within             mean cross-seed D among replicates of the ORIGINAL action sequence (noise floor)
* between_cross      mean cross-seed D between perturbed and original predictions
* separability  CS = between_cross / within      (> 1: effect exceeds stochastic variability)
* locality      LR = (share of |V1 - V0| energy inside instrument regions) / (area share)
* differential ARC   cARC: ARC between observed differential motion (V1 − V0 tracks) and the
                     expected differential motion J (du1 − du0), with J fitted on GT (metrics.arc)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

import numpy as np

from surgos.io.actions import ROT6D_IDENTITY, ActionSequence
from surgos.metrics.arc import ResponseModel, response_stats, track_transitions
from surgos.metrics.tools import dilate_mask
from surgos.metrics.tracking import match_tracks, observe, track
from surgos.segmentation import MaskSet

PerturbationKind = Literal["identity", "scale", "reverse_direction", "time_reverse", "zero_motion", "swap_arms", "noise", "axis_offset", "substitute"]


class InvalidPerturbation(ValueError):
    pass


@dataclass
class PerturbationSpec:
    kind: PerturbationKind
    alpha: float = 1.0  # scale factor
    sigma: float = 0.0  # noise std in normalized (z) units
    arms: list[str] | None = None  # None = all translational arms
    axis: list[float] | None = None  # axis_offset: per-step physical offset (3,)
    swap: tuple[str, str] | None = None
    seed: int = 0
    include_rotation: bool = False  # scale/zero rotation too (zero_motion always resets rotation)
    label: str | None = None

    @property
    def cf_id(self) -> str:
        if self.label:
            return self.label
        k = self.kind
        if k == "scale":
            return f"scale_{self.alpha:g}"
        if k == "noise":
            return f"noise_{self.sigma:g}_s{self.seed}"
        if k == "axis_offset":
            return "offset_" + "_".join(f"{v:g}" for v in (self.axis or []))
        if k == "swap_arms" and self.swap:
            return f"swap_{self.swap[0]}_{self.swap[1]}"
        return k

    def to_dict(self) -> dict:
        d = asdict(self)
        d["cf_id"] = self.cf_id
        return d

    @classmethod
    def from_dict(cls, d: dict) -> PerturbationSpec:
        d = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        if d.get("swap") is not None:
            d["swap"] = tuple(d["swap"])
        return cls(**d)


def check_validity(spec: PerturbationSpec, seq: ActionSequence) -> tuple[bool, str]:
    es = seq.spec
    arms = spec.arms or seq.translational_arms()
    groups = [es.pose_group_for_arm(a) for a in arms]
    if spec.kind == "identity":
        return True, "ok"
    if spec.kind in ("scale", "reverse_direction", "zero_motion", "axis_offset", "time_reverse"):
        if not seq.has_physical():
            return False, "requires physical actions (normalization statistics unavailable)"
        if not arms or any(g is None for g in groups):
            return False, f"arms {arms} lack translational channels in {es.tag}"
        if any(g.kind == "joints_relative" for g in groups):  # type: ignore[union-attr]
            return False, "joint-space actions: Cartesian perturbation is undefined"
    if spec.kind == "time_reverse" and any(g.kind != "delta_xyz" for g in groups):  # type: ignore[union-attr]
        return False, (
            "time_reverse is only meaningful for per-step delta actions; chunk-relative cumulative poses "
            "would start each chunk with a discontinuous jump (use reverse_direction instead)"
        )
    if spec.kind == "axis_offset" and (spec.axis is None or len(spec.axis) != 3):
        return False, "axis_offset requires axis=[dx, dy, dz] (physical units per step)"
    if spec.kind == "swap_arms":
        if not spec.swap or len(spec.swap) != 2:
            return False, "swap_arms requires swap=(arm_a, arm_b)"
        a, b = spec.swap
        ga = [g for g in es.groups if g.arm == a]
        gb = [g for g in es.groups if g.arm == b]
        if not ga or [(g.kind, g.size) for g in ga] != [(g.kind, g.size) for g in gb]:
            return False, f"arms {a!r} and {b!r} do not have identical channel layouts"
    if spec.kind == "scale" and not np.isfinite(spec.alpha):
        return False, "alpha must be finite"
    if spec.kind == "noise" and spec.sigma < 0:
        return False, "sigma must be >= 0"
    return True, "ok"


def apply_perturbation(spec: PerturbationSpec, seq: ActionSequence, substitute: np.ndarray | None = None) -> ActionSequence:
    ok, why = check_validity(spec, seq)
    if not ok:
        raise InvalidPerturbation(f"{spec.cf_id} invalid for {seq.embodiment}: {why}")
    es = seq.spec
    arms = spec.arms or seq.translational_arms()
    cs = seq.chunk_size

    if spec.kind == "identity":
        return ActionSequence(seq.values.copy(), seq.embodiment, seq.space, seq.stats, cs, seq.action_lag)

    if spec.kind == "substitute":
        if substitute is None:
            raise InvalidPerturbation("substitute requires an alternative action array")
        sub = np.asarray(substitute, float)[: seq.n]
        if sub.shape != seq.values.shape:
            raise InvalidPerturbation(f"substitute shape {sub.shape} != {seq.values.shape}")
        return ActionSequence(sub.copy(), seq.embodiment, seq.space, seq.stats, cs, seq.action_lag)

    if spec.kind == "noise":
        rng = np.random.default_rng(spec.seed)
        z = seq.values.copy() if seq.space == "normalized" else seq.stats.normalize(seq.values) if seq.stats else seq.values.copy()
        for a in arms:
            g = es.pose_group_for_arm(a)
            if g is not None:
                sl = g.translation_slice
                z[:, sl] += rng.normal(0.0, spec.sigma, size=z[:, sl].shape)
        if seq.space == "normalized":
            return ActionSequence(z, seq.embodiment, "normalized", seq.stats, cs, seq.action_lag)
        return ActionSequence(seq.stats.denormalize(z) if seq.stats else z, seq.embodiment, "physical", seq.stats, cs, seq.action_lag)

    if spec.kind == "swap_arms":
        a, b = spec.swap  # type: ignore[misc]
        v = seq.values.copy()
        ga = [g for g in es.groups if g.arm == a]
        gb = [g for g in es.groups if g.arm == b]
        if seq.space == "normalized" and seq.stats is not None:
            phys = seq.physical()
            for x, y in zip(ga, gb):
                phys[:, x.start : x.end], phys[:, y.start : y.end] = phys[:, y.start : y.end].copy(), phys[:, x.start : x.end].copy()
            return seq.with_physical(phys)
        for x, y in zip(ga, gb):
            v[:, x.start : x.end], v[:, y.start : y.end] = v[:, y.start : y.end].copy(), v[:, x.start : x.end].copy()
        return ActionSequence(v, seq.embodiment, seq.space, seq.stats, cs, seq.action_lag)

    phys = seq.physical()
    for a in arms:
        g = es.pose_group_for_arm(a)
        tsl, rsl = g.translation_slice, g.rotation_slice  # type: ignore[union-attr]
        if spec.kind == "scale":
            phys[:, tsl] *= spec.alpha
            if spec.include_rotation and rsl is not None:
                raise InvalidPerturbation("rotation scaling in rot6d requires axis-angle conversion; not supported")
        elif spec.kind == "reverse_direction":
            phys[:, tsl] *= -1.0
        elif spec.kind == "time_reverse":
            for c0 in range(0, seq.n, cs):
                phys[c0 : c0 + cs, tsl] = phys[c0 : c0 + cs, tsl][::-1].copy()
        elif spec.kind == "zero_motion":
            phys[:, tsl] = 0.0
            if rsl is not None:
                phys[:, rsl] = ROT6D_IDENTITY
            for gg in es.groups:  # hold this arm's gripper at its chunk-start value
                if gg.arm == a and gg.kind == "gripper":
                    for c0 in range(0, seq.n, cs):
                        phys[c0 : c0 + cs, gg.start : gg.end] = phys[c0, gg.start : gg.end]
        elif spec.kind == "axis_offset":
            off = np.asarray(spec.axis, float)
            if g.kind == "delta_xyz":  # type: ignore[union-attr]
                phys[:, tsl] += off
            else:  # cumulative within each chunk
                for k in range(seq.n):
                    phys[k, tsl] += off * (k % cs + 1)
    return seq.with_physical(phys)


# ----------------------------------------------------------------------
# sensitivity analysis
# ----------------------------------------------------------------------
def divergence_curve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    T = min(len(a), len(b))
    fa = a[:T].astype(np.float32) / 127.5 - 1.0
    fb = b[:T].astype(np.float32) / 127.5 - 1.0
    return np.array([float(np.mean(np.abs(fa[t] - fb[t]))) for t in range(1, T)])


def _mean_pairwise(videos_a: dict, videos_b: dict | None = None, same_seed: bool = False) -> tuple[float | None, list]:
    vals, curves = [], []
    if videos_b is None:
        keys = sorted(videos_a)
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                c = divergence_curve(videos_a[keys[i]], videos_a[keys[j]])
                vals.append(c.mean())
                curves.append(c)
    else:
        for sa, va in videos_a.items():
            for sb, vb in videos_b.items():
                if same_seed != (sa == sb):
                    continue
                c = divergence_curve(va, vb)
                vals.append(c.mean())
                curves.append(c)
    return (float(np.mean(vals)) if vals else None), curves


def locality_ratio(v0: np.ndarray, v1: np.ndarray, m0: MaskSet | None, m1: MaskSet | None, dilate_px: int = 10) -> float | None:
    if m0 is None and m1 is None:
        return None
    T = min(len(v0), len(v1))
    inside = total = area_in = area_tot = 0.0
    for t in range(1, T):
        diff = np.abs(v1[t].astype(np.float32) - v0[t].astype(np.float32)).mean(axis=2)
        reg = np.zeros(diff.shape, bool)
        for m in (m0, m1):
            if m is not None and t < m.T:
                reg |= m.labels[t] > 0
        reg = dilate_mask(reg, dilate_px)
        inside += float(diff[reg].sum())
        total += float(diff.sum())
        area_in += float(reg.sum())
        area_tot += float(reg.size)
    if total <= 1e-9 or area_in <= 0:
        return None
    return (inside / total) / (area_in / area_tot)


def differential_arc(
    model: ResponseModel | None,
    base_actions: ActionSequence,
    cf_actions: ActionSequence,
    gt_tracks: list,
    base_masks: MaskSet | None,
    cf_masks: MaskSet | None,
    tau_px: float = 0.5,
    min_area_px: int = 50,
) -> dict:
    if model is None or not model.J:
        return {"available": False, "reason": "no identifiable GT response model (see ARC)"}
    if base_masks is None or cf_masks is None:
        return {"available": False, "reason": "instrument masks for original and counterfactual predictions required"}
    if not (base_actions.has_physical() and cf_actions.has_physical()):
        return {"available": False, "reason": "physical actions unavailable"}
    b_tr = [t for t in track(observe(base_masks, min_area_px), use_ids=base_masks.consistent_ids) if t.present.sum() >= 2]
    c_tr = [t for t in track(observe(cf_masks, min_area_px), use_ids=cf_masks.consistent_ids) if t.present.sum() >= 2]
    gt_to_base = {g: p for g, p, _ in match_tracks(gt_tracks, b_tr)}
    base_to_cf = {g: p for g, p, _ in match_tracks(b_tr, c_tr)}
    N, lag = base_actions.n, model.lag
    per_arm, sdd, see, sde = {}, 0.0, 0.0, 0.0
    for arm, J in model.J.items():
        gi = model.gt_track[arm]
        if gi not in gt_to_base or gt_to_base[gi] not in base_to_cf:
            per_arm[arm] = {"available": False, "reason": "instrument not tracked in both original and counterfactual"}
            continue
        bt, ct = b_tr[gt_to_base[gi]], c_tr[base_to_cf[gt_to_base[gi]]]
        d_obs = track_transitions(ct, N, lag) - track_transitions(bt, N, lag)
        d_exp = (cf_actions.incremental_translation(arm) - base_actions.incremental_translation(arm)) @ J.T
        st = response_stats(d_obs, d_exp, tau_px)
        per_arm[arm] = {"available": True, **st, "expected_change_px": float(np.nanmean(np.linalg.norm(d_exp, axis=1)))}
        m = np.isfinite(d_obs).all(1)
        sdd += float(np.sum(d_obs[m] ** 2))
        see += float(np.sum(d_exp[m] ** 2))
        sde += float(np.sum(d_obs[m] * d_exp[m]))
    if see <= 1e-12:
        # Expected differential motion is ~zero (e.g. identity / gripper-only perturbation):
        return {"available": False, "reason": "perturbation implies no differential instrument motion", "per_arm": per_arm}
    carc = sde / np.sqrt(sdd * see) if sdd > 1e-12 else 0.0
    return {"available": True, "carc": float(carc), "gain": float(sde / see), "per_arm": per_arm}


@dataclass
class SensitivityThresholds:
    separable: float = 1.5  # CS above which the action effect is considered distinguishable from seed noise
    insensitive: float = 1.2  # CS at or below which the model is considered insensitive
    coherent_carc: float = 0.5
    incoherent_carc: float = 0.2
    local: float = 1.2


@dataclass
class SensitivityResult:
    cf_id: str
    perturbation: dict
    within: float | None
    between_same_seed: float | None
    between_cross: float | None
    separability: float | None
    locality: float | None
    carc: dict
    verdict: str
    verdict_reason: str
    curve_same_seed: list = field(default_factory=list)
    notes: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def classify(cs: float | None, carc: float | None, loc: float | None, th: SensitivityThresholds, d_same: float | None) -> tuple[str, str]:
    if cs is None:
        return "indeterminate", "no seed replicates: stochastic noise floor unknown, separability not computable"
    if cs <= th.insensitive:
        return "insensitive", f"separability {cs:.2f} <= {th.insensitive}: change indistinguishable from seed variability"
    if cs < th.separable:
        return "weakly-sensitive", f"separability {cs:.2f} between {th.insensitive} and {th.separable}"
    if carc is None:
        if loc is not None and loc < th.local:
            return "responsive-unlocalized", f"separable (CS={cs:.2f}) but change not concentrated at instruments (LR={loc:.2f})"
        return "responsive-unverified", f"separable (CS={cs:.2f}); motion coherence not measurable (no cARC)"
    if carc >= th.coherent_carc:
        return "responsive-coherent", f"separable (CS={cs:.2f}) and instruments move as commanded (cARC={carc:.2f})"
    if carc <= th.incoherent_carc:
        return "responsive-incoherent", f"separable (CS={cs:.2f}) but motion not aligned with command (cARC={carc:.2f})"
    return "responsive-partial", f"separable (CS={cs:.2f}), partial motion coherence (cARC={carc:.2f})"


def sensitivity_analysis(
    spec: PerturbationSpec,
    base_videos: dict[int, np.ndarray],
    cf_videos: dict[int, np.ndarray],
    base_masks: dict[int, MaskSet] | None = None,
    cf_masks: dict[int, MaskSet] | None = None,
    model: ResponseModel | None = None,
    base_actions: ActionSequence | None = None,
    cf_actions: ActionSequence | None = None,
    gt_tracks: list | None = None,
    thresholds: SensitivityThresholds | None = None,
) -> SensitivityResult:
    th = thresholds or SensitivityThresholds()
    notes = []
    within_b, _ = _mean_pairwise(base_videos) if len(base_videos) >= 2 else (None, [])
    within_c, _ = _mean_pairwise(cf_videos) if len(cf_videos) >= 2 else (None, [])
    ws = [w for w in (within_b, within_c) if w is not None]
    within = float(np.mean(ws)) if ws else None
    same, same_curves = _mean_pairwise(base_videos, cf_videos, same_seed=True)
    cross, _ = _mean_pairwise(base_videos, cf_videos, same_seed=False)
    if cross is None and same is not None:
        notes.append("no cross-seed pairs: separability uses same-seed divergence (optimistic)")
    num = cross if cross is not None else same
    sep = (num / within) if (num is not None and within is not None and within > 1e-9) else None
    if within is not None and within <= 1e-9:
        notes.append("seed replicates are identical (deterministic sampler); separability undefined")
    shared = sorted(set(base_videos) & set(cf_videos))
    loc = None
    if shared and base_masks and cf_masks:
        s = shared[0]
        loc = locality_ratio(base_videos[s], cf_videos[s], base_masks.get(s), cf_masks.get(s))
    carc = {"available": False, "reason": "not computed"}
    if shared and base_actions is not None and cf_actions is not None and base_masks and cf_masks:
        s = shared[0]
        carc = differential_arc(model, base_actions, cf_actions, gt_tracks or [], base_masks.get(s), cf_masks.get(s))
    v, why = classify(sep, carc.get("carc") if carc.get("available") else None, loc, th, same)
    return SensitivityResult(
        cf_id=spec.cf_id,
        perturbation=spec.to_dict(),
        within=within,
        between_same_seed=same,
        between_cross=cross,
        separability=sep,
        locality=loc,
        carc=carc,
        verdict=v,
        verdict_reason=why,
        curve_same_seed=np.mean(same_curves, axis=0).tolist() if same_curves else [],
        notes=notes,
    )


def dose_response(results: list[SensitivityResult]) -> dict:
    """Monotonicity of response vs perturbation magnitude across a family of ``scale`` perturbations."""
    from scipy.stats import spearmanr

    pts = [
        (abs(r.perturbation["alpha"] - 1.0), r.between_same_seed, r.carc.get("gain") if r.carc.get("available") else None)
        for r in results
        if r.perturbation["kind"] == "scale" and r.between_same_seed is not None
    ]
    if len(pts) < 3:
        return {"available": False, "reason": "need >= 3 scale perturbations"}
    x = np.array([p[0] for p in pts])
    y = np.array([p[1] for p in pts])
    if np.ptp(x) == 0:
        return {"available": False, "reason": "all perturbations have identical magnitude"}
    if np.ptp(y) == 0:
        return {"available": False, "reason": "response is constant across magnitudes (rank correlation undefined)"}
    rho, p = spearmanr(x, y)
    return {
        "available": True,
        "spearman_rho": float(rho),
        "p_value_descriptive": float(p),
        "points": [{"magnitude": float(a), "divergence": float(b), "differential_gain": g} for a, b, g in pts],
        "note": "descriptive per-episode association; not a population-level test",
    }
