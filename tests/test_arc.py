"""ARC correctness on controlled geometry: a disk whose centroid IS the projected instrument tip."""

import numpy as np
import pytest
from conftest import moving_disk_video

from surgos.io.actions import ActionSequence, NormalizationStats
from surgos.metrics.arc import ARCConfig, calibrated_map, compute_arc, fit_response_map, response_stats
from surgos.segmentation import MaskSet
from surgos.synthetic import renderer as R

T = 37


def _traj(seed=3, scale=1.0):
    tr = R.sample_trajectory(seed, T, "retraction")
    tr.tips["a"] = tr.tips["a"][0] + (tr.tips["a"] - tr.tips["a"][0]) * scale
    tr.tips["b"] = np.repeat(tr.tips["b"][:1], T, axis=0)  # arm b static
    return tr


def _case(pred_px_fn, seed=3):
    tr = _traj(seed)
    phys = R.actions_from_trajectory(tr)
    px = R.project(tr.tips["a"])
    _, lg = moving_disk_video(T, R.H, R.W, px, radius=7)
    _, lp = moving_disk_video(T, R.H, R.W, pred_px_fn(px), radius=7)
    seq = ActionSequence(phys, R.EMBODIMENT, "physical")
    return seq, MaskSet(lg.astype(np.int32), "oracle", True, True), MaskSet(lp.astype(np.int32), "oracle", True, True), px


def test_faithful_prediction_scores_near_one_and_static_arm_unavailable():
    seq, mg, mp, _ = _case(lambda p: p)
    r, model, _, _ = compute_arc(seq, mg, mp, ARCConfig())
    assert r["available"] and r["arc"] > 0.97 and r["gain"] == pytest.approx(1.0, abs=0.08)
    assert r["arms_available"] == ["a"]
    assert "too small" in r["arms_unavailable"]["b"] or "no GT instrument track" in r["arms_unavailable"]["b"]
    assert r["per_arm"]["a"]["gate"]["crossfit"] is True and r["arc_gt_reference"] > 0.95
    assert "a" in model.J


def test_reversed_motion_scores_near_minus_one():
    seq, mg, mp, _ = _case(lambda p: 2 * p[0] - p)
    r, _, _, _ = compute_arc(seq, mg, mp)
    assert r["arc"] < -0.95 and r["gain"] < -0.8


def test_static_prediction_scores_zero_gain():
    seq, mg, mp, _ = _case(lambda p: np.repeat(p[:1], len(p), 0))
    r, _, _, _ = compute_arc(seq, mg, mp)
    assert r["arc"] == pytest.approx(0.0, abs=0.05) and abs(r["gain"]) < 0.05


def test_half_motion_gain():
    seq, mg, mp, _ = _case(lambda p: p[0] + 0.5 * (p - p[0]))
    r, _, _, _ = compute_arc(seq, mg, mp)
    assert r["arc"] > 0.9 and r["gain"] == pytest.approx(0.5, abs=0.08)


def test_lag_detection():
    def delayed(p):
        q = np.empty_like(p)
        q[2:] = p[:-2]
        q[:2] = p[0]
        return q

    seq, mg, mp, _ = _case(delayed)
    r, _, _, _ = compute_arc(seq, mg, mp, ARCConfig(max_lag=3))
    assert r["per_arm"]["a"]["best_lag_pred"] == 2
    assert r["per_arm"]["a"]["best_lag_gt"] == 0


def test_calibrated_map_matches_fit():
    seq, mg, mp, px = _case(lambda p: p)
    tr = _traj()
    J_cal = calibrated_map({"fx": R.F_PX, "fy": R.F_PX, "depth": float(tr.tips["a"][:, 2].mean())})
    du = seq.incremental_translation("a")
    dx = np.diff(px, axis=0)
    J_fit, _ = fit_response_map(du, dx)
    assert np.allclose(J_fit[:, :2], J_cal[:, :2], atol=0.02 * J_cal[0, 0])
    r, _, _, _ = compute_arc(seq, mg, mp, calibration={"fx": R.F_PX, "fy": R.F_PX, "depth": float(tr.tips["a"][:, 2].mean())})
    assert r["mode"] == "calibrated" and r["arc"] > 0.95


def test_unavailable_reasons():
    seq, mg, mp, _ = _case(lambda p: p)
    assert "no action" in compute_arc(None, mg, mp)[0]["reason"]
    assert "ground-truth" in compute_arc(seq, None, mp)[0]["reason"]
    assert "predicted" in compute_arc(seq, mg, None)[0]["reason"]
    normed = ActionSequence(seq.values, seq.embodiment, "normalized", None)
    assert "normalization statistics" in compute_arc(normed, mg, mp)[0]["reason"]
    joints = ActionSequence(np.zeros((36, 12)), "ustc_torin", "physical")
    assert not compute_arc(joints, mg, mp)[0]["available"]


def test_normalized_with_stats_equals_physical():
    seq, mg, mp, _ = _case(lambda p: p)
    rng = np.random.default_rng(0)
    st = NormalizationStats(rng.normal(0, 0.01, 44), rng.uniform(0.5, 2, 44), np.ones(44, bool))
    normed = ActionSequence(st.normalize(seq.values), seq.embodiment, "normalized", st)
    a = compute_arc(seq, mg, mp)[0]["arc"]
    b = compute_arc(normed, mg, mp)[0]["arc"]
    assert a == pytest.approx(b, abs=1e-9)


def test_response_stats_trimmed_ignores_single_outlier():
    rng = np.random.default_rng(0)
    xh = rng.normal(0, 2, (36, 2))
    dx = xh + rng.normal(0, 0.1, xh.shape)
    dx[10] += np.array([40.0, 0.0])
    st = response_stats(dx, xh)
    assert st["arc"] < 0.6 and st["arc_trimmed"] > 0.98 and st["n_trimmed"] >= 1
