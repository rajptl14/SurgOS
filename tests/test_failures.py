import numpy as np
from conftest import moving_disk_video

from surgos.failures.detectors import (
    Detection,
    consolidate,
    counterfactual_failures,
    detect_detail_loss,
    detect_discontinuities,
    detect_fidelity_drops,
    detect_inconsistent_motion,
    detect_motion_freeze,
    detect_progressive_divergence,
    detect_tool_disappearance,
    detect_trajectory_jumps,
)
from surgos.failures.evaluation import evaluate_detections

T = 37


def _video(noise=2.0, seed=0):
    path = np.stack([np.linspace(20, 70, T), 30 + 5 * np.sin(np.linspace(0, 3, T))], 1)
    v, lab = moving_disk_video(T, 64, 96, path, radius=7, noise=noise, seed=seed)
    return v, lab


def test_discontinuity_localised_and_chunk_boundary_classified():
    gt, _ = _video(seed=1)
    pred, _ = _video(seed=2)
    pred[20] = np.roll(pred[20], 8, axis=1)
    d = detect_discontinuities("s", pred, gt)
    assert len(d) == 1 and d[0].category == "discontinuity" and d[0].frame_start <= 20 <= d[0].frame_end + 1
    pred2, _ = _video(seed=2)
    pred2[13:] = np.roll(pred2[13:], 8, axis=1)  # jump at the chunk 1 -> 2 boundary (frame 13)
    d2 = detect_discontinuities("s", pred2, gt)
    assert [x.category for x in d2] == ["chunk_boundary_discontinuity"] and d2[0].frame_start == 13


def test_no_detections_on_clean_prediction():
    gt, _ = _video(seed=1)
    pred, _ = _video(seed=2)
    assert detect_discontinuities("s", pred, gt) == []
    assert detect_motion_freeze("s", pred, gt) == []
    assert detect_detail_loss("s", pred, gt) == []


def test_fidelity_drop_and_progressive_divergence():
    l1 = np.full(36, 0.05) + np.random.default_rng(0).normal(0, 0.002, 36)
    l1[20:] += 0.2
    d = detect_fidelity_drops("s", l1, None)
    assert len(d) == 1 and d[0].frame_start == 21
    rising = np.linspace(0.05, 0.3, 36)
    p = detect_progressive_divergence("s", rising)
    assert len(p) == 1 and p[0].frame_end == 36
    assert detect_progressive_divergence("s", np.full(36, 0.1)) == []


def test_motion_freeze():
    gt, _ = _video(seed=1)
    pred, _ = _video(seed=2)
    pred[15:20] = pred[14]
    d = detect_motion_freeze("s", pred, gt)
    assert len(d) == 1 and d[0].frame_start == 15 and d[0].frame_end == 19


def test_detail_loss():
    import cv2

    gt, _ = _video(seed=1)
    pred, _ = _video(seed=2)
    for t in range(25, 29):
        pred[t] = cv2.GaussianBlur(pred[t], (0, 0), 3)
    d = detect_detail_loss("s", pred, gt)
    assert any(x.frame_start >= 24 and x.frame_end <= 29 for x in d)


def test_tool_disappearance_from_counts_and_from_gatc_presence():
    traj = {"available": True, "presence": {"per_frame_gt_count": [1] * 30, "per_frame_pred_count": [1] * 10 + [0] * 4 + [1] * 16}}
    d = detect_tool_disappearance("s", traj, None)
    assert len(d) == 1 and (d[0].frame_start, d[0].frame_end) == (10, 13)
    gatc = {"available": True, "presence_per_frame": [1.0] * 10 + [0.1, 0.1, 0.1] + [1.0] * 10}
    d = detect_tool_disappearance("s", None, gatc)
    assert len(d) == 1 and (d[0].frame_start, d[0].frame_end) == (11, 13)


def test_trajectory_jump_from_pairs_and_fragmentation():
    traj = {
        "available": True,
        "pairs": [{"gt_track": 1, "pred_track": 1, "jump_frames": [17]}],
        "pred_tracks": [{"track_id": 1, "xy": [[10.0, 10.0]] * 10 + [[None, None]] * 10}, {"track_id": 2, "xy": [[None, None]] * 10 + [[80.0, 10.0]] * 10}],
    }
    d = detect_trajectory_jumps("s", traj)
    cats = sorted((x.detector, x.frame_start) for x in d)
    assert ("track_fragmentation", 10) in cats and ("track_speed_robust_z", 17) in cats


def test_inconsistent_motion_requires_gt_agreement():
    N = 24
    xh = np.tile([[2.0, 0.0]], (N, 1))
    ob = xh.copy()
    ob[8:14] *= -1
    arc = {
        "available": True,
        "lag": 0,
        "per_arm": {"a": {"available": True, "per_step": {"expected_px": xh.tolist(), "observed_pred_px": ob.tolist(), "observed_gt_px": xh.tolist()}}},
    }
    d = detect_inconsistent_motion("s", arc)
    assert len(d) == 1 and d[0].frame_start <= 10 and d[0].frame_end >= 13
    # if GT itself disagrees with the response model locally, do not blame the prediction
    arc["per_arm"]["a"]["per_step"]["observed_gt_px"] = ob.tolist()
    assert detect_inconsistent_motion("s", arc) == []


def test_consolidation_merges_close_same_category():
    a = Detection("s", "trajectory_jump", 10, 10, 1.0, "x")
    b = Detection("s", "trajectory_jump", 13, 13, 2.0, "x")
    c = Detection("s", "trajectory_jump", 30, 30, 1.0, "x")
    d = Detection("s", "discontinuity", 11, 11, 1.0, "y")
    out = consolidate([a, b, c, d], gap=3)
    jumps = sorted((x.frame_start, x.frame_end, x.score) for x in out if x.category == "trajectory_jump")
    assert jumps == [(10, 13, 2.0), (30, 30, 1.0)] and len(out) == 3


def test_counterfactual_failures_only_new_events():
    base, _ = _video(seed=2)
    cf = base.copy()
    cf[18] = np.roll(cf[18], 9, axis=1)
    d = counterfactual_failures("s", "scale_2", base, cf)
    assert d and all(x.category == "perturbation_failure" and x.context == "counterfactual:scale_2" for x in d)
    assert counterfactual_failures("s", "scale_2", base, base.copy()) == []


def test_detection_ids_are_deterministic():
    assert Detection("s", "c", 1, 2, 1, "d").detection_id == Detection("s", "c", 1, 2, 5, "d").detection_id


def test_event_evaluation_counts():
    labels = {
        "s1": {
            "events": [
                {"category": "trajectory_jump", "acceptable": ["discontinuity"], "frame_start": 10, "frame_end": 12},
                {"category": "tool_disappearance", "frame_start": 20, "frame_end": 24},
            ]
        },
        "s2": {"events": [], "systematic": {"progressive_divergence": True}},
        "s3": {"events": [], "systematic": {"progressive_divergence": False}},
    }
    dets = {
        "s1": [
            {"category": "trajectory_jump", "frame_start": 11, "frame_end": 11},
            {"category": "trajectory_jump", "frame_start": 12, "frame_end": 12},
            {"category": "discontinuity", "frame_start": 13, "frame_end": 13},
            {"category": "tool_disappearance", "frame_start": 30, "frame_end": 31},
        ],
        "s2": [{"category": "progressive_divergence", "frame_start": 5, "frame_end": 36}],
        "s3": [{"category": "progressive_divergence", "frame_start": 5, "frame_end": 36}],
    }
    r = evaluate_detections(dets, labels, tolerance=2)
    pc = r["per_category"]
    assert (pc["trajectory_jump"]["true_detections"], pc["trajectory_jump"]["n_detections"], pc["trajectory_jump"]["recall"]) == (1, 2, 1.0)
    assert pc["discontinuity"]["precision"] == 1.0 and pc["discontinuity"]["recall"] is None
    assert pc["tool_disappearance"]["precision"] == 0.0 and pc["tool_disappearance"]["recall"] == 0.0
    # s2 is excluded from event-level scoring (systematic) but s3's detection is an event-level false positive
    assert pc["progressive_divergence"]["n_detections"] == 1 and pc["progressive_divergence"]["precision"] == 0.0
    sl = r["sample_level_systematic"]["progressive_divergence"]
    assert (sl["tp"], sl["fp"], sl["sensitivity"], sl["specificity"]) == (1, 1, 1.0, 0.0)
