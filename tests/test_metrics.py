import numpy as np
import pytest
from conftest import moving_disk_video

from surgos.baseline.upstream import load_upstream_metrics
from surgos.metrics.fidelity import PSNR_CAP_DB, compute_fidelity, horizon_crossing, per_frame_l1, per_frame_psnr, per_frame_ssim, theil_sen_trend
from surgos.metrics.tools import GATCConfig, TCDConfig, compute_gatc, compute_tcd, tcd_frame
from surgos.metrics.tracking import match_tracks, observe, track, trajectory_analysis
from surgos.segmentation import HeuristicColorSegmenter, MaskSet, SegmentationUnavailable, load_masks, save_masks


# ---------------------------------------------------------------- fidelity: exact known values
def test_l1_known_value_and_conditioning_frame_excluded():
    gt = np.zeros((4, 5, 5, 3), np.uint8)
    pred = gt.copy()
    pred[0] = 255  # conditioning frame differences must be ignored
    pred[1:] = 51  # 51/127.5 = 0.4 on [-1,1] scale
    l1 = per_frame_l1(gt, pred)
    assert l1.shape == (3,) and np.allclose(l1, 0.4)


def test_ssim_psnr_identity_and_known_psnr():
    rng = np.random.default_rng(0)
    gt = rng.integers(0, 255, (3, 16, 16, 3), dtype=np.uint8)
    assert np.allclose(per_frame_ssim(gt, gt), 1.0)
    assert np.all(per_frame_psnr(gt, gt) == PSNR_CAP_DB)
    pred = gt.astype(int)
    pred[1:] = np.clip(pred[1:] + 10, 0, 255)
    pred = pred.astype(np.uint8)
    diff = (pred[1].astype(float) - gt[1]) ** 2
    expected = 10 * np.log10(255**2 / diff.mean())
    assert per_frame_psnr(gt, pred)[0] == pytest.approx(expected)


def test_trend_and_horizon_crossing():
    y = np.linspace(0.1, 0.5, 30) + np.random.default_rng(0).normal(0, 0.005, 30)
    tr = theil_sen_trend(y)
    assert tr.increasing and tr.slope == pytest.approx(0.4 / 29, rel=0.15)
    assert not theil_sen_trend(np.full(30, 0.2)).increasing
    assert horizon_crossing(np.array([0.1, 0.4, 0.1, 0.4, 0.4, 0.4]), 0.3, sustain=3) == 3
    assert horizon_crossing(np.array([0.1, 0.2]), 0.3) is None


def test_compute_fidelity_shapes():
    gt = np.random.default_rng(0).integers(0, 255, (37, 16, 16, 3), dtype=np.uint8)
    r = compute_fidelity(gt, gt)
    # 36 generated frames populate early + mid only (as upstream: late phase is N/A)
    assert r["num_frames"] == 36 and r["fds_mean_l1"] == 0.0 and r["per_chunk_l1"]["mid_c2c3"] == 0.0 and r["per_chunk_l1"]["late_c4c6"] is None
    r = compute_fidelity(np.concatenate([gt, gt]), np.concatenate([gt, gt]))
    assert r["per_chunk_l1"]["late_c4c6"] == 0.0


# ---------------------------------------------------------------- parity with UPSTREAM code
@pytest.fixture(scope="module")
def um():
    return load_upstream_metrics()


def _random_case(seed, T=26, H=40, W=56):
    rng = np.random.default_rng(seed)
    path = np.stack([np.linspace(15, 40, T) + rng.normal(0, 1, T), np.linspace(12, 28, T)], 1)
    gt, gl = moving_disk_video(T, H, W, path, radius=6, bg_seed=seed)
    pred, pl = moving_disk_video(T, H, W, path + rng.normal(0, 1.5, path.shape), radius=6, bg_seed=seed, noise=6, seed=seed)
    pl[T // 2 : T // 2 + 3] = 0  # predicted instrument vanishes for 3 frames
    return gt, pred, MaskSet(gl.astype(np.int32), "test", True), MaskSet(pl.astype(np.int32), "test", True)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_fds_parity_with_upstream(um, seed):
    gt, pred, _, _ = _random_case(seed)
    up = um.module.compute_frame_decay(gt, pred)
    ours = compute_fidelity(gt, pred)
    assert ours["fds_mean_l1"] == up["mean_l1"]
    assert ours["mean_ssim"] == up["mean_ssim"]
    assert ours["l1_slope"] == up["l1_slope"]
    assert ours["fds_std_l1"] == up["std_l1"]
    for k, v in up["per_chunk"].items():
        a, b = ours["per_chunk_l1"][k], v["l1"]
        assert (a is None and np.isnan(b)) or a == pytest.approx(b, abs=1e-12)


@pytest.mark.parametrize("seed,grad,k", [(0, False, 3), (1, True, 2), (2, False, 1)])
def test_gatc_parity_with_upstream(um, seed, grad, k):
    gt, pred, mg, _ = _random_case(seed)
    masks = [mg.unified(i) for i in range(1, mg.T)]
    up = um.module.compute_gatc(gt[1:], pred[1:], masks, um.module.GATCConfig(k_translation_px=k, use_gradient_mag=grad))
    ours = compute_gatc(gt[1:], pred[1:], masks, GATCConfig(k_translation_px=k, use_gradient_mag=grad))
    assert ours["score"] == pytest.approx(up["score"], abs=1e-9)
    assert ours["coverage"] == pytest.approx(up["coverage"])
    for c, v in up["per_chunk"].items():
        assert (ours["per_chunk"][c] is None and np.isnan(v)) or ours["per_chunk"][c] == pytest.approx(v, abs=1e-9)


@pytest.mark.parametrize("mode", ["half_diag", "diag", "custom"])
def test_tcd_parity_with_upstream(um, mode):
    gt, _pred, mg, mp = _random_case(4)
    gi = [mg.instances(i) for i in range(1, mg.T)]
    pi = [mp.instances(i) for i in range(1, mp.T)]
    up = um.module.compute_tcd(gi, pi, gt.shape[1], gt.shape[2], um.module.TCDConfig(D_miss_mode=mode, D_miss_custom=33.0))
    ours = compute_tcd(gi, pi, gt.shape[1], gt.shape[2], TCDConfig(D_miss_mode=mode, D_miss_custom=33.0))
    assert ours["score"] == pytest.approx(up["score"], abs=1e-9) and ours["coverage"] == pytest.approx(up["coverage"])


def test_tcd_frame_edge_cases():
    assert np.isnan(tcd_frame(np.zeros((0, 2)), np.zeros((1, 2)), 10.0))
    assert tcd_frame(np.zeros((2, 2)), np.zeros((0, 2)), 10.0) == 10.0
    # 2 GT, 1 gen: matched distance 3 + one miss of 10 -> 13/2
    assert tcd_frame(np.array([[0, 0], [100, 100]], float), np.array([[3, 0]], float), 10.0) == pytest.approx(6.5)


def test_gatc_unavailable_without_tool_pixels():
    v = np.zeros((5, 20, 20, 3), np.uint8)
    r = compute_gatc(v, v, [np.zeros((20, 20), np.uint8)] * 5)
    assert not r["available"] and r["score"] is None and r["coverage"] == 0.0


# ---------------------------------------------------------------- segmentation & tracking
def test_mask_save_load_provenance(tmp_path):
    ms = MaskSet(np.random.default_rng(0).integers(0, 3, (4, 8, 8)), "annotator:x", True, True)
    save_masks(tmp_path / "m.npz", ms)
    r = load_masks(tmp_path / "m.npz")
    assert np.array_equal(r.labels, ms.labels) and r.source == "annotator:x" and r.consistent_ids
    with pytest.raises(SegmentationUnavailable):
        load_masks(tmp_path / "missing.npz")


def test_heuristic_segmenter_refuses_by_default():
    with pytest.raises(SegmentationUnavailable):
        HeuristicColorSegmenter()
    seg = HeuristicColorSegmenter(allow_heuristic=True)
    path = np.stack([np.linspace(20, 60, 10), np.full(10, 30.0)], 1)
    v, lab = moving_disk_video(10, 60, 80, path, radius=8)
    ms = seg.segment(v)
    assert not ms.validated and ms.source == "heuristic-color"
    iou = ((ms.labels > 0) & (lab > 0)).sum() / ((ms.labels > 0) | (lab > 0)).sum()
    assert iou > 0.8


def test_tracking_continuity_gating_and_matching():
    T = 20
    path = np.stack([np.linspace(10, 50, T), np.full(T, 30.0)], 1)
    path_jump = path.copy()
    path_jump[10:] += np.array([30, 0])  # teleport 30px > gate
    _, l1 = moving_disk_video(T, 60, 100, path, radius=6)
    _, l2 = moving_disk_video(T, 60, 100, path_jump, radius=6)
    t1 = track(observe(MaskSet(l1.astype(np.int32), "t", True), 20), max_jump_px=15)
    t2 = track(observe(MaskSet(l2.astype(np.int32), "t", True), 20), max_jump_px=15)
    assert len(t1) == 1 and t1[0].present.all()
    assert len(t2) == 2  # fragmented at the teleport
    # boundary sensitivity is 0 for a symmetric disk (documented limitation of the proxy) ...
    assert np.nanmax(t1[0].sigma) == pytest.approx(0.0, abs=1e-9)
    # ... and positive for an asymmetric (L-shaped) mask
    L = np.zeros((1, 40, 40), np.int32)
    L[0, 5:30, 5:10] = 1
    L[0, 25:30, 5:35] = 1
    assert observe(MaskSet(L, "t", True), 10)[0][0].sigma_px > 0
    m = match_tracks(t1, t2)
    assert len(m) == 1 and m[0][2] < 1.0


def test_trajectory_analysis_presence_and_drift():
    T = 20
    path = np.stack([np.linspace(10, 50, T), np.full(T, 30.0)], 1)
    _, lg = moving_disk_video(T, 60, 100, path, radius=6)
    pp = path + np.array([4.0, 0.0])
    pp[8:11] = np.nan  # vanishes
    _, lp = moving_disk_video(T, 60, 100, pp, radius=6)
    r = trajectory_analysis(MaskSet(lg.astype(np.int32), "t", True, True), MaskSet(lp.astype(np.int32), "t", True, True), min_area_px=20)
    assert r["presence"]["recall"] == pytest.approx(17 / 20)
    assert r["mean_drift_px"] == pytest.approx(4.0, abs=0.6)
    assert r["coordinate_frame"].startswith("image pixels")
