import json

import numpy as np
import pytest

from surgos.embodiments import MAX_ACTION_DIM, get_embodiment
from surgos.io.actions import ROT6D_IDENTITY, ActionSequence, ActionValidationError, NormalizationStats, load_actions, validate_actions
from surgos.io.video import VideoError, align_pair, read_video, split_side_by_side, write_video


# ---------------------------------------------------------------- video
def test_npy_roundtrip_exact(tmp_path):
    v = np.random.default_rng(0).integers(0, 255, (5, 8, 10, 3), dtype=np.uint8)
    write_video(tmp_path / "v.npy", v)
    assert np.array_equal(read_video(tmp_path / "v.npy"), v)


def test_mp4_roundtrip_frame_count_and_shape_odd_dims(tmp_path):
    yy, xx = np.mgrid[0:21, 0:33]
    v = np.stack([np.stack([(xx * 6 + t * 3) % 256, yy * 10, np.full_like(xx, 120)], -1) for t in range(13)]).astype(np.uint8)
    write_video(tmp_path / "v.mp4", v, fps=10)
    r = read_video(tmp_path / "v.mp4")
    assert r.shape[0] == 13  # no dropped/duplicated frames
    assert r.shape[1:3] == (22, 34)  # padded to even, never resized
    assert np.abs(r[:, :21, :33].astype(int) - v.astype(int)).mean() < 4  # high-quality lossy (4:2:0 chroma)


def test_read_video_cache(tmp_path):
    v = np.zeros((3, 8, 8, 3), np.uint8)
    write_video(tmp_path / "v.mp4", v)
    a = read_video(tmp_path / "v.mp4", cache_dir=tmp_path / "c")
    assert list((tmp_path / "c").glob("*.npy"))
    b = read_video(tmp_path / "v.mp4", cache_dir=tmp_path / "c")
    assert np.array_equal(a, b)


def test_float_and_channel_first_inputs(tmp_path):
    v = np.linspace(-1, 1, 2 * 3 * 4 * 4).reshape(2, 3, 4, 4).astype(np.float32)  # (T,C,H,W) in [-1,1]
    np.save(tmp_path / "f.npy", v)
    r = read_video(tmp_path / "f.npy")
    assert r.shape == (2, 4, 4, 3) and r.dtype == np.uint8 and r.min() == 0 and r.max() == 255


def test_frame_directory(tmp_path):
    import imageio.v3 as iio

    for i in range(3):
        iio.imwrite(tmp_path / f"{i:03d}.png", np.full((6, 6, 3), i * 10, np.uint8))
    r = read_video(tmp_path)
    assert r.shape == (3, 6, 6, 3) and r[2, 0, 0, 0] == 20


def test_missing_and_bad_videos(tmp_path):
    with pytest.raises(VideoError):
        read_video(tmp_path / "nope.mp4")
    np.save(tmp_path / "bad.npy", np.zeros((4, 4)))
    with pytest.raises(VideoError):
        read_video(tmp_path / "bad.npy")
    (tmp_path / "x.txt").write_text("x")
    with pytest.raises(VideoError):
        read_video(tmp_path / "x.txt")


def test_align_pair():
    a, b = np.zeros((10, 4, 4, 3), np.uint8), np.zeros((8, 4, 4, 3), np.uint8)
    ga, gb, info = align_pair(a, b)
    assert len(ga) == len(gb) == 8 and info["truncated"]
    with pytest.raises(VideoError):
        align_pair(a, b, allow_truncate=False)
    with pytest.raises(VideoError):
        align_pair(a, np.zeros((10, 4, 5, 3), np.uint8))


def test_split_side_by_side():
    gt, pr = np.zeros((3, 4, 6, 3), np.uint8), np.full((3, 4, 6, 3), 9, np.uint8)
    g, p = split_side_by_side(np.concatenate([gt, pr], axis=2))
    assert np.array_equal(g, gt) and np.array_equal(p, pr)
    with pytest.raises(VideoError):
        split_side_by_side(np.zeros((1, 2, 5, 3), np.uint8))


# ---------------------------------------------------------------- actions
SPEC = get_embodiment("jhu_dvrk_mono")


def _stats():
    payload = {f"action.{g.name}": {"mean": list(np.arange(g.size) * 0.1), "std": list(np.ones(g.size) * 2.0)} for g in SPEC.groups}
    payload["action.psm1_gripper"]["std"] = [0.0]  # degenerate std -> identity
    return NormalizationStats.from_cosmos_stats(payload, SPEC)


def test_native_width_is_padded_and_wrong_width_rejected():
    s = ActionSequence(np.ones((12, 20)), "jhu_dvrk_mono", "physical")
    assert s.values.shape == (12, MAX_ACTION_DIM) and np.all(s.values[:, 20:] == 0)
    with pytest.raises(ActionValidationError):
        ActionSequence(np.ones((12, 19)), "jhu_dvrk_mono", "physical")
    with pytest.raises(ActionValidationError):
        ActionSequence(np.ones((12, 45)), "jhu_dvrk_mono", "physical")
    with pytest.raises(ActionValidationError):
        ActionSequence(np.ones(12), "jhu_dvrk_mono", "physical")


def test_normalization_roundtrip_including_zero_std():
    st = _stats()
    x = np.random.default_rng(0).normal(size=(24, MAX_ACTION_DIM))
    x[:, 20:] = 0
    assert np.allclose(st.denormalize(st.normalize(x)), x)
    g = SPEC.group("psm1_gripper")
    assert np.allclose(st.normalize(x)[:, g.start], x[:, g.start])  # std==0 -> identity


def test_stats_nested_form_and_size_mismatch():
    nested = {"action": {g.name: {"mean": [0.0] * g.size, "std": [1.0] * g.size} for g in SPEC.groups}}
    st = NormalizationStats.from_cosmos_stats(nested, SPEC)
    assert st.covered[:20].all() and not st.covered[20:].any()
    bad = {"action.psm1_pose": {"mean": [0.0] * 7, "std": [1.0] * 7}}  # 7D quat stats vs 9D layout
    with pytest.raises(ActionValidationError):
        NormalizationStats.from_cosmos_stats(bad, SPEC)


def test_physical_requires_stats():
    s = ActionSequence(np.zeros((12, 44)), "jhu_dvrk_mono", "normalized")
    assert not s.has_physical()
    with pytest.raises(ActionValidationError):
        s.physical()


def test_incremental_translation_resets_each_chunk():
    phys = np.zeros((24, 44))
    g = SPEC.group("psm1_pose")
    for k in range(24):
        phys[k, g.start] = (k % 12 + 1) * 0.5  # cumulative within chunk: 0.5, 1.0, ...
        phys[k, g.start + 3 : g.end] = ROT6D_IDENTITY
    s = ActionSequence(phys, "jhu_dvrk_mono", "physical")
    du = s.incremental_translation("psm1")
    assert np.allclose(du[:, 0], 0.5)  # constant per-step motion, including at chunk 2 start


def test_incremental_translation_delta_embodiment():
    phys = np.zeros((12, 6))
    phys[:, 0] = 0.3
    s = ActionSequence(phys, "moon", "physical")
    assert np.allclose(s.incremental_translation("right")[:, 0], 0.3)


def test_validation_errors_and_warnings():
    v = np.zeros((12, 44))
    v[3, 30] = 1.0  # padding dim (native 20)
    v[2, 0] = np.nan
    rep = validate_actions(ActionSequence(v, "jhu_dvrk_mono", "physical"), n_video_frames=13)
    assert not rep.ok and any("non-finite" in e for e in rep.errors) and any("padding" in e for e in rep.errors)
    ok = np.zeros((12, 44))
    for g in SPEC.groups:
        if g.kind == "pose_rel_xyz_rot6d":
            ok[:, g.start + 3 : g.end] = ROT6D_IDENTITY
    rep = validate_actions(ActionSequence(ok, "jhu_dvrk_mono", "physical"), n_video_frames=13)
    assert rep.ok and not rep.warnings
    rep = validate_actions(ActionSequence(ok, "jhu_dvrk_mono", "physical"), n_video_frames=40)
    assert not rep.ok  # > 1 chunk mismatch
    rep = validate_actions(ActionSequence(ok, "jhu_dvrk_mono", "physical"), n_video_frames=11)
    assert rep.ok and rep.warnings
    bad_rot = ok.copy()
    bad_rot[:, 3:9] = 3.0
    assert any("rot6d" in w for w in validate_actions(ActionSequence(bad_rot, "jhu_dvrk_mono", "physical")).warnings)
    rep = validate_actions(ActionSequence(np.zeros((12, 44)), "jhu_dvrk_mono", "normalized"))
    assert any("no normalization statistics" in w for w in rep.warnings)


def test_load_actions_formats(tmp_path):
    a = np.arange(12 * 44, dtype=float).reshape(12, 44)
    np.save(tmp_path / "a.npy", a)
    np.savez(tmp_path / "a.npz", actions=a)
    (tmp_path / "a.json").write_text(json.dumps({"actions": a.tolist()}))
    np.savetxt(tmp_path / "a.csv", a, delimiter=",")
    for ext in ("npy", "npz", "json", "csv"):
        assert np.allclose(load_actions(tmp_path / f"a.{ext}"), a)
    with pytest.raises(ActionValidationError):
        load_actions(tmp_path / "a.xyz")


def test_unknown_embodiment():
    with pytest.raises(KeyError):
        ActionSequence(np.zeros((12, 44)), "not_a_robot", "physical")


def test_concurrent_decode_with_cache(tmp_path):
    """Regression: parallel requests decoding the same video must not collide on the cache temp file."""
    from concurrent.futures import ThreadPoolExecutor

    v = np.random.default_rng(0).integers(0, 255, (13, 32, 48, 3), dtype=np.uint8)
    write_video(tmp_path / "v.mp4", v)
    with ThreadPoolExecutor(8) as ex:
        outs = list(ex.map(lambda _: read_video(tmp_path / "v.mp4", cache_dir=tmp_path / "c"), range(16)))
    assert all(np.array_equal(o, outs[0]) for o in outs)
    assert not list((tmp_path / "c").glob("*.tmp.npy"))
