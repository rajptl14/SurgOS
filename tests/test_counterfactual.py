import numpy as np
import pytest

from surgos.counterfactual import (
    InvalidPerturbation,
    PerturbationSpec,
    SensitivityThresholds,
    apply_perturbation,
    check_validity,
    classify,
    dose_response,
    sensitivity_analysis,
)
from surgos.embodiments import get_embodiment
from surgos.io.actions import ROT6D_IDENTITY, ActionSequence, NormalizationStats
from surgos.metrics.arc import compute_arc
from surgos.segmentation import MaskSet
from surgos.synthetic import models as sm
from surgos.synthetic import renderer as R

SPEC = get_embodiment(R.EMBODIMENT)


def _seq(stats=True):
    tr = R.sample_trajectory(5, 37, "retraction")
    phys = R.actions_from_trajectory(tr)
    st = NormalizationStats(np.full(44, 0.001), np.full(44, 0.004), np.ones(44, bool)) if stats else None
    vals = st.normalize(phys) if st else phys
    return ActionSequence(vals, R.EMBODIMENT, "normalized" if st else "physical", st), tr


def test_validity_rules():
    seq, _ = _seq()
    assert check_validity(PerturbationSpec("scale", alpha=2), seq)[0]
    ok, why = check_validity(PerturbationSpec("time_reverse"), seq)
    assert not ok and "chunk-relative" in why
    no_stats = ActionSequence(seq.values, seq.embodiment, "normalized", None)
    assert not check_validity(PerturbationSpec("zero_motion"), no_stats)[0]
    assert check_validity(PerturbationSpec("noise", sigma=0.5), no_stats)[0]  # defined in z units
    assert not check_validity(PerturbationSpec("swap_arms", swap=("a", "zz")), seq)[0]
    cmr = ActionSequence(np.zeros((12, 44)), "cmr_versius", "physical")
    assert check_validity(PerturbationSpec("swap_arms", swap=("left", "right")), cmr)[0]
    moon = ActionSequence(np.zeros((12, 6)), "moon", "physical")
    assert check_validity(PerturbationSpec("time_reverse"), moon)[0]
    with pytest.raises(InvalidPerturbation):
        apply_perturbation(PerturbationSpec("time_reverse"), seq)


def test_scale_and_reverse_act_on_physical_translation_only():
    seq, _ = _seq()
    p0 = seq.physical()
    s2 = apply_perturbation(PerturbationSpec("scale", alpha=2.0), seq)
    rv = apply_perturbation(PerturbationSpec("reverse_direction"), seq)
    g = SPEC.group("arm_a_pose")
    assert s2.space == "normalized"
    assert np.allclose(s2.physical()[:, g.start : g.start + 3], 2 * p0[:, g.start : g.start + 3])
    assert np.allclose(s2.physical()[:, g.start + 3 : g.end], p0[:, g.start + 3 : g.end])  # rotation untouched
    assert np.allclose(rv.physical()[:, g.start : g.start + 3], -p0[:, g.start : g.start + 3])
    assert np.all(s2.values[:, 20:] == seq.values[:, 20:])  # padding preserved


def test_zero_motion_is_physical_zero_not_normalized_zero():
    seq, _ = _seq()
    z = apply_perturbation(PerturbationSpec("zero_motion"), seq)
    phys = z.physical()
    g = SPEC.group("arm_b_pose")
    assert np.allclose(phys[:, g.start : g.start + 3], 0)
    assert np.allclose(phys[:, g.start + 3 : g.end], ROT6D_IDENTITY)
    assert not np.allclose(z.values[:, g.start : g.start + 3], 0)  # normalized(0) != 0 when mean != 0
    gg = SPEC.group("arm_b_gripper")
    for c0 in (0, 12, 24):
        assert np.allclose(phys[c0 : c0 + 12, gg.start], phys[c0, gg.start])


def test_swap_and_axis_offset():
    seq, _ = _seq()
    sw = apply_perturbation(PerturbationSpec("swap_arms", swap=("a", "b")), seq).physical()
    p = seq.physical()
    ga, gb = SPEC.group("arm_a_pose"), SPEC.group("arm_b_pose")
    assert np.allclose(sw[:, ga.start : ga.end], p[:, gb.start : gb.end])
    off = apply_perturbation(PerturbationSpec("axis_offset", axis=[0.001, 0, 0], arms=["a"]), seq)
    du = off.incremental_translation("a") - seq.incremental_translation("a")
    assert np.allclose(du[:, 0], 0.001) and np.allclose(du[:, 1:], 0)
    assert np.allclose(off.incremental_translation("b"), seq.incremental_translation("b"))


def test_noise_is_seeded_and_in_z_units():
    seq, _ = _seq()
    a = apply_perturbation(PerturbationSpec("noise", sigma=0.5, seed=1), seq)
    b = apply_perturbation(PerturbationSpec("noise", sigma=0.5, seed=1), seq)
    assert np.array_equal(a.values, b.values)
    d = (a.values - seq.values)[:, 0:3]
    assert 0.3 < d.std() < 0.7


def _run(model):
    seq, tr = _seq()
    scene = sm.Scene(11, "retraction", {a: tr.tips[a][0] for a in R.ARMS}, {a: float(tr.grip[a][0]) for a in R.ARMS})
    _gt, gl = R.render(R.tissue_background(11, "retraction"), tr)
    spec = PerturbationSpec("scale", alpha=0.0)
    cf = apply_perturbation(spec, seq)
    base_v, base_m, cf_v, cf_m = {}, {}, {}, {}
    for s in (0, 1, 2):
        v, lab = sm.predict(model, scene, seq.physical(), s)
        base_v[s], base_m[s] = v, MaskSet(lab.astype(np.int32), "oracle", True, True)
        v, lab = sm.predict(model, scene, cf.physical(), s, perturbation_key=spec.cf_id)
        cf_v[s], cf_m[s] = v, MaskSet(lab.astype(np.int32), "oracle", True, True)
    _, rm, gtr, _ = compute_arc(seq, MaskSet(gl.astype(np.int32), "oracle", True, True), base_m[0])
    return sensitivity_analysis(spec, base_v, cf_v, base_m, cf_m, rm, seq, cf, gtr)


def test_faithful_model_is_responsive_coherent():
    r = _run("faithful")
    assert r.separability > 1.5 and r.carc["available"] and r.carc["carc"] > 0.8 and r.locality > 1.5
    assert r.verdict == "responsive-coherent"


def test_action_blind_model_is_insensitive():
    r = _run("action_blind")
    assert r.separability == pytest.approx(1.0, abs=0.05) and r.verdict == "insensitive"


def test_unstable_model_change_is_not_coherent_or_local():
    r = _run("unstable")
    f = _run("faithful")
    assert r.separability > 1.5
    # change spread over the background: lower locality and much larger divergence than the faithful model
    assert r.locality < 0.75 * f.locality
    assert r.between_same_seed > 2 * f.between_same_seed
    # instruments still follow actions here, so cARC may be high; the locality term exposes instability
    assert r.verdict in ("responsive-coherent", "responsive-partial", "responsive-unlocalized")


def test_identical_videos_without_seeds_are_indeterminate():
    v = {0: np.zeros((13, 8, 8, 3), np.uint8)}
    r = sensitivity_analysis(PerturbationSpec("scale", alpha=2), v, v)
    assert r.separability is None and r.verdict == "indeterminate"


def test_classify_thresholds():
    th = SensitivityThresholds()
    assert classify(1.0, None, None, th, 0.1)[0] == "insensitive"
    assert classify(1.3, None, None, th, 0.1)[0] == "weakly-sensitive"
    assert classify(2.0, 0.9, 2.0, th, 0.1)[0] == "responsive-coherent"
    assert classify(2.0, 0.0, 2.0, th, 0.1)[0] == "responsive-incoherent"
    assert classify(2.0, None, 1.0, th, 0.1)[0] == "responsive-unlocalized"


def test_dose_response_monotone():
    class R_:
        def __init__(self, a, d):
            self.perturbation = {"kind": "scale", "alpha": a}
            self.between_same_seed = d
            self.carc = {"available": False}

    res = dose_response([R_(1.5, 0.02), R_(2.0, 0.04), R_(0.0, 0.05), R_(0.5, 0.02)])
    assert res["available"] and res["spearman_rho"] > 0.6
    assert not dose_response([R_(2.0, 0.1)])["available"]
