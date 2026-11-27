import pytest

from surgos.review.agreement import agreement_report, cohen_kappa, krippendorff_alpha_nominal, review_effort, wilson
from surgos.review.store import Store
from surgos.review.study import analyze_study, balanced_assignment


def test_cohen_kappa_known_values():
    assert cohen_kappa(["y", "y", "n", "n"], ["y", "y", "n", "n"]) == 1.0
    # classic example: po = 0.7, pe = 0.5 -> kappa 0.4
    a = ["y"] * 5 + ["n"] * 5
    b = ["y"] * 3 + ["n"] * 2 + ["n"] * 4 + ["y"]
    assert cohen_kappa(a, b) == pytest.approx(0.4)


def test_krippendorff_alpha():
    perfect = {f"u{i}": {"r1": v, "r2": v, "r3": v} for i, v in enumerate("aabbab")}
    assert krippendorff_alpha_nominal(perfect) == pytest.approx(1.0)
    # Two coders, values chosen so alpha = 1 - (n-1) * Do_count / De_count is checkable by hand:
    units = {"1": {"A": "a", "B": "a"}, "2": {"A": "a", "B": "b"}, "3": {"A": "b", "B": "b"}, "4": {"A": "b", "B": "b"}}
    # coincidences: aa=2, ab=1, ba=1, bb=4; n=8, n_a=3, n_b=5; Do=2, De=2*3*5/7 -> alpha = 1 - 2/(30/7) = 1 - 14/30
    assert krippendorff_alpha_nominal(units) == pytest.approx(1 - 14 / 30)


def test_wilson():
    lo, hi = wilson(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-3) and hi == pytest.approx(0.9433, abs=1e-3)
    assert wilson(0, 0) == (None, None)


def test_store_reviews_latest_and_validation(tmp_path):
    st = Store(tmp_path / "db.sqlite")
    st.add_review("r", "d1", "alice", "confirm", time_spent_ms=1000)
    st.add_review("r", "d1", "alice", "reject", time_spent_ms=500)  # changed mind
    st.add_review("r", "d1", "bob", "reject")
    with pytest.raises(ValueError):
        st.add_review("r", "d1", "bob", "maybe")
    with pytest.raises(ValueError):
        st.add_review("r", "d1", " ", "confirm")
    with pytest.raises(ValueError):
        st.add_manual_event("r", "s", "alice", "x", 5, 2)
    latest = st.latest_reviews("r")
    assert {(x["reviewer"], x["verdict"]) for x in latest} == {("alice", "reject"), ("bob", "reject")}
    assert len(st.review_history("r")) == 3
    rep = agreement_report(latest, {"d1": {"category": "trajectory_jump"}})
    assert rep["human_verified_precision"]["trajectory_jump"]["rejected"] == 1
    eff = review_effort(latest, [])
    assert eff["n_verdicts_timed"] == 1


def test_balanced_assignment_counterbalances():
    samples = [{"run_id": "r", "sample_id": f"s{i}", "model": "m"} for i in range(10)]
    a, bal = balanced_assignment(samples, ["r1", "r2", "r3", "r4"], seed=1)
    assert len(a) == 40 and bal["perfectly_counterbalanced"]
    for v in bal["sample_condition_counts"].values():
        assert v["baseline"] == v["surgos"] == 2
    for v in bal["reviewer_condition_counts"].values():
        assert v["baseline"] == v["surgos"] == 5
    with pytest.raises(ValueError):
        balanced_assignment(samples, ["r1"])
    with pytest.raises(ValueError):
        balanced_assignment(samples, ["r1", "r2"], tuning_ids={"s3"})


def test_analyze_study_end_to_end():
    samples = [{"run_id": "r", "sample_id": f"s{i}", "model": "m"} for i in range(6)]
    assign, _ = balanced_assignment(samples, ["r1", "r2"], seed=0)
    labels = {f"s{i}": [{"category": "x", "frame_start": 10, "frame_end": 12}] for i in range(6)}
    sessions, manual = [], []
    for a in assign:
        sessions.append({"reviewer": a["reviewer"], "sample_id": a["sample_id"], "active_ms": 30000 if a["condition"] == "baseline" else 10000})
        manual.append({"reviewer": a["reviewer"], "sample_id": a["sample_id"], "frame_start": 11, "frame_end": 11, "category": "x"})
    res = analyze_study(assign, sessions, [], manual, {}, labels)
    assert res["available"] and res["per_condition"]["baseline"]["median_active_ms"] == 30000
    assert res["paired_active_ms"]["mean_diff_b_minus_a"] == pytest.approx(-20000)
    assert res["per_condition"]["surgos"]["mean_recall"] == 1.0
