import numpy as np
import pytest

from surgos.stats.compat import check_compatibility
from surgos.stats.inference import (
    cluster_bootstrap,
    cluster_means,
    composition_check,
    holm,
    paired_comparison,
    ranking_consistency,
    sign_flip_test,
    variance_components,
)


def test_cluster_means_average_seeds_within_episode():
    m, k, _ = cluster_means([1, 3, 10, np.nan], ["e1", "e1", "e2", "e2"])
    assert dict(zip(k, m)) == {"e1": 2.0, "e2": 10.0}


@pytest.mark.parametrize("method", ["percentile", "bca"])
def test_cluster_bootstrap_coverage_under_clustering(method):
    """Episodes with strongly correlated seeds: the cluster bootstrap should keep ~nominal coverage."""
    rng = np.random.default_rng(0)
    cover = 0
    sims = 150
    for s in range(sims):
        ep = rng.normal(0, 1, 15)
        vals = np.repeat(ep, 4) + rng.normal(0, 0.2, 60)
        cl = np.repeat(np.arange(15), 4)
        iv = cluster_bootstrap(vals, cl, n_boot=400, seed=s, method=method)
        cover += iv.lo <= 0.0 <= iv.hi
    assert cover / sims > 0.85


def test_naive_ci_would_be_too_narrow():
    """Documents the pseudoreplication problem the cluster bootstrap avoids."""
    rng = np.random.default_rng(1)
    ep = rng.normal(0, 1, 10)
    vals = np.repeat(ep, 6) + rng.normal(0, 0.05, 60)
    naive_hw = 1.96 * vals.std(ddof=1) / np.sqrt(vals.size)
    iv = cluster_bootstrap(vals, np.repeat(np.arange(10), 6), n_boot=1000, method="percentile")
    assert (iv.hi - iv.lo) / 2 > 1.8 * naive_hw


def test_small_n_has_no_interval():
    iv = cluster_bootstrap([1.0, 2.0], ["a", "b"])
    assert iv.estimate == 1.5 and iv.lo is None


def test_sign_flip_exact():
    assert sign_flip_test(np.ones(5)) == pytest.approx(2 / 32)
    assert sign_flip_test(np.array([1.0, -1.0, 1.0, -1.0])) == 1.0
    assert sign_flip_test(np.array([1.0])) is None


def test_paired_comparison_detects_shift_and_averages_seeds():
    rng = np.random.default_rng(2)
    a, b, cl = {}, {}, {}
    for e in range(12):
        base = rng.normal(0, 1)
        for s in range(3):
            u = f"e{e}|{s}"
            a[u] = base + rng.normal(0, 0.1)
            b[u] = base + 0.5 + rng.normal(0, 0.1)
            cl[u] = f"e{e}"
    r = paired_comparison(a, b, cl, higher_is_better=True)
    assert r["available"] and r["n_shared_clusters"] == 12
    assert r["diff_ci"]["lo"] > 0.3 and r["p_sign_flip"] < 0.01 and r["b_better_fraction"] == 1.0
    r2 = paired_comparison({"x": 1.0}, {"x": 2.0})
    assert not r2["available"]


def test_holm():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": None})
    assert adj["a"] == pytest.approx(0.03) and adj["c"] == pytest.approx(0.06) and adj["b"] == pytest.approx(0.06) and adj["d"] is None


def test_variance_components_icc():
    rng = np.random.default_rng(3)
    ep = rng.normal(0, 2, 200)
    vals = np.repeat(ep, 3) + rng.normal(0, 1, 600)
    r = variance_components(vals, np.repeat(np.arange(200), 3))
    assert r["icc1"] == pytest.approx(4 / 5, abs=0.08)


def test_composition_and_ranking_reversal_flag():
    c = composition_check([1, 1, 1, 10], ["A", "A", "A", "B"])
    assert c["micro_mean"] == pytest.approx(13 / 4) and c["macro_mean"] == pytest.approx(5.5)
    r = ranking_consistency({"m1": {"A": 1.0, "B": 5.0}, "m2": {"A": 2.0, "B": 4.0}}, higher_is_better=True)
    assert r["per_group_ranking"]["A"][0] == "m2" and r["per_group_ranking"]["B"][0] == "m1" and r["best_model_agreement"] == 0.5


def test_compatibility_checker():
    sig = {
        "metric_config_hash": "h",
        "episode_keys": ["a", "b", "c"],
        "resolutions": [(1, 2)],
        "preprocessing": "p",
        "horizons": [37],
        "segmentation_sources": ["x"],
        "seeds": [0],
        "datasets": ["d"],
    }
    ok = check_compatibility({"synthetic": False, "signature": sig}, {"synthetic": False, "signature": dict(sig)})
    assert ok["compatible"] and not ok["warnings"]
    bad = check_compatibility(
        {"synthetic": True, "signature": sig}, {"synthetic": False, "signature": {**sig, "metric_config_hash": "other", "episode_keys": ["z"]}}
    )
    assert not bad["compatible"] and len(bad["blocking"]) == 3
    warn = check_compatibility(
        {"synthetic": False, "signature": sig}, {"synthetic": False, "signature": {**sig, "segmentation_sources": ["y"], "horizons": [25]}}
    )
    assert warn["compatible"] and len(warn["warnings"]) == 2
