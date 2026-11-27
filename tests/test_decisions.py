"""Decision-reliability study: NVIDIA ranking cannot abstain; the SurgOS paired test controls false alarms."""

import numpy as np

from surgos.baseline.decisions import decision_reliability
from surgos.baseline.upstream import load_upstream_metrics


def _rows(effect, n_ep=8, clips=2, seed=0):
    rng = np.random.default_rng(seed)
    a, b = [], []
    for e in range(n_ep):
        base = rng.normal(0.25, 0.04)
        for c in range(clips):
            u = f"ep{e}-c{c}"
            noise = rng.normal(0, 0.01)
            a.append({"unit": u, "episode_key": f"d/{e}", "dataset": "d", "fds_mean_l1": base + noise})
            b.append({"unit": u, "episode_key": f"d/{e}", "dataset": "d", "fds_mean_l1": base + noise - effect + rng.normal(0, 0.005)})
    return a, b


def test_real_effect_detected_and_null_controlled():
    um = load_upstream_metrics()
    a, b = _rows(effect=0.05)
    r = decision_reliability(a, b, {"fds_mean_l1": False}, um, n_null=400)["metrics"]["fds_mean_l1"]
    assert r["full_data_winner"] == "b"
    k8 = r["by_k"][8]
    assert k8["real"]["surgos_paired"]["correct"] == 1.0
    assert k8["null_false_alarm_rate"]["nvidia_rank"] == 1.0  # ranking always names a winner
    assert k8["null_false_alarm_rate"]["surgos_paired"] < 0.15
    assert r["by_k"][5]["real"]["surgos_paired"]["abstain"] == 1.0  # exact test needs >= 6 episodes


def test_no_effect_rarely_declared():
    um = load_upstream_metrics()
    a, b = _rows(effect=0.0, seed=3)
    r = decision_reliability(a, b, {"fds_mean_l1": False}, um, n_null=200)["metrics"]["fds_mean_l1"]
    assert r["by_k"][8]["real"]["surgos_paired"]["abstain"] == 1.0 or r["full_data_decisions"]["surgos_paired"] is None
