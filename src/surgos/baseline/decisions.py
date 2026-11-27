"""Decision reliability: does each workflow reach correct, non-spurious model-comparison verdicts?

Question: given two models evaluated on the same episodes, the researcher wants to know which is
better. We compare the decision rules each workflow supports, on REAL per-sample results:

* NVIDIA (as shipped): `aggregate_checkpoint_results` (executed unmodified) gives each checkpoint a mean
  and a `_ci95` that treats every (episode, clip/seed) row as independent; the report ranks checkpoints by
  mean. Two decision rules are evaluated:
    - ``nvidia_rank``: winner = lower/higher mean (the ranking the report prints; always declares a winner)
    - ``nvidia_ci``:   winner only if the two `_ci95` intervals do not overlap (a generous reading)
* SurgOS: per-episode paired difference (clips/seeds averaged within episode), exact two-sided sign-flip
  test; winner only if p < alpha.

Evaluation over every subset of k episodes (k = 3..K):
* real condition: the actual data; a decision is *correct* if it names the winner observed on all K
  episodes, *wrong* if it names the other model, otherwise *abstains*.
* null condition: within each episode, which model produced which result is swapped at random
  (exchangeability under "no difference"); any declared winner is a *false alarm*.

This is an empirical comparison on a small real dataset; the full-data winner is used as reference, so
"correct" means "agrees with the K-episode answer", not ground truth.
"""

from __future__ import annotations

import itertools
from collections import defaultdict

import numpy as np

from surgos.stats.inference import sign_flip_test


def _rows_for_nvidia(rows: list[dict], metric: str) -> list[dict]:
    # Build the episode dicts NVIDIA's aggregate_checkpoint_results expects (only the FDS block is used
    # for its l1 statistics; other metrics use the same _ci95 code path).
    out = []
    for r in rows:
        v = r[metric]
        out.append({"dataset_name": r["dataset"], "frame_decay": {"mean_l1": v, "mean_ssim": v, "l1_slope": 0.0, "per_chunk": {}}})
    return out


def _nvidia_decisions(um, a_rows, b_rows, higher_is_better: bool):
    m = um.module
    agg_a = m.aggregate_checkpoint_results(a_rows)
    agg_b = m.aggregate_checkpoint_results(b_rows)
    ma, mb = agg_a["l1_mean"], agg_b["l1_mean"]
    (la, ha), (lb, hb) = agg_a["l1_ci95"], agg_b["l1_ci95"]
    better_b = (mb > ma) if higher_is_better else (mb < ma)
    rank = "b" if better_b else ("a" if ma != mb else None)
    overlap = not (ha < lb or hb < la)
    ci = None if overlap else rank
    return rank, ci


def _surgos_decision(diffs: np.ndarray, higher_is_better: bool, alpha: float):
    p = sign_flip_test(diffs)
    if p is None or p >= alpha:
        return None, p
    better_b = diffs.mean() > 0 if higher_is_better else diffs.mean() < 0
    return ("b" if better_b else "a"), p


def decision_reliability(
    rows_a: list[dict], rows_b: list[dict], metrics: dict, um, alpha: float = 0.05, n_null: int = 200, seed: int = 0, k_min: int = 3
) -> dict:
    """rows_*: per-sample dicts with keys episode_key, dataset, unit (pairing key) and metric values."""
    rng = np.random.default_rng(seed)
    by_unit_a = {r["unit"]: r for r in rows_a}
    by_unit_b = {r["unit"]: r for r in rows_b}
    units = sorted(set(by_unit_a) & set(by_unit_b))
    episodes = sorted({by_unit_a[u]["episode_key"] for u in units})
    ep_units = defaultdict(list)
    for u in units:
        ep_units[by_unit_a[u]["episode_key"]].append(u)
    K = len(episodes)
    out = {"n_episodes": K, "n_paired_units": len(units), "alpha": alpha, "metrics": {}}
    for metric, hib in metrics.items():
        if any(by_unit_a[u].get(metric) is None or by_unit_b[u].get(metric) is None for u in units):
            continue

        def evaluate(eps, swap=None, metric=metric, hib=hib):
            ua = [u for e in eps for u in ep_units[e]]
            ra, rb = [], []
            for u in ua:
                x, y = by_unit_a[u], by_unit_b[u]
                if swap is not None and swap[x["episode_key"]]:
                    x, y = y, x
                ra.append({"dataset": x["dataset"], metric: x[metric], "episode_key": x["episode_key"]})
                rb.append({"dataset": y["dataset"], metric: y[metric], "episode_key": y["episode_key"]})
            rank, ci = _nvidia_decisions(um, _rows_for_nvidia(ra, metric), _rows_for_nvidia(rb, metric), hib)
            d = []
            for e in eps:
                va = np.mean([r[metric] for r in ra if r["episode_key"] == e])
                vb = np.mean([r[metric] for r in rb if r["episode_key"] == e])
                d.append(vb - va)
            sg, _ = _surgos_decision(np.array(d), hib, alpha)
            return {"nvidia_rank": rank, "nvidia_ci": ci, "surgos_paired": sg}

        full = evaluate(episodes)
        truth = full["surgos_paired"] or full["nvidia_rank"]
        res = {"full_data_winner": truth, "full_data_decisions": full, "by_k": {}}
        for k in range(k_min, K + 1):
            subsets = list(itertools.combinations(episodes, k))
            tally = {m: {"correct": 0, "wrong": 0, "abstain": 0} for m in ("nvidia_rank", "nvidia_ci", "surgos_paired")}
            false_alarm = {m: 0 for m in tally}
            n_null_total = 0
            for eps in subsets:
                dec = evaluate(eps)
                for m, v in dec.items():
                    tally[m]["abstain" if v is None else ("correct" if v == truth else "wrong")] += 1
                for _ in range(max(1, n_null // len(subsets))):
                    swap = {e: bool(rng.integers(0, 2)) for e in eps}
                    nd = evaluate(eps, swap)
                    n_null_total += 1
                    for m, v in nd.items():
                        false_alarm[m] += v is not None
            n = len(subsets)
            res["by_k"][k] = {
                "n_subsets": n,
                "real": {m: {kk: vv / n for kk, vv in t.items()} for m, t in tally.items()},
                "null_false_alarm_rate": {m: v / n_null_total for m, v in false_alarm.items()},
                "n_null_draws": n_null_total,
            }
        out["metrics"][metric] = res
    out["note"] = (
        "nvidia_rank always names a winner, so it cannot abstain; nvidia_ci uses NVIDIA's own _ci95 "
        "(rows treated as independent); surgos_paired uses an exact sign-flip test on episode-level "
        "paired differences, which needs >= 6 episodes to reach p < 0.05."
    )
    return out
