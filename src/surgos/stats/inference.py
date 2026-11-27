"""Statistical inference utilities designed to avoid pseudoreplication.

Unit of analysis: the EPISODE. Multiple seeds (and frames) of one episode are not independent
observations; they are averaged within the episode before resampling, or the episode is used as
the resampling cluster. Datasets (procedures) may be used as strata so that bootstrap replicates
preserve benchmark composition.

Nothing here produces a "significance" claim on its own: callers receive intervals, effect sizes
and p-values together with n, and the report layer prints them with these caveats.
"""

from __future__ import annotations

import itertools
import math
from collections import defaultdict
from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats as sstats


@dataclass
class Interval:
    estimate: float | None
    lo: float | None
    hi: float | None
    n_clusters: int
    n_obs: int
    method: str
    level: float = 0.95

    def to_dict(self) -> dict:
        return asdict(self)


def _clean(values, clusters, strata=None):
    v = np.asarray(values, float)
    c = np.asarray(clusters, dtype=object)
    s = np.asarray(strata, dtype=object) if strata is not None else np.array(["_"] * len(v), dtype=object)
    m = np.isfinite(v)
    return v[m], c[m], s[m]


def cluster_means(values, clusters, strata=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collapse observations to one value per cluster (e.g. average seeds within an episode)."""
    v, c, s = _clean(values, clusters, strata)
    groups: dict = defaultdict(list)
    stratum = {}
    for vi, ci, si in zip(v, c, s):
        groups[ci].append(vi)
        stratum[ci] = si
    keys = sorted(groups, key=str)
    return np.array([np.mean(groups[k]) for k in keys]), np.array(keys, dtype=object), np.array([stratum[k] for k in keys], dtype=object)


def cluster_bootstrap(
    values,
    clusters,
    strata=None,
    n_boot: int = 2000,
    level: float = 0.95,
    seed: int = 0,
    method: str = "bca",
    statistic=np.mean,
) -> Interval:
    """CI for ``statistic`` of cluster means, resampling clusters (within strata if given).

    ``method``: "percentile" or "bca" (bias-corrected and accelerated, jackknife over clusters).
    """
    cm, _ck, cs = cluster_means(values, clusters, strata)
    n_obs = int(np.isfinite(np.asarray(values, float)).sum())
    k = cm.size
    if k == 0:
        return Interval(None, None, None, 0, n_obs, method, level)
    est = float(statistic(cm))
    if k < 3:
        return Interval(est, None, None, k, n_obs, f"{method} (n<3: no interval)", level)
    rng = np.random.default_rng(seed)
    strata_idx = defaultdict(list)
    for i, s in enumerate(cs):
        strata_idx[s].append(i)
    strata_idx = {s: np.array(ix) for s, ix in strata_idx.items()}
    boots = np.empty(n_boot)
    for b in range(n_boot):
        pick = np.concatenate([rng.choice(ix, size=ix.size, replace=True) for ix in strata_idx.values()])
        boots[b] = statistic(cm[pick])
    a = (1 - level) / 2
    if method == "percentile" or np.ptp(boots) == 0:
        lo, hi = np.quantile(boots, [a, 1 - a])
        return Interval(est, float(lo), float(hi), k, n_obs, "percentile" if method == "percentile" else "percentile (degenerate)", level)
    # BCa
    prop = np.clip(np.mean(boots < est) + 0.5 * np.mean(boots == est), 1e-6, 1 - 1e-6)
    z0 = sstats.norm.ppf(prop)
    jack = np.array([statistic(np.delete(cm, i)) for i in range(k)])
    jm = jack.mean()
    num = np.sum((jm - jack) ** 3)
    den = 6.0 * (np.sum((jm - jack) ** 2) ** 1.5)
    acc = num / den if den > 0 else 0.0
    zs = sstats.norm.ppf([a, 1 - a])
    adj = sstats.norm.cdf(z0 + (z0 + zs) / (1 - acc * (z0 + zs)))
    lo, hi = np.quantile(boots, np.clip(adj, 0, 1))
    return Interval(est, float(lo), float(hi), k, n_obs, "bca", level)


def sign_flip_test(d: np.ndarray, n_perm: int = 20000, seed: int = 0) -> float | None:
    """Two-sided paired permutation (sign-flip) test of mean(d) = 0. Exact for n <= 16."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    n = d.size
    if n < 2:
        return None
    obs = abs(d.mean())
    if n <= 16:
        signs = np.array(list(itertools.product([-1, 1], repeat=n)))
        stats_ = np.abs((signs * d).mean(axis=1))
    else:
        rng = np.random.default_rng(seed)
        signs = rng.choice([-1, 1], size=(n_perm, n))
        stats_ = np.abs((signs * d).mean(axis=1))
        return float((np.sum(stats_ >= obs - 1e-12) + 1) / (n_perm + 1))
    return float(np.mean(stats_ >= obs - 1e-12))


def paired_comparison(
    a: dict,
    b: dict,
    clusters: dict | None = None,
    strata: dict | None = None,
    n_boot: int = 2000,
    seed: int = 0,
    higher_is_better: bool | None = None,
) -> dict:
    """Paired comparison of two models evaluated on the SAME units.

    ``a``/``b`` map unit id (e.g. sample_id = episode+seed) -> metric value. Units are collapsed to
    clusters (episodes) by averaging; only clusters present in both are compared. Difference = b - a.
    """
    clusters = clusters or {u: u for u in set(a) | set(b)}

    def collapse(x):
        g = defaultdict(list)
        for u, v in x.items():
            if v is not None and np.isfinite(v):
                g[clusters[u]].append(v)
        return {k: float(np.mean(v)) for k, v in g.items()}

    ca, cb = collapse(a), collapse(b)
    shared = sorted(set(ca) & set(cb), key=str)
    out = {
        "n_shared_clusters": len(shared),
        "n_only_a": len(set(ca) - set(cb)),
        "n_only_b": len(set(cb) - set(ca)),
        "unit": "episode (seeds averaged within episode)",
    }
    if len(shared) < 3:
        return {**out, "available": False, "reason": f"only {len(shared)} shared episodes (need >= 3)"}
    d = np.array([cb[k] - ca[k] for k in shared])
    st = [strata.get(k, "_") for k in shared] if strata else None
    ci = cluster_bootstrap(d, shared, st, n_boot=n_boot, seed=seed)
    sd = float(np.std(d, ddof=1))
    try:
        w = sstats.wilcoxon(d) if np.any(d != 0) else None
        wp = float(w.pvalue) if w is not None else 1.0
    except ValueError:
        wp = None
    res = {
        **out,
        "available": True,
        "mean_a": float(np.mean([ca[k] for k in shared])),
        "mean_b": float(np.mean([cb[k] for k in shared])),
        "mean_diff_b_minus_a": float(d.mean()),
        "diff_ci": ci.to_dict(),
        "cohen_dz": float(d.mean() / sd) if sd > 0 else None,
        "p_sign_flip": sign_flip_test(d, seed=seed),
        "p_wilcoxon": wp,
        "b_better_fraction": None,
    }
    if higher_is_better is not None:
        res["b_better_fraction"] = float(np.mean(d > 0) if higher_is_better else np.mean(d < 0))
    return res


def holm(pvals: dict) -> dict:
    """Holm-Bonferroni adjusted p-values (family = the dict passed)."""
    items = [(k, v) for k, v in pvals.items() if v is not None]
    items.sort(key=lambda x: x[1])
    m = len(items)
    adj, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adj[k] = running
    for k, v in pvals.items():
        if v is None:
            adj[k] = None
    return adj


def variance_components(values, episodes) -> dict:
    """One-way random-effects decomposition: between-episode vs within-episode (seed) variance.

    Returns ICC(1) = s2_between / (s2_between + s2_within). A low ICC means seed-to-seed variation
    dominates, so per-episode differences between models must exceed seed noise to be meaningful.
    """
    v, e, _ = _clean(values, episodes)
    groups = defaultdict(list)
    for vi, ei in zip(v, e):
        groups[ei].append(vi)
    groups = {k: g for k, g in groups.items() if len(g) >= 1}
    k = len(groups)
    n_i = np.array([len(g) for g in groups.values()])
    if k < 2 or n_i.sum() - k < 1:
        return {"available": False, "reason": "need >= 2 episodes and >= 1 replicate seed"}
    grand = v.mean()
    ssb = sum(len(g) * (np.mean(g) - grand) ** 2 for g in groups.values())
    ssw = sum(np.sum((np.asarray(g) - np.mean(g)) ** 2) for g in groups.values())
    msb, msw = ssb / (k - 1), ssw / (n_i.sum() - k)
    n0 = (n_i.sum() - np.sum(n_i**2) / n_i.sum()) / (k - 1)
    s2b = max(0.0, (msb - msw) / n0) if n0 > 0 else 0.0
    return {
        "available": True,
        "n_episodes": k,
        "mean_replicates": float(n_i.mean()),
        "var_between_episodes": float(s2b),
        "var_within_episode_seed": float(msw),
        "icc1": float(s2b / (s2b + msw)) if (s2b + msw) > 0 else None,
    }


def composition_check(values, groups, units=None) -> dict:
    """Macro (equal weight per dataset) vs micro (pooled) means and per-group n."""
    v = np.asarray(values, float)
    g = np.asarray(groups, dtype=object)
    m = np.isfinite(v)
    v, g = v[m], g[m]
    per = {str(k): {"n": int((g == k).sum()), "mean": float(v[g == k].mean())} for k in sorted(set(g), key=str)}
    macro = float(np.mean([x["mean"] for x in per.values()])) if per else None
    micro = float(v.mean()) if v.size else None
    return {"micro_mean": micro, "macro_mean": macro, "per_group": per}


def ranking_consistency(model_group_means: dict[str, dict[str, float]], higher_is_better: bool) -> dict:
    """Flag Simpson-type reversals: pooled ranking disagrees with per-group rankings."""
    models = sorted(model_group_means)
    if len(models) < 2:
        return {"available": False}
    groups = sorted(set().union(*[set(d) for d in model_group_means.values()]))
    shared = [gname for gname in groups if all(gname in model_group_means[m] for m in models)]
    sign = -1 if higher_is_better else 1

    def rank(vals):
        return [m for m, _ in sorted(vals.items(), key=lambda kv: sign * kv[1])]

    per_group = {gname: rank({m: model_group_means[m][gname] for m in models}) for gname in shared}
    macro = rank({m: float(np.mean([model_group_means[m][gname] for gname in shared])) for m in models}) if shared else None
    best = [r[0] for r in per_group.values()]
    return {
        "available": True,
        "shared_groups": shared,
        "per_group_ranking": per_group,
        "macro_ranking": macro,
        "best_model_agreement": (max(best.count(m) for m in set(best)) / len(best)) if best else None,
    }


def safe_float(x) -> float | None:
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None
