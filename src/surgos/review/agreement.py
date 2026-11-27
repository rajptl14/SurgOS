"""Inter-rater agreement and human-verified detector precision."""

from __future__ import annotations

import itertools
import math
from collections import Counter, defaultdict

import numpy as np


def cohen_kappa(a: list, b: list) -> float | None:
    if len(a) != len(b) or not a:
        return None
    cats = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[c] * cb[c] for c in cats) / (n * n)
    if pe >= 1.0:
        return 1.0 if po == 1.0 else None
    return (po - pe) / (1 - pe)


def krippendorff_alpha_nominal(units: dict[str, dict[str, str]]) -> float | None:
    """Krippendorff's alpha (nominal) over units -> {rater: value}; units with < 2 ratings are ignored."""
    coinc = defaultdict(float)
    for ratings in units.values():
        vals = list(ratings.values())
        m = len(vals)
        if m < 2:
            continue
        for i, j in itertools.permutations(range(m), 2):
            coinc[(vals[i], vals[j])] += 1.0 / (m - 1)
    if not coinc:
        return None
    cats = sorted({c for pair in coinc for c in pair})
    n_c = {c: sum(v for (x, _), v in coinc.items() if x == c) for c in cats}
    n = sum(n_c.values())
    if n <= 1:
        return None
    do = sum(v for (x, y), v in coinc.items() if x != y)
    de = sum(n_c[x] * n_c[y] for x in cats for y in cats if x != y) / (n - 1)
    if de == 0:
        return 1.0 if do == 0 else None
    return 1.0 - do / de


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float | None, float | None]:
    if n == 0:
        return None, None
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def agreement_report(latest_reviews: list[dict], detections: dict[str, dict]) -> dict:
    """Agreement statistics from the latest verdict per (reviewer, detection).

    ``detections`` maps detection_id -> detection dict (for category lookup).
    """
    units: dict[str, dict[str, str]] = defaultdict(dict)
    for r in latest_reviews:
        units[r["detection_id"]][r["reviewer"]] = r["verdict"]
    reviewers = sorted({r["reviewer"] for r in latest_reviews})
    pairwise = []
    for a, b in itertools.combinations(reviewers, 2):
        shared = [u for u, rs in units.items() if a in rs and b in rs]
        if len(shared) < 2:
            continue
        va, vb = [units[u][a] for u in shared], [units[u][b] for u in shared]
        pairwise.append(
            {"a": a, "b": b, "n": len(shared), "percent_agreement": float(np.mean([x == y for x, y in zip(va, vb)])), "cohen_kappa": cohen_kappa(va, vb)}
        )
    multi = {u: rs for u, rs in units.items() if len(rs) >= 2}
    # human-verified precision per category: majority verdict over confirm/reject (uncertain excluded)
    per_cat = defaultdict(lambda: {"confirmed": 0, "rejected": 0, "uncertain_only": 0})
    for u, rs in units.items():
        cat = detections.get(u, {}).get("category", "unknown")
        c = Counter(v for v in rs.values() if v != "uncertain")
        if not c:
            per_cat[cat]["uncertain_only"] += 1
        elif c["confirm"] > c["reject"]:
            per_cat[cat]["confirmed"] += 1
        elif c["reject"] > c["confirm"]:
            per_cat[cat]["rejected"] += 1
        else:
            per_cat[cat]["uncertain_only"] += 1
    prec = {}
    for cat, d in per_cat.items():
        n = d["confirmed"] + d["rejected"]
        lo, hi = wilson(d["confirmed"], n)
        prec[cat] = {**d, "precision": d["confirmed"] / n if n else None, "wilson95": [lo, hi]}
    return {
        "n_reviewers": len(reviewers),
        "reviewers": reviewers,
        "n_reviewed_detections": len(units),
        "n_multiply_reviewed": len(multi),
        "krippendorff_alpha_nominal": krippendorff_alpha_nominal(multi),
        "pairwise": pairwise,
        "human_verified_precision": prec,
        "note": "agreement over latest verdict per reviewer; precision uses majority of confirm/reject",
    }


def review_effort(latest_reviews: list[dict], sessions: list[dict]) -> dict:
    t = [r["time_spent_ms"] for r in latest_reviews if r.get("time_spent_ms") is not None]
    per_rev = defaultdict(list)
    for r in latest_reviews:
        if r.get("time_spent_ms") is not None:
            per_rev[r["reviewer"]].append(r["time_spent_ms"])
    st = [s["active_ms"] for s in sessions if s.get("active_ms") is not None]
    return {
        "n_verdicts_timed": len(t),
        "median_ms_per_verdict": float(np.median(t)) if t else None,
        "total_review_ms": float(np.sum(t)) if t else 0.0,
        "per_reviewer": {k: {"n": len(v), "median_ms": float(np.median(v)), "total_ms": float(np.sum(v))} for k, v in per_rev.items()},
        "n_sample_sessions": len(st),
        "median_session_active_ms": float(np.median(st)) if st else None,
    }
