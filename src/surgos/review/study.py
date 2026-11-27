"""Reviewer study: balanced assignment and analysis (baseline workflow vs SurgOS-assisted review).

Design (docs/REVIEWER_STUDY_PROTOCOL.md):
* Held-out samples only: samples flagged as used for detector threshold tuning are refused.
* Within-reviewer, between-condition: every reviewer reviews every assigned sample exactly once,
  half under ``baseline`` (videos + upstream episode metrics, no SurgOS markers) and half under
  ``surgos`` (failure timeline + candidate detections). Across reviewer pairs, each sample is
  reviewed equally often under both conditions (counterbalancing), so condition is not confounded
  with sample difficulty. Presentation order is randomised and conditions are interleaved.
* Outcomes per (reviewer, sample): active review time, reported failure events (manual events +
  confirmed detections), matched against INDEPENDENT reference labels.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from surgos.failures.evaluation import _greedy
from surgos.stats.inference import paired_comparison

CONDITIONS = ("baseline", "surgos")


def balanced_assignment(samples: list[dict], reviewers: list[str], seed: int = 0, tuning_ids: set | None = None) -> tuple[list[dict], dict]:
    """``samples``: [{"run_id", "sample_id", "model"}]. Returns (assignments, balance report)."""
    if len(reviewers) < 2:
        raise ValueError("at least 2 reviewers are required for counterbalancing")
    if len(set(reviewers)) != len(reviewers):
        raise ValueError("duplicate reviewer ids")
    tuning_ids = tuning_ids or set()
    bad = [s["sample_id"] for s in samples if s["sample_id"] in tuning_ids]
    if bad:
        raise ValueError(f"samples used for detector tuning are not allowed in the study (held-out only): {bad[:5]}")
    if len(samples) < 2:
        raise ValueError("need >= 2 samples")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(samples))
    samples = [samples[i] for i in order]
    out = []
    for ri, rev in enumerate(reviewers):
        items = []
        for si, s in enumerate(samples):
            cond = CONDITIONS[(si + ri) % 2]
            items.append({**s, "reviewer": rev, "condition": cond})
        # randomised order with interleaved conditions
        by = {c: [x for x in items if x["condition"] == c] for c in CONDITIONS}
        for c in CONDITIONS:
            rng.shuffle(by[c])
        first = CONDITIONS[ri % 2]
        seq = []
        while by["baseline"] or by["surgos"]:
            for c in (first, CONDITIONS[1 - CONDITIONS.index(first)]):
                if by[c]:
                    seq.append(by[c].pop())
        for k, x in enumerate(seq):
            x["order"] = k
        out += seq
    counts = defaultdict(lambda: {"baseline": 0, "surgos": 0})
    for a in out:
        counts[a["sample_id"]][a["condition"]] += 1
    per_rev = defaultdict(lambda: {"baseline": 0, "surgos": 0})
    for a in out:
        per_rev[a["reviewer"]][a["condition"]] += 1
    balanced = all(abs(v["baseline"] - v["surgos"]) <= (len(reviewers) % 2) for v in counts.values())
    return out, {
        "n_samples": len(samples),
        "n_reviewers": len(reviewers),
        "sample_condition_counts": dict(counts),
        "reviewer_condition_counts": dict(per_rev),
        "perfectly_counterbalanced": balanced and len(reviewers) % 2 == 0,
        "note": "use an even number of reviewers for perfect counterbalancing",
    }


def analyze_study(
    assignments: list[dict],
    sessions: list[dict],
    reviews: list[dict],
    manual: list[dict],
    detections: dict[str, dict],
    labels: dict[str, list],
    tolerance: int = 2,
) -> dict:
    """Per (reviewer, sample) outcomes and condition comparison, paired by sample."""
    sess = defaultdict(int)
    for s in sessions:
        sess[(s["reviewer"], s["sample_id"])] += int(s.get("active_ms") or 0)
    rep = defaultdict(list)
    for m in manual:
        rep[(m["reviewer"], m["sample_id"])].append({"frame_start": m["frame_start"], "frame_end": m["frame_end"], "category": m["category"]})
    for r in reviews:
        if r["verdict"] == "confirm" and r["detection_id"] in detections:
            d = detections[r["detection_id"]]
            rep[(r["reviewer"], d["sample_id"])].append(
                {"frame_start": d["frame_start"], "frame_end": d["frame_end"], "category": r.get("corrected_category") or d["category"]}
            )
    rows = []
    for a in assignments:
        key = (a["reviewer"], a["sample_id"])
        evs = labels.get(a["sample_id"], [])
        reported = rep.get(key, [])
        m = _greedy(reported, evs, tolerance)
        rows.append(
            {
                "reviewer": a["reviewer"],
                "sample_id": a["sample_id"],
                "condition": a["condition"],
                "active_ms": sess.get(key),
                "n_reported": len(reported),
                "n_events": len(evs),
                "found": len(m),
                "recall": len(m) / len(evs) if evs else None,
                "precision": len(m) / len(reported) if reported else None,
                "completed": key in sess,
            }
        )
    done = [r for r in rows if r["completed"]]
    out = {"n_assignments": len(rows), "n_completed": len(done), "rows": rows}
    if not done:
        return {**out, "available": False, "reason": "no completed review sessions"}
    by = {c: [r for r in done if r["condition"] == c] for c in CONDITIONS}
    out["per_condition"] = {
        c: {
            "n": len(v),
            "median_active_ms": float(np.median([r["active_ms"] for r in v])) if v else None,
            "mean_recall": float(np.nanmean([r["recall"] for r in v if r["recall"] is not None])) if any(r["recall"] is not None for r in v) else None,
            "mean_precision": float(np.nanmean([r["precision"] for r in v if r["precision"] is not None]))
            if any(r["precision"] is not None for r in v)
            else None,
        }
        for c, v in by.items()
    }
    for metric, hib in (("active_ms", False), ("recall", True)):
        a = {r["sample_id"] + "|" + r["reviewer"]: r[metric] for r in by["baseline"] if r[metric] is not None}
        b = {r["sample_id"] + "|" + r["reviewer"]: r[metric] for r in by["surgos"] if r[metric] is not None}
        clusters = {k: k.split("|")[0] for k in list(a) + list(b)}
        out[f"paired_{metric}"] = paired_comparison(a, b, clusters, higher_is_better=hib)
    out["available"] = True
    out["note"] = "paired by sample (each sample reviewed under both conditions by different reviewers); report observed values, do not extrapolate"
    return out
