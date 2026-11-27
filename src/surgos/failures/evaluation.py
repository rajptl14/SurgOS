"""Event-level evaluation of failure detections against INDEPENDENT labels.

Labels format (per sample, JSON)::

    {"sample_id": "...", "source": "synthetic-injection" | "annotator:<id>" | ...,
     "events": [{"category": "trajectory_jump", "acceptable": ["discontinuity"],
                 "frame_start": 20, "frame_end": 24}, ...]}

Each event has ONE primary ``category`` (used for recall) and optional ``acceptable`` secondary
categories under which a detection is also correct (e.g. an injected instrument teleport is
legitimately also a ``discontinuity``), used for precision only. A detection matches an event if
the frame intervals overlap after widening the event by ``tolerance`` frames. Matching is greedy
one-to-one by overlap, so duplicate detections of one event count as false positives.

A label file may also declare ``exclude_categories`` for a sample: detections of those categories
are then neither true nor false positives for that sample (no event-level claim is made).

Sample-level systematic behaviour: ``"systematic": {"progressive_divergence": true, ...}`` declares
that a behaviour is present (true) or absent (false) throughout the sample (e.g. a synthetic model that
drifts by construction). Such categories are excluded from event-level scoring for samples declaring
them true, and scored at the SAMPLE level: positive = declared true; negative = declared false and no
event of that category; detected = at least one detection of that category. Reported as
sensitivity / specificity.

* recall(c)    = matched primary-c events / primary-c events
* precision(c) = c-detections matched to an event accepting c / c-detections

The resulting precision/recall/F1 are only as meaningful as the labels: on SurgOS synthetic
data they verify implementation correctness, not real-world detector validity.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path


def load_labels(path: str | Path) -> dict:
    with open(path) as f:
        return json.load(f)


def _overlap(a0, a1, b0, b1) -> int:
    return max(0, min(a1, b1) - max(a0, b0) + 1)


def _greedy(dets: list[dict], labs: list[dict], tolerance: int) -> list[tuple[int, int]]:
    pairs = []
    for i, d in enumerate(dets):
        for j, lab in enumerate(labs):
            ov = _overlap(d["frame_start"], d["frame_end"], lab["frame_start"] - tolerance, lab["frame_end"] + tolerance)
            if ov > 0:
                pairs.append((ov, i, j))
    pairs.sort(key=lambda x: (-x[0], x[1], x[2]))
    used_d, used_l, out = set(), set(), []
    for _, i, j in pairs:
        if i in used_d or j in used_l:
            continue
        used_d.add(i)
        used_l.add(j)
        out.append((i, j))
    return out


def _cats(lab: dict) -> tuple[str, list[str]]:
    if "category" in lab:
        return lab["category"], list(lab.get("acceptable", []))
    cs = list(lab.get("categories", []))  # legacy form: first entry is primary
    return cs[0], cs[1:]


def match_events(detections: list[dict], labels: list[dict], category: str, tolerance: int = 2) -> tuple[int, int, int, int]:
    """Returns (precision_tp, n_detections, recall_tp, n_primary_events) for one category."""
    dets = [d for d in detections if d["category"] == category]
    primary = [lab for lab in labels if _cats(lab)[0] == category]
    accepting = [lab for lab in labels if category == _cats(lab)[0] or category in _cats(lab)[1]]
    p_tp = len(_greedy(dets, accepting, tolerance))
    r_tp = len(_greedy(dets, primary, tolerance))
    return p_tp, len(dets), r_tp, len(primary)


def _prf(p_tp, n_det, r_tp, n_ev) -> dict:
    p = p_tp / n_det if n_det else None
    r = r_tp / n_ev if n_ev else None
    if p is not None and r is not None:
        f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    else:
        f = None
    return {
        "n_detections": n_det,
        "true_detections": p_tp,
        "false_detections": n_det - p_tp,
        "n_events": n_ev,
        "detected_events": r_tp,
        "missed_events": n_ev - r_tp,
        "precision": p,
        "recall": r,
        "f1": f,
    }


def evaluate_detections(
    detections_by_sample: dict[str, list[dict]],
    labels_by_sample: dict[str, list[dict]],
    categories: list[str] | None = None,
    tolerance: int = 2,
    only_labeled_samples: bool = True,
) -> dict:
    cats = set(categories or [])
    if not cats:
        for lab in labels_by_sample.values():
            for e in lab["events"]:
                cats.add(_cats(e)[0])
        for ds in detections_by_sample.values():
            cats.update(d["category"] for d in ds)
    labels_by_sample = {k: (v if isinstance(v, dict) else {"events": v}) for k, v in labels_by_sample.items()}
    samples = set(labels_by_sample) if only_labeled_samples else set(labels_by_sample) | set(detections_by_sample)
    per_cat = {}
    tot = defaultdict(int)
    for c in sorted(cats):
        acc = [0, 0, 0, 0]
        for s in samples:
            lab = labels_by_sample.get(s, {"events": []})
            if c in lab.get("exclude_categories", []) or lab.get("systematic", {}).get(c) is True:
                continue
            r = match_events(detections_by_sample.get(s, []), lab["events"], c, tolerance)
            acc = [x + y for x, y in zip(acc, r)]
        per_cat[c] = _prf(*acc)
        for k, v in zip(("ptp", "nd", "rtp", "ne"), acc):
            tot[k] += v
    sample_level = {}
    for c in sorted(cats):
        tp = fp = fn = tn = 0
        for s in samples:
            lab = labels_by_sample.get(s, {"events": []})
            decl = lab.get("systematic", {}).get(c)
            if decl is None:
                continue
            if decl is False and any(_cats(e)[0] == c for e in lab["events"]):
                continue
            hit = any(d["category"] == c for d in detections_by_sample.get(s, []))
            if decl:
                tp, fn = tp + hit, fn + (not hit)
            else:
                fp, tn = fp + hit, tn + (not hit)
        if tp + fp + fn + tn:
            sample_level[c] = {
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "sensitivity": tp / (tp + fn) if tp + fn else None,
                "specificity": tn / (tn + fp) if tn + fp else None,
            }
    return {
        "sample_level_systematic": sample_level,
        "tolerance_frames": tolerance,
        "n_samples": len(samples),
        "per_category": per_cat,
        "micro": _prf(tot["ptp"], tot["nd"], tot["rtp"], tot["ne"]),
        "note": "event-level, one-to-one per category; validity depends entirely on label independence and quality",
    }
