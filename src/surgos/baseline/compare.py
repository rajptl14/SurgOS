"""Reproducible comparison: upstream (NVIDIA) evaluation workflow vs SurgOS.

Baseline arm = the ORIGINAL upstream metric code (``surgos.baseline.upstream``) applied to the same
inputs, plus the upstream aggregation (``aggregate_checkpoint_results``, incl. its ``_ci95``).

Measured here (all computed, none asserted):

1. Shared-metric agreement (FDS, SSIM, L1 slope, per-chunk L1, GATC, TCD) per sample, with tolerances.
2. Failure categories each workflow can localise, and how many SurgOS actually detected.
3. Detection accuracy against INDEPENDENT labels:
   * event level, category-agnostic: SurgOS detections vs. a baseline detector built from the only
     frame-level signal upstream computes (per-frame L1, thresholded by robust z of its increments);
   * sample level: SurgOS "any detection" vs. upstream episode FDS ranking with oracle k
     (k = number of truly positive samples, deliberately favourable to the baseline).
4. Review-effort PROXY: frames an idealised reviewer must inspect to find labelled events under each
   workflow (simulation; NOT human-subject data, see docs/REVIEWER_STUDY_PROTOCOL.md for the real study).
5. Research steps automated (declarative, from a fixed checklist).
6. Runtime: upstream metric code vs SurgOS stages on this machine.
7. Interval estimation: upstream ``_ci95`` (normal approx., episode×seed rows treated as independent)
   vs SurgOS episode-cluster bootstrap on identical values.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from surgos.baseline.upstream import load_upstream_metrics, upstream_episode_eval
from surgos.experiment.config import ExperimentConfig
from surgos.experiment.runner import _jsonable, resolve_masks
from surgos.failures.detectors import CATEGORIES, _runs
from surgos.failures.evaluation import _greedy
from surgos.io.bundle import load_bundle
from surgos.io.video import align_pair, read_video
from surgos.metrics.tracking import robust_z
from surgos.stats.inference import cluster_bootstrap

TOL = {"mean_l1": 1e-6, "std_l1": 1e-6, "mean_ssim": 1e-6, "l1_slope": 1e-6, "chunk_l1": 1e-6, "gatc": 1e-5, "gatc_cov": 1e-6, "tcd": 1e-4, "tcd_cov": 1e-6}

AUTOMATION_CHECKLIST = [
    # (step, upstream automates, surgos automates, note)
    ("Generate predictions with Cosmos (GPU)", True, True, "SurgOS calls upstream inference via adapter; does not reimplement the model"),
    ("Compute FDS / SSIM", True, True, ""),
    ("Compute GATC / TCD (given tool masks)", True, True, "both require Medical-SAM3 or supplied masks"),
    ("Compute PSNR", False, True, ""),
    ("Validate 44D action vectors / padding / alignment", False, True, ""),
    ("Check frame-action temporal alignment", False, True, ""),
    ("Measure action-to-motion response (ARC)", False, True, "requires masks + physical actions"),
    ("Generate counterfactual action sequences", False, True, "validity-checked perturbations"),
    ("Analyse counterfactual sensitivity", False, True, ""),
    ("Track instruments / trajectory drift", False, True, "requires masks"),
    ("Localise candidate failures per frame", False, True, "heuristic indicators"),
    ("Per-frame horizon curves with uncertainty", False, True, "upstream: 3 chunk phases, no interval"),
    ("Episode-cluster confidence intervals", False, True, "upstream _ci95 treats episode x seed rows as independent"),
    ("Paired model comparison on shared episodes", False, True, ""),
    ("Comparability checks between runs", False, True, ""),
    ("Reproducibility manifest (versions, hashes, seeds)", False, True, "upstream JSON records seeds/datasets"),
    ("Reviewer annotation + agreement statistics", False, True, ""),
    ("Report / plots", True, True, "upstream: log + matplotlib; SurgOS: HTML report + CSV/JSON"),
]


def _cmp(a, b, tol):
    a = None if a is None or (isinstance(a, float) and np.isnan(a)) else float(a)
    b = None if b is None or (isinstance(b, float) and np.isnan(b)) else float(b)
    if a is None and b is None:
        return True, 0.0
    if a is None or b is None:
        return False, None
    d = abs(a - b)
    return d <= tol, d


def parity_for_sample(um, gt, pred, mg, mp, surgos_metrics: dict, gatc_k: int = 3) -> dict:
    uni = [mg.unified(i) for i in range(1, mg.T)] if mg else None
    gi = [mg.instances(i) for i in range(1, mg.T)] if mg else None
    pi = [mp.instances(i) for i in range(1, mp.T)] if mp else None
    t = time.perf_counter()
    up = upstream_episode_eval(um, gt, pred, uni, gi, pi if mg is not None else None, gatc_k)
    up_time = time.perf_counter() - t
    f, g, c = surgos_metrics.get("fidelity", {}), surgos_metrics.get("gatc", {}), surgos_metrics.get("tcd", {})
    fd = up["frame_decay"]
    checks = {
        "mean_l1": _cmp(fd["mean_l1"], f.get("fds_mean_l1"), TOL["mean_l1"]),
        "std_l1": _cmp(fd["std_l1"], f.get("fds_std_l1"), TOL["std_l1"]),
        "mean_ssim": _cmp(fd["mean_ssim"], f.get("mean_ssim"), TOL["mean_ssim"]),
        "l1_slope": _cmp(fd["l1_slope"], f.get("l1_slope"), TOL["l1_slope"]),
    }
    for ch in ("early_c1", "mid_c2c3", "late_c4c6"):
        checks[f"l1_{ch}"] = _cmp(fd["per_chunk"][ch]["l1"], (f.get("per_chunk_l1") or {}).get(ch), TOL["chunk_l1"])
    if "gatc" in up and g.get("available") is not None:
        checks["gatc"] = _cmp(up["gatc"]["score"], g.get("score"), TOL["gatc"])
        checks["gatc_coverage"] = _cmp(up["gatc"]["coverage"], g.get("coverage"), TOL["gatc_cov"])
        for ch, v in up["gatc"]["per_chunk"].items():
            checks[f"gatc_{ch}"] = _cmp(v, (g.get("per_chunk") or {}).get(ch), TOL["gatc"])
    if "tcd" in up and c.get("available") is not None:
        checks["tcd"] = _cmp(up["tcd"]["score"], c.get("score"), TOL["tcd"])
        checks["tcd_coverage"] = _cmp(up["tcd"]["coverage"], c.get("coverage"), TOL["tcd_cov"])
        for ch, v in up["tcd"]["per_chunk"].items():
            checks[f"tcd_{ch}"] = _cmp(v, (c.get("per_chunk") or {}).get(ch), TOL["tcd"])
    return {
        "checks": {k: {"agree": ok, "abs_diff": d} for k, (ok, d) in checks.items()},
        "all_agree": all(ok for ok, _ in checks.values()),
        "upstream_metric_time_s": up_time,
        "upstream": {"mean_l1": fd["mean_l1"], "mean_ssim": fd["mean_ssim"], "gatc": up.get("gatc", {}).get("score"), "tcd": up.get("tcd", {}).get("score")},
        "per_frame_l1_upstream": [float(x) for x in fd["l1_per_frame"]],
    }


def baseline_l1_detector(l1: np.ndarray, z: float = 4.0, min_delta: float = 0.03) -> list[dict]:
    """Category-agnostic baseline detector using only upstream's per-frame L1 signal."""
    d = np.diff(l1, prepend=l1[0])
    flags = (robust_z(d) > z) & (d > min_delta)
    return [{"frame_start": s + 1, "frame_end": e + 1, "category": "any"} for s, e in _runs(flags, 1, 2)]


def _agnostic(dets_by_s: dict, labels_by_s: dict, tol: int) -> dict:
    n_det = n_ev = tp_d = tp_e = 0
    for s, lab in labels_by_s.items():
        evs = [e for e in lab["events"]]
        ds = dets_by_s.get(s, [])
        n_det += len(ds)
        n_ev += len(evs)
        m = _greedy(ds, evs, tol)
        tp_d += len(m)
        tp_e += len(m)
    p = tp_d / n_det if n_det else None
    r = tp_e / n_ev if n_ev else None
    f = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
    return {"n_detections": n_det, "n_events": n_ev, "matched": tp_e, "precision": p, "recall": r, "f1": f}


def _merge_any(dets: list[dict], gap: int = 2) -> list[dict]:
    """Category-agnostic union of SurgOS detections into events (for fair comparison with a
    single-signal baseline that cannot name categories)."""
    iv = sorted((d["frame_start"], d["frame_end"], d.get("score", 1.0)) for d in dets)
    out = []
    for s, e, sc in iv:
        if out and s - out[-1]["frame_end"] <= gap:
            out[-1]["frame_end"] = max(out[-1]["frame_end"], e)
            out[-1]["score"] = max(out[-1]["score"], sc)
        else:
            out.append({"frame_start": s, "frame_end": e, "score": sc, "category": "any"})
    return out


def _sample_prf(flag: set, pos: set) -> dict:
    tp = len(flag & pos)
    p = tp / len(flag) if flag else None
    r = tp / len(pos) if pos else None
    return {"flagged": len(flag), "positives": len(pos), "tp": tp, "precision": p, "recall": r, "f1": (2 * p * r / (p + r)) if p and r else 0.0}


def review_effort_proxy(samples: list[dict], context: int = 2, tol: int = 2) -> dict:
    """Idealised reviewer simulation (see module docstring). ``samples`` items need:
    sample_id, frames, fds, events (labels), windows (SurgOS merged detections with score)."""
    total_events = sum(len(s["events"]) for s in samples)
    if total_events == 0:
        return {"available": False, "reason": "no labelled events"}
    order = sorted(samples, key=lambda s: -s["fds"])

    def baseline_curve():
        found, cost, curve = 0, 0, [(0, 0)]
        for s in order:
            starts = sorted(e["frame_start"] for e in s["events"])
            cursor = 0
            for st in starts:
                cost += st - cursor + 1
                cursor = st + 1
                found += 1
                curve.append((cost, found))
            cost += s["frames"] - cursor
        return curve

    def surgos_curve():
        wins = sorted([(w["score"], s["sample_id"], w) for s in samples for w in s["windows"]], key=lambda x: -x[0])
        remaining = {s["sample_id"]: list(s["events"]) for s in samples}
        seen = defaultdict(set)
        found, cost, curve = 0, 0, [(0, 0)]
        for _, sid, w in wins:
            lo = max(0, w["frame_start"] - context)
            hi = w["frame_end"] + context
            cost += hi - lo + 1
            seen[sid].update(range(lo, hi + 1))
            hit = [e for e in remaining[sid] if not (e["frame_end"] + tol < lo or e["frame_start"] - tol > hi)]
            for e in hit:
                remaining[sid].remove(e)
                found += 1
                curve.append((cost, found))
        # fallback: full scan of remaining frames, episodes ordered by FDS
        for s in order:
            sid = s["sample_id"]
            starts = sorted(e["frame_start"] for e in remaining[sid])
            cursor = 0
            for st in starts:
                cost += len([f for f in range(cursor, st + 1) if f not in seen[sid]])
                cursor = st + 1
                found += 1
                curve.append((cost, found))
            cost += len([f for f in range(cursor, s["frames"]) if f not in seen[sid]])
        return curve

    def frames_to(curve, frac):
        need = int(np.ceil(frac * total_events))
        for c, f in curve:
            if f >= need:
                return c
        return None

    bc, sc = baseline_curve(), surgos_curve()
    total_frames = sum(s["frames"] for s in samples)
    res = {"available": True, "total_events": total_events, "total_frames": total_frames, "levels": {}}
    for frac in (0.5, 0.8, 1.0):
        b, s = frames_to(bc, frac), frames_to(sc, frac)
        res["levels"][f"{int(frac * 100)}%"] = {
            "baseline_frames": b,
            "surgos_frames": s,
            "relative_reduction": (1 - s / b) if (b and s is not None) else None,
        }
    res["curves"] = {"baseline": bc, "surgos": sc}
    res["note"] = "Simulated idealised reviewer; a proxy for effort, NOT measured human review time."
    return res


def run_baseline_comparison(run_dir: str | Path, max_samples: int | None = None) -> dict:
    rdir = Path(run_dir)
    cfg = ExperimentConfig.model_validate(json.loads((rdir / "config.json").read_text()))
    summary = json.loads((rdir / "results" / "summary.json").read_text())
    um = load_upstream_metrics()
    rows = [json.loads(line) for line in (rdir / "results" / "samples.jsonl").read_text().splitlines() if line.strip()]
    by_model = defaultdict(list)
    for r in rows:
        if r["status"] == "ok":
            by_model[r["model"]].append(r)
    bundles = {}
    for bp in cfg.bundles:
        b = load_bundle(bp, check_files=False)
        bundles[b.model.get("name")] = b

    out: dict = {
        "run_id": rdir.name,
        "upstream": {
            "path": str(um.path),
            "origin": um.origin,
            "source_sha256": um.source_sha256,
            "extracted_sha256": um.extracted_sha256,
            "functions": um.names,
        },
        "per_model": {},
    }
    for model, mrows in sorted(by_model.items()):
        b = bundles[model]
        par, up_times, s_shared, s_total = [], [], [], []
        eff_samples, base_dets, surgos_any, labels = [], {}, {}, {}
        up_rows = []
        for r in mrows[: max_samples or None]:
            s = b.sample(r["sample_id"])
            det = json.loads((rdir / r["detail_path"]).read_text())
            gt = read_video(b.path(s.gt_video), cfg.cache_dir)
            pred = read_video(b.path(s.pred_video), cfg.cache_dir)
            gt, pred, _ = align_pair(gt, pred)
            mg, _ = resolve_masks(b, s, "gt", gt, cfg)
            mp, _ = resolve_masks(b, s, "pred", pred, cfg)
            p = parity_for_sample(um, gt, pred, mg, mp, det["metrics"], cfg.metrics.gatc.k_translation_px)
            p["sample_id"] = r["sample_id"]
            l1_up = np.array(p.pop("per_frame_l1_upstream"))
            par.append(p)
            up_times.append(p["upstream_metric_time_s"])
            ts = r.get("timing_s", {})
            s_shared.append(sum(ts.get(k, 0.0) for k in ("fidelity", "gatc", "tcd")))
            s_total.append(ts.get("total", 0.0) - ts.get("decode", 0.0))
            up_rows.append(
                {
                    "dataset_name": r["dataset"],
                    "episode_id": r["episode_id"],
                    "seed": r["seed"],
                    "frame_decay": {
                        "mean_l1": p["upstream"]["mean_l1"],
                        "mean_ssim": p["upstream"]["mean_ssim"],
                        "l1_slope": det["metrics"]["fidelity"]["l1_slope"],
                        "per_chunk": {},
                    },
                    "gatc": {"score": p["upstream"]["gatc"] if p["upstream"]["gatc"] is not None else float("nan"), "coverage": 0.0, "per_chunk": {}},
                    "tcd": {"score": p["upstream"]["tcd"] if p["upstream"]["tcd"] is not None else float("nan"), "coverage": 0.0, "per_chunk": {}},
                    "_episode_key": r["episode_key"],
                }
            )
            if r.get("labels"):
                lab = r["labels"]
                labels[r["sample_id"]] = lab
                skip = set(lab.get("exclude_categories", [])) | {c for c, v in lab.get("systematic", {}).items() if v}
                base_dets[r["sample_id"]] = baseline_l1_detector(l1_up)
                surgos_any[r["sample_id"]] = _merge_any([d for d in r["failures"] if d["category"] not in skip])
                eff_samples.append(
                    {
                        "sample_id": r["sample_id"],
                        "frames": r["frames"],
                        "fds": p["upstream"]["mean_l1"],
                        "events": lab["events"],
                        "windows": surgos_any[r["sample_id"]],
                        "windows_all": _merge_any(r["failures"]),
                        "systematic_positive": any(lab.get("systematic", {}).values()),
                    }
                )
        n = len(par)
        agree = sum(p["all_agree"] for p in par)
        worst = defaultdict(float)
        for p in par:
            for k, v in p["checks"].items():
                if v["abs_diff"] is not None:
                    worst[k] = max(worst[k], v["abs_diff"])
        entry = {
            "n_samples": n,
            "parity": {
                "samples_all_agree": agree,
                "fraction": agree / n if n else None,
                "max_abs_diff": dict(worst),
                "tolerances": TOL,
                "disagreements": [
                    {"sample_id": p["sample_id"], "checks": {k: v for k, v in p["checks"].items() if not v["agree"]}} for p in par if not p["all_agree"]
                ][:20],
            },
        }
        pm = summary["per_model"][model]
        detected = {c: v for c, v in pm["failures"]["per_category"].items() if v > 0}
        entry["failure_categories"] = {
            "upstream_localisable_categories": 0,
            "upstream_outputs": "episode-level scalars (FDS, SSIM, GATC, TCD) and 3 chunk-phase breakdowns; no frame-level failure localisation",
            "surgos_categories_defined": len(CATEGORIES),
            "surgos_categories_detected_in_run": len(detected),
            "surgos_detected": detected,
        }
        if labels:
            tol = cfg.failures.label_tolerance_frames
            entry["detection_vs_labels"] = {
                "label_sources": sorted({lab.get("source") for lab in labels.values()}),
                "event_level_category_agnostic": {"surgos": _agnostic(surgos_any, labels, tol), "baseline_upstream_l1": _agnostic(base_dets, labels, tol)},
                "surgos_category_specific": pm.get("detection_eval"),
            }
            # positive sample = at least one labelled event OR a declared systematic failure behaviour
            pos = {s for s, lab in labels.items() if lab["events"] or any(lab.get("systematic", {}).values())}
            k = len(pos)
            ranked = sorted(eff_samples, key=lambda s: -s["fds"])
            base_flag = {s["sample_id"] for s in ranked[:k]}
            sur_flag = {s["sample_id"] for s in eff_samples if s["windows_all"]}
            entry["detection_vs_labels"]["sample_level"] = {
                "surgos_any_detection": _sample_prf(sur_flag, pos),
                "baseline_fds_top_k_oracle": _sample_prf(base_flag, pos),
                "note": "baseline given oracle k = number of truly positive samples",
            }
            entry["review_effort_proxy"] = review_effort_proxy(eff_samples, tol=tol)
            entry["review_effort_proxy"]["windows"] = "SurgOS detections excluding categories declared systematic/excluded for the sample"
            all_w = [{**e, "windows": e["windows_all"]} for e in eff_samples]
            entry["review_effort_proxy_all_detections"] = review_effort_proxy(all_w, tol=tol)
            entry["review_effort_proxy_all_detections"]["windows"] = "all SurgOS detections (reviewer also inspects systematic-behaviour windows)"
        entry["runtime"] = {
            "upstream_metric_code_s_per_sample": float(np.mean(up_times)) if up_times else None,
            "surgos_shared_metrics_s_per_sample": float(np.mean(s_shared)) if s_shared else None,
            "surgos_full_pipeline_s_per_sample": float(np.mean(s_total)) if s_total else None,
            "overhead_ratio_full_vs_upstream": (float(np.mean(s_total)) / float(np.mean(up_times))) if up_times and np.mean(up_times) > 0 else None,
            "note": "CPU, this machine, excluding video decoding and model inference",
        }
        # interval estimation comparison on identical per-sample FDS values
        vals = np.array([r_["frame_decay"]["mean_l1"] for r_ in up_rows])
        up_ci = um.module._ci95(vals)
        cl = cluster_bootstrap(
            vals, [r_["_episode_key"] for r_ in up_rows], [r_["dataset_name"] for r_ in up_rows], n_boot=cfg.stats.n_boot, seed=cfg.stats.seed
        )
        entry["interval_estimation_fds"] = {
            "upstream_ci95_normal_rows_independent": list(up_ci),
            "upstream_n_rows": int(vals.size),
            "surgos_cluster_bootstrap": cl.to_dict(),
            "width_ratio_surgos_over_upstream": ((cl.hi - cl.lo) / (up_ci[1] - up_ci[0])) if cl.lo is not None and up_ci[1] > up_ci[0] else None,
        }
        out["per_model"][model] = entry
    # decision reliability for every pair of models evaluated on the same samples (paired by sample_id)
    from surgos.baseline.decisions import decision_reliability

    specs = summary.get("metric_specs", {})
    cand = {k: specs[k]["higher_is_better"] for k in ("fds_mean_l1", "mean_ssim", "mean_psnr", "gatc", "tcd_px", "arc") if k in specs}
    out["decision_reliability"] = {}
    models = sorted(by_model)
    for i in range(len(models)):
        for j in range(i + 1, len(models)):

            def mk(m):
                return [{"unit": r["sample_id"], "episode_key": r["episode_key"], "dataset": r["dataset"], **r["scalars"]} for r in by_model[m]]

            ra, rb = mk(models[i]), mk(models[j])
            usable = {k: v for k, v in cand.items() if all(r.get(k) is not None for r in ra + rb)}
            if len({r["episode_key"] for r in ra}) >= 3 and usable:
                out["decision_reliability"][f"{models[i]} vs {models[j]}"] = {
                    "a": models[i],
                    "b": models[j],
                    **decision_reliability(ra, rb, usable, um, seed=cfg.stats.seed),
                }
    out["automation_checklist"] = [{"step": s, "upstream": u, "surgos": g, "note": n} for s, u, g, n in AUTOMATION_CHECKLIST]
    out["automation_counts"] = {
        "steps": len(AUTOMATION_CHECKLIST),
        "upstream_automated": sum(u for _, u, _, _ in AUTOMATION_CHECKLIST),
        "surgos_automated": sum(g for _, _, g, _ in AUTOMATION_CHECKLIST),
    }
    out["synthetic"] = summary.get("synthetic")
    out = _jsonable(out)
    has_labels = any(e.get("detection_vs_labels") for e in out["per_model"].values())
    out["caveats"] = []
    if has_labels:
        out["caveats"].append(
            "Detection accuracy uses the labels shipped with the bundles"
            + (
                "; on SYNTHETIC data these are injected by construction and only verify implementation."
                if out["synthetic"]
                else "; it is only as valid as those labels."
            )
        )
        out["caveats"].append("The review-effort figures are a simulation of an idealised reviewer, not measured human effort.")
    else:
        out["caveats"].append("No independent failure labels exist for these samples, so detection accuracy and review effort are not measured.")
    if out.get("decision_reliability"):
        out["caveats"].append(
            "Decision reliability uses the all-episode verdict as reference and a small number of episodes; it compares decision rules, not models."
        )
    out["caveats"].append("Human review time and inter-rater agreement require the reviewer study (docs/REVIEWER_STUDY_PROTOCOL.md).")
    with open(rdir / "results" / "baseline_comparison.json", "w") as f:
        json.dump(_jsonable(out), f, indent=1)
    return out
