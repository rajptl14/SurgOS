"""Run-level aggregation with episode-cluster statistics, paired model comparisons and
detector evaluation against independent labels."""

from __future__ import annotations

import itertools
from collections import Counter, defaultdict

import numpy as np

from surgos.experiment.config import ExperimentConfig
from surgos.failures.detectors import CATEGORIES
from surgos.failures.evaluation import evaluate_detections
from surgos.stats.compat import check_compatibility
from surgos.stats.inference import (
    cluster_bootstrap,
    composition_check,
    holm,
    paired_comparison,
    ranking_consistency,
    variance_components,
)

PRIMARY_METRICS = ["fds_mean_l1", "mean_ssim", "mean_psnr", "gatc", "tcd_px", "arc", "arc_trimmed", "traj_mean_drift_px", "presence_recall", "n_failures"]


def _metric_specs():
    from surgos.experiment.runner import SCALAR_SPECS

    return {k: {"higher_is_better": v[0], "origin": v[1]} for k, v in SCALAR_SPECS.items()}


def _interval(vals, clusters, strata, cfg: ExperimentConfig, n_boot=None):
    return cluster_bootstrap(
        vals, clusters, strata if cfg.stats.stratify_by_dataset else None, n_boot=n_boot or cfg.stats.n_boot, level=cfg.stats.level, seed=cfg.stats.seed
    ).to_dict()


def _horizon(details: list[dict], key_fn, cfg: ExperimentConfig) -> dict:
    """Per-frame mean with episode-cluster percentile band; frames where < 3 episodes contribute get no band."""
    series = []
    for r in details:
        v = key_fn(r)
        if v is not None:
            series.append((r["episode_key"], r["dataset"], np.array([np.nan if x is None else x for x in v], float)))
    if not series:
        return {"available": False}
    L = max(len(s[2]) for s in series)
    mean, lo, hi, n = [], [], [], []
    for t in range(L):
        vals = [s[2][t] for s in series if t < len(s[2])]
        cl = [s[0] for s in series if t < len(s[2])]
        st = [s[1] for s in series if t < len(s[2])]
        iv = cluster_bootstrap(
            vals,
            cl,
            st if cfg.stats.stratify_by_dataset else None,
            n_boot=cfg.stats.horizon_n_boot,
            level=cfg.stats.level,
            seed=cfg.stats.seed,
            method="percentile",
        )
        mean.append(iv.estimate)
        lo.append(iv.lo)
        hi.append(iv.hi)
        n.append(iv.n_clusters)
    return {"available": True, "frame_index_offset": 1, "mean": mean, "lo": lo, "hi": hi, "n_episodes": n}


def _pf(path: list[str]):
    """Accessor for a nested per-frame array inside a sample's metrics (None if absent)."""

    def get(row: dict):
        cur = row.get("metrics", {})
        for p in path:
            if not isinstance(cur, dict) or p not in cur:
                return None
            cur = cur[p]
        return cur

    return get


def summarize(rows: list[dict], cf_rows: list[dict], cfg: ExperimentConfig, signatures: dict, details: list[dict] | None = None) -> dict:
    specs = _metric_specs()
    models = sorted({r["model"] for r in rows})
    per_model = {}
    notes = []
    for m in models:
        mr = [r for r in rows if r["model"] == m]
        ok = [r for r in mr if r["status"] == "ok"]
        entry: dict = {
            "n_samples": len(mr),
            "n_ok": len(ok),
            "n_errors": len(mr) - len(ok),
            "errors": [{"sample_id": r["sample_id"], "error": r.get("error")} for r in mr if r["status"] != "ok"],
            "n_episodes": len({r["episode_key"] for r in ok}),
            "datasets": sorted({r["dataset"] for r in ok}),
            "embodiments": sorted({r["embodiment"] for r in ok}),
            "synthetic": any(r["synthetic"] for r in mr),
            "checkpoint_id": mr[0].get("checkpoint_id") if mr else None,
        }
        mets = {}
        for k in specs:
            vals = [r["scalars"].get(k) for r in ok]
            avail = [v for v in vals if v is not None]
            iv = _interval([np.nan if v is None else v for v in vals], [r["episode_key"] for r in ok], [r["dataset"] for r in ok], cfg)
            reasons = Counter()
            if len(avail) < len(ok):
                key = {
                    "gatc": "gatc",
                    "tcd_px": "tcd",
                    "arc": "arc",
                    "arc_trimmed": "arc",
                    "arc_gain": "arc",
                    "arc_gt_reference": "arc",
                    "traj_mean_drift_px": "trajectory",
                    "presence_recall": "trajectory",
                    "presence_precision": "trajectory",
                }.get(k)
                if key:
                    for r in ok:
                        if r["scalars"].get(k) is None:
                            reasons[str(r["availability"].get(key, "unavailable"))[:160]] += 1
            mets[k] = {**iv, "n_available": len(avail), "n_total": len(ok), "unavailable_reasons": dict(reasons)}
        entry["metrics"] = mets
        for group in ("dataset", "embodiment"):
            g = {}
            for gv in sorted({r[group] for r in ok}):
                sub = [r for r in ok if r[group] == gv]
                g[gv] = {
                    k: cluster_bootstrap(
                        [np.nan if r["scalars"].get(k) is None else r["scalars"][k] for r in sub],
                        [r["episode_key"] for r in sub],
                        n_boot=min(cfg.stats.n_boot, 1000),
                        level=cfg.stats.level,
                        seed=cfg.stats.seed,
                    ).to_dict()
                    for k in PRIMARY_METRICS
                }
                g[gv]["_n_episodes"] = len({r["episode_key"] for r in sub})
            entry[f"per_{group}"] = g
        entry["horizon"] = {
            "l1": _horizon(ok, _pf(["fidelity", "per_frame", "l1"]), cfg),
            "ssim": _horizon(ok, _pf(["fidelity", "per_frame", "ssim"]), cfg),
            "psnr": _horizon(ok, _pf(["fidelity", "per_frame", "psnr"]), cfg),
            "gatc": _horizon(ok, _pf(["gatc", "per_frame"]), cfg),
            "tcd_px": _horizon(ok, _pf(["tcd", "per_frame"]), cfg),
            "drift_px": {**_horizon(ok, _pf(["trajectory", "drift_per_frame"]), cfg), "frame_index_offset": 0},
        }
        entry["variance_components"] = {
            k: variance_components([np.nan if r["scalars"].get(k) is None else r["scalars"][k] for r in ok], [r["episode_key"] for r in ok])
            for k in ("fds_mean_l1", "arc", "gatc", "tcd_px")
        }
        entry["composition"] = {
            k: composition_check([np.nan if r["scalars"].get(k) is None else r["scalars"][k] for r in ok], [r["dataset"] for r in ok])
            for k in ("fds_mean_l1", "arc")
        }
        # failures
        cats = Counter()
        hist = defaultdict(int)
        max_frames = max((r.get("frames", 0) for r in ok), default=0)
        for r in ok:
            for d in r["failures"]:
                cats[d["category"]] += 1
                for f in range(d["frame_start"], d["frame_end"] + 1):
                    hist[f] += 1
        entry["failures"] = {
            "total": sum(cats.values()),
            "per_category": {c: cats.get(c, 0) for c in CATEGORIES if c != "perturbation_failure"},
            "samples_with_failures": sum(1 for r in ok if r["failures"]),
            "frame_histogram": [hist.get(f, 0) for f in range(max_frames)],
            "basis": "heuristic candidate indicators (not validated clinical hazards)",
        }
        labeled = {r["sample_id"]: r["labels"] for r in ok if r.get("labels")}
        if labeled:
            dets = {r["sample_id"]: r["failures"] for r in ok}
            entry["detection_eval"] = evaluate_detections(dets, labeled, tolerance=cfg.failures.label_tolerance_frames)
            entry["detection_eval"]["label_sources"] = sorted({r["labels"]["source"] for r in ok if r.get("labels")})
        # counterfactual
        mcf = [c for c in cf_rows if c["model"] == m]
        if mcf:
            verdicts = Counter()
            per_pert: dict = defaultdict(lambda: defaultdict(list))
            for c in mcf:
                for res in c["results"]:
                    verdicts[res["verdict"]] += 1
                    pp = per_pert[res["cf_id"]]
                    pp["episode"].append(c["episode_key"])
                    pp["dataset"].append(c["dataset"])
                    pp["separability"].append(np.nan if res["separability"] is None else res["separability"])
                    pp["locality"].append(np.nan if res["locality"] is None else res["locality"])
                    pp["carc"].append(res["carc"]["carc"] if res["carc"].get("available") else np.nan)
                    pp["carc_gain"].append(res["carc"]["gain"] if res["carc"].get("available") else np.nan)
                    pp["divergence"].append(np.nan if res["between_same_seed"] is None else res["between_same_seed"])
                    pp["verdicts"].append(res["verdict"])
            entry["counterfactual"] = {
                "n_episodes": len(mcf),
                "generated_by": sorted({g for c in mcf for g in c["generated_by"]}),
                "verdict_counts": dict(verdicts),
                "per_perturbation": {
                    cf: {
                        **{
                            k: cluster_bootstrap(v[k], v["episode"], n_boot=min(cfg.stats.n_boot, 1000), level=cfg.stats.level, seed=cfg.stats.seed).to_dict()
                            for k in ("separability", "locality", "carc", "carc_gain", "divergence")
                        },
                        "verdicts": dict(Counter(v["verdicts"])),
                    }
                    for cf, v in sorted(per_pert.items())
                },
                "dose_response_rho": cluster_bootstrap(
                    [c["dose_response"].get("spearman_rho", np.nan) if c["dose_response"].get("available") else np.nan for c in mcf],
                    [c["episode_key"] for c in mcf],
                    n_boot=min(cfg.stats.n_boot, 1000),
                    seed=cfg.stats.seed,
                ).to_dict(),
                "perturbation_failures": Counter(d["evidence"]["underlying_category"] for c in mcf for d in c["failures"]),
            }
        # runtime
        stage = defaultdict(float)
        for r in mr:
            for k, v in r.get("timing_s", {}).items():
                stage[k] += v
        frames = sum(r.get("frames", 0) for r in ok)
        entry["runtime"] = {
            "per_stage_s": dict(stage),
            "total_s": stage.get("total", 0.0),
            "frames_evaluated": frames,
            "frames_per_s": frames / stage["total"] if stage.get("total") else None,
            "peak_rss_mb": max((r.get("rss_mb", 0) for r in mr), default=None),
            "counterfactual_s": sum(c.get("timing_s", 0) for c in mcf),
            "note": "CPU wall-clock of SurgOS evaluation only (excludes model inference)",
        }
        per_model[m] = entry

    # paired comparisons between models (same episodes)
    paired = []
    for a, b in itertools.combinations(models, 2):
        compat = check_compatibility(
            {"synthetic": per_model[a]["synthetic"], "signature": signatures.get(a, {})},
            {"synthetic": per_model[b]["synthetic"], "signature": signatures.get(b, {})},
        )
        # pair on (episode, seed); seeds are averaged within episode inside paired_comparison
        ra = {f"{r['episode_key']}|{r['seed']}": r for r in rows if r["model"] == a and r["status"] == "ok"}
        rb = {f"{r['episode_key']}|{r['seed']}": r for r in rows if r["model"] == b and r["status"] == "ok"}
        clusters = {sid: r["episode_key"] for sid, r in {**ra, **rb}.items()}
        strata = {r["episode_key"]: r["dataset"] for r in {**ra, **rb}.values()}
        comps = {}
        for k in PRIMARY_METRICS:
            comps[k] = paired_comparison(
                {s: r["scalars"].get(k) for s, r in ra.items()},
                {s: r["scalars"].get(k) for s, r in rb.items()},
                clusters,
                strata if cfg.stats.stratify_by_dataset else None,
                n_boot=cfg.stats.n_boot,
                seed=cfg.stats.seed,
                higher_is_better=specs[k]["higher_is_better"],
            )
        adj = holm({k: c.get("p_sign_flip") for k, c in comps.items() if c.get("available")})
        for k, c in comps.items():
            if c.get("available"):
                c["p_sign_flip_holm"] = adj.get(k)
        paired.append({"a": a, "b": b, "compatibility": compat, "metrics": comps, "family": "Holm across metrics within this model pair"})

    rank = {}
    for k in ("fds_mean_l1", "arc", "gatc", "tcd_px"):
        gm = {}
        for m in models:
            pdct = per_model[m]["per_dataset"]
            gm[m] = {d: v[k]["estimate"] for d, v in pdct.items() if v[k]["estimate"] is not None}
        if specs[k]["higher_is_better"] is not None:
            rank[k] = ranking_consistency(gm, specs[k]["higher_is_better"])
    if any(per_model[m]["synthetic"] for m in models):
        notes.append("This run includes SYNTHETIC bundles; results verify implementation only and are not model results.")
    return {
        "models": models,
        "synthetic": any(per_model[m]["synthetic"] for m in models),
        "metric_specs": specs,
        "per_model": per_model,
        "paired": paired,
        "ranking_consistency": rank,
        "signatures": signatures,
        "stats_config": cfg.stats.model_dump(),
        "notes": notes,
    }
