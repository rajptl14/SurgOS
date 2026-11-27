"""Reproduce the published SYNTHETIC reference results and compare against `reference_results.json`.

`surgos reproduce` rebuilds the synthetic benchmark from its fixed seed, re-runs the full evaluation and
the baseline comparison, extracts the headline numbers and checks each against the shipped reference
within an explicit tolerance. Tolerances allow for platform-level differences in the bundled video
encoder and floating-point libraries; everything else is seeded.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

REFERENCE = Path(__file__).parent / "reference_results.json"  # synthetic self-test reference
REFERENCE_OPENH = Path(__file__).parent / "reference_openh.json"  # real-data (Open-H) reference

HEADLINE_METRICS = [
    "fds_mean_l1",
    "mean_ssim",
    "mean_psnr",
    "l1_early_c1",
    "l1_mid_c2c3",
    "l1_late_c4c6",
    "gatc",
    "tcd_px",
    "arc",
    "arc_trimmed",
    "traj_mean_drift_px",
]
TOL = {
    "fds_mean_l1": 0.005,
    "mean_ssim": 0.01,
    "mean_psnr": 0.3,
    "l1_early_c1": 0.005,
    "l1_mid_c2c3": 0.005,
    "l1_late_c4c6": 0.005,
    "gatc": 0.02,
    "tcd_px": 1.0,
    "arc": 0.05,
    "arc_trimmed": 0.05,
    "traj_mean_drift_px": 1.0,
    "f1": 0.08,
}


def extract(run_dir: str | Path) -> dict:
    rd = Path(run_dir)
    s = json.loads((rd / "results" / "summary.json").read_text())
    b = json.loads((rd / "results" / "baseline_comparison.json").read_text())
    out = {"models": {}}
    for m, e in s["per_model"].items():
        bm = b["per_model"][m]
        ag = (bm.get("detection_vs_labels") or {}).get("event_level_category_agnostic")
        out["models"][m] = {
            "metrics": {k: e["metrics"][k]["estimate"] for k in HEADLINE_METRICS},
            "parity_all_agree": bm["parity"]["samples_all_agree"] == bm["n_samples"],
            "n_samples": bm["n_samples"],
            "surgos_event_f1": ag["surgos"]["f1"] if ag else None,
            "baseline_event_f1": ag["baseline_upstream_l1"]["f1"] if ag else None,
            "failures_per_category": e["failures"]["per_category"],
            "cf_verdicts": e.get("counterfactual", {}).get("verdict_counts", {}),
        }
    return out


def compare(observed: dict, reference: dict) -> dict:
    checks = []

    def add(name, ok, obs, ref, tol=None):
        checks.append({"check": name, "ok": bool(ok), "observed": obs, "reference": ref, "tolerance": tol})

    for m, ref in reference["models"].items():
        obs = observed["models"].get(m)
        if obs is None:
            add(f"{m}: present", False, None, "present")
            continue
        add(f"{m}: shared metrics identical to NVIDIA code", obs["parity_all_agree"], obs["parity_all_agree"], True)
        add(f"{m}: sample count", obs["n_samples"] == ref["n_samples"], obs["n_samples"], ref["n_samples"])
        for k, rv in ref["metrics"].items():
            ov = obs["metrics"].get(k)
            ok = (ov is None and rv is None) or (ov is not None and rv is not None and math.isfinite(ov) and abs(ov - rv) <= TOL[k])
            add(f"{m}: {k}" + (" (unavailable in both)" if ov is None and rv is None else ""), ok, ov, rv, TOL[k] if rv is not None else None)
        for k in ("surgos_event_f1", "baseline_event_f1"):
            ov, rv = obs.get(k), ref.get(k)
            if rv is None and ov is None:
                continue  # no independent labels in this dataset
            add(f"{m}: {k}", ov is not None and rv is not None and abs(ov - rv) <= TOL["f1"], ov, rv, TOL["f1"])
    return {"passed": all(c["ok"] for c in checks), "n_checks": len(checks), "n_failed": sum(not c["ok"] for c in checks), "checks": checks}


def write_reference(run_dir: str | Path, path: Path = REFERENCE, notice: str | None = None) -> Path:
    data = extract(run_dir)
    data["notice"] = notice or "SYNTHETIC benchmark reference (implementation verification only; not results of any real model)."
    path.write_text(json.dumps(data, indent=1))
    return path
