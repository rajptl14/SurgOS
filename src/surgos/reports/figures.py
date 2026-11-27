"""Publication-quality figures from run results (matplotlib, Agg). Saved as PNG + PDF."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PALETTE = ["#2f5d8a", "#c0612b", "#4f8a3a", "#8a3a7a", "#6b6b6b", "#b0902a", "#2a8a86"]

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
    }
)


def _save(fig, out: Path, name: str) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    png, pdf = out / f"{name}.png", out / f"{name}.pdf"
    fig.savefig(png)
    fig.savefig(pdf)
    plt.close(fig)
    return {"png": str(png), "pdf": str(pdf)}


def horizon_figure(summary: dict, out: Path, key: str = "l1", ylabel: str = "Per-frame L1 ([-1,1] scale)") -> dict | None:
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    any_ = False
    for i, m in enumerate(summary["models"]):
        h = summary["per_model"][m].get("horizon", {}).get(key, {})
        if not h.get("available"):
            continue
        any_ = True
        off = h.get("frame_index_offset", 1)
        x = np.arange(len(h["mean"])) + off
        mean = np.array([np.nan if v is None else v for v in h["mean"]], float)
        lo = np.array([np.nan if v is None else v for v in h["lo"]], float)
        hi = np.array([np.nan if v is None else v for v in h["hi"]], float)
        c = PALETTE[i % len(PALETTE)]
        ax.plot(x, mean, color=c, lw=1.6, label=m)
        ax.fill_between(x, lo, hi, color=c, alpha=0.15, lw=0)
    if not any_:
        plt.close(fig)
        return None
    for b in range(13, int(ax.get_xlim()[1]) + 1, 12):
        ax.axvline(b - 0.5, color="#999", lw=0.6, ls=":")
    ax.set_xlabel("Predicted frame index (dotted: autoregressive chunk boundaries)")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=7)
    ax.set_title(f"Horizon degradation, {key} (mean, 95% episode-cluster bootstrap band)")
    return _save(fig, out, f"horizon_{key}")


def metric_bars(summary: dict, out: Path, metrics=("fds_mean_l1", "mean_ssim", "gatc", "tcd_px", "arc", "traj_mean_drift_px")) -> dict | None:
    ms = summary["models"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(2.0 * len(metrics), 2.6))
    for ax, k in zip(np.atleast_1d(axes), metrics):
        for i, m in enumerate(ms):
            iv = summary["per_model"][m]["metrics"].get(k, {})
            est = iv.get("estimate")
            if est is None:
                ax.text(i, 0, "n/a", ha="center", va="bottom", fontsize=7, color="#888")
                continue
            lo, hi = iv.get("lo"), iv.get("hi")
            ax.bar(i, est, color=PALETTE[i % len(PALETTE)], width=0.65)
            if lo is not None and hi is not None:
                ax.errorbar(i, est, yerr=[[est - lo], [hi - est]], color="k", lw=0.8, capsize=2)
        spec = summary["metric_specs"].get(k, {})
        arrow = "↑" if spec.get("higher_is_better") else ("↓" if spec.get("higher_is_better") is False else "")
        ax.set_title(f"{k} {arrow}", fontsize=8)
        ax.set_xticks(range(len(ms)))
        ax.set_xticklabels([m.replace("SYNTHETIC-", "S-") for m in ms], rotation=45, ha="right", fontsize=7)
    fig.suptitle("Episode-level metrics (mean of episode means, 95% CI)", fontsize=9, y=1.04)
    return _save(fig, out, "metric_bars")


def failure_figure(summary: dict, out: Path) -> dict | None:
    ms = summary["models"]
    cats = sorted({c for m in ms for c, v in summary["per_model"][m]["failures"]["per_category"].items()})
    if not cats:
        return None
    fig, ax = plt.subplots(figsize=(6.0, 2.8))
    w = 0.8 / max(1, len(ms))
    for i, m in enumerate(ms):
        pc = summary["per_model"][m]["failures"]["per_category"]
        n = max(1, summary["per_model"][m]["n_ok"])
        ax.bar(np.arange(len(cats)) + i * w, [pc.get(c, 0) / n for c in cats], width=w, color=PALETTE[i % len(PALETTE)], label=m)
    ax.set_xticks(np.arange(len(cats)) + 0.4 - w / 2)
    ax.set_xticklabels([c.replace("_", " ") for c in cats], rotation=35, ha="right", fontsize=7)
    ax.set_ylabel("Candidate detections per sample")
    ax.legend(fontsize=7)
    ax.set_title("Heuristic failure indicators by category")
    return _save(fig, out, "failures_by_category")


def counterfactual_figure(summary: dict, out: Path) -> dict | None:
    ms = [m for m in summary["models"] if summary["per_model"][m].get("counterfactual")]
    if not ms:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for i, m in enumerate(ms):
        pp = summary["per_model"][m]["counterfactual"]["per_perturbation"]
        cfs = list(pp)
        sep = [pp[c]["separability"]["estimate"] for c in cfs]
        carc = [pp[c]["carc"]["estimate"] for c in cfs]
        x = np.arange(len(cfs)) + i * 0.8 / len(ms)
        axes[0].bar(x, [np.nan if v is None else v for v in sep], width=0.8 / len(ms), color=PALETTE[i % len(PALETTE)], label=m)
        axes[1].bar(x, [np.nan if v is None else v for v in carc], width=0.8 / len(ms), color=PALETTE[i % len(PALETTE)], label=m)
        for ax in axes:
            ax.set_xticks(np.arange(len(cfs)) + 0.4 - 0.4 / len(ms))
            ax.set_xticklabels(cfs, rotation=40, ha="right", fontsize=7)
    axes[0].axhline(1.0, color="#999", lw=0.8, ls="--")
    axes[0].set_title("Separability CS (1 = seed noise)")
    axes[1].axhline(0.0, color="#999", lw=0.8)
    axes[1].set_title("Differential ARC (cARC)")
    axes[1].set_ylim(-1.05, 1.05)
    axes[0].legend(fontsize=6)
    return _save(fig, out, "counterfactual")


def make_all(summary: dict, out: Path) -> dict:
    figs = {}
    for k, lab in (("l1", "Per-frame L1 ([-1,1] scale)"), ("ssim", "SSIM"), ("tcd_px", "TCD (px)"), ("drift_px", "Tool drift (px)")):
        f = horizon_figure(summary, out, k, lab)
        if f:
            figs[f"horizon_{k}"] = f
    for name, fn in (("metric_bars", metric_bars), ("failures", failure_figure), ("counterfactual", counterfactual_figure)):
        f = fn(summary, out)
        if f:
            figs[name] = f
    return figs
