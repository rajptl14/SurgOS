"""Visual-fidelity metrics: FDS (upstream definition), SSIM, PSNR, horizon analysis.

FDS / SSIM follow ``compute_frame_decay`` in upstream
``scripts/cosmos_h_surgical_simulator_quant_eval.py`` exactly (frames normalized to
[-1, 1], conditioning frame 0 excluded, SSIM with ``data_range=2`` and ``channel_axis=2``).
Parity is enforced by ``tests/test_baseline_parity.py``, which executes the upstream
function itself. PSNR and the horizon/divergence analysis are SurgOS additions built on
established definitions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats as sstats
from skimage.metrics import structural_similarity

# Upstream per-chunk phases (frame indices *after* dropping the conditioning frame).
UPSTREAM_CHUNK_SIZE = 12
UPSTREAM_CHUNK_RANGES = {
    "early_c1": (0, 12),
    "mid_c2c3": (12, 36),
    "late_c4c6": (36, 72),
}


def _norm(v: np.ndarray) -> np.ndarray:
    return v.astype(np.float32) / 127.5 - 1.0


def per_frame_l1(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """L1_t for t = 1..T-1 on [-1, 1]-normalized frames (upstream FDS per-frame term)."""
    T = min(gt.shape[0], pred.shape[0])
    g, p = _norm(gt[:T]), _norm(pred[:T])
    return np.array([float(np.mean(np.abs(p[t] - g[t]))) for t in range(1, T)], dtype=np.float64)


def per_frame_ssim(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    T = min(gt.shape[0], pred.shape[0])
    g, p = _norm(gt[:T]), _norm(pred[:T])
    return np.array(
        [float(structural_similarity(p[t], g[t], data_range=2.0, channel_axis=2)) for t in range(1, T)],
        dtype=np.float64,
    )


PSNR_CAP_DB = 100.0


def per_frame_psnr(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """PSNR (dB) on uint8 [0, 255], t = 1..T-1. Identical frames are capped at PSNR_CAP_DB."""
    T = min(gt.shape[0], pred.shape[0])
    out = []
    for t in range(1, T):
        mse = float(np.mean((gt[t].astype(np.float64) - pred[t].astype(np.float64)) ** 2))
        out.append(PSNR_CAP_DB if mse <= 1e-10 else min(PSNR_CAP_DB, 10.0 * np.log10(255.0**2 / mse)))
    return np.asarray(out, dtype=np.float64)


def chunk_summary(values: np.ndarray, ranges: dict[str, tuple[int, int]], reducer=np.mean) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for name, (s, e) in ranges.items():
        sl = values[s:e]
        sl = sl[np.isfinite(sl)]
        out[name] = float(reducer(sl)) if sl.size else None
    return out


@dataclass
class TrendResult:
    slope: float | None
    lo: float | None
    hi: float | None
    increasing: bool  # CI excludes zero on the positive side

    def to_dict(self) -> dict:
        return {"slope": self.slope, "ci_lo": self.lo, "ci_hi": self.hi, "significant_increase": self.increasing}


def theil_sen_trend(y: np.ndarray, alpha: float = 0.95) -> TrendResult:
    """Robust per-frame trend of an error curve (Theil-Sen slope with its rank-based CI).

    Used to characterise progressive divergence within ONE episode; it is a descriptive
    statistic of a single autocorrelated series and is not a population-level test.
    """
    y = np.asarray(y, dtype=np.float64)
    m = np.isfinite(y)
    if m.sum() < 4:
        return TrendResult(None, None, None, False)
    x = np.arange(y.size)[m]
    res = sstats.theilslopes(y[m], x, alpha=alpha)
    return TrendResult(float(res.slope), float(res.low_slope), float(res.high_slope), bool(res.low_slope > 0))


def horizon_crossing(values: np.ndarray, threshold: float, sustain: int = 3) -> int | None:
    """First generated-frame index t (0-based, after the context frame) where ``values`` exceeds
    ``threshold`` for ``sustain`` consecutive frames; None if never."""
    run = 0
    for t, v in enumerate(values):
        run = run + 1 if (np.isfinite(v) and v > threshold) else 0
        if run >= sustain:
            return t - sustain + 1
    return None


def compute_fidelity(
    gt: np.ndarray,
    pred: np.ndarray,
    chunk_ranges: dict[str, tuple[int, int]] | None = None,
    l1_threshold: float | None = 0.3,
) -> dict:
    """All frame-level fidelity measures for one aligned (gt, pred) pair."""
    ranges = chunk_ranges or UPSTREAM_CHUNK_RANGES
    l1 = per_frame_l1(gt, pred)
    ssim = per_frame_ssim(gt, pred)
    psnr = per_frame_psnr(gt, pred)
    slope_np = float(np.polyfit(np.arange(l1.size), l1, 1)[0]) if l1.size > 1 else None
    return {
        # --- upstream-equivalent scalars (FDS) ---
        "fds_mean_l1": float(np.mean(l1)) if l1.size else None,
        "fds_std_l1": float(np.std(l1)) if l1.size else None,
        "mean_ssim": float(np.mean(ssim)) if ssim.size else None,
        "std_ssim": float(np.std(ssim)) if ssim.size else None,
        "l1_slope": slope_np,  # upstream: np.polyfit degree-1 slope
        "per_chunk_l1": chunk_summary(l1, ranges),
        "per_chunk_ssim": chunk_summary(ssim, ranges),
        # --- SurgOS additions ---
        "mean_psnr": float(np.mean(psnr)) if psnr.size else None,
        "per_chunk_psnr": chunk_summary(psnr, ranges),
        "l1_trend": theil_sen_trend(l1).to_dict(),
        "l1_horizon_crossing": horizon_crossing(l1, l1_threshold) if l1_threshold is not None else None,
        "l1_threshold": l1_threshold,
        "num_frames": int(l1.size),
        "per_frame": {"l1": l1.tolist(), "ssim": ssim.tolist(), "psnr": psnr.tolist()},
    }
