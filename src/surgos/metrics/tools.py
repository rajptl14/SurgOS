"""GT-Anchored Tool Consistency (GATC) and Tool Centroid Distance (TCD).

These metrics were defined by NVIDIA in ``scripts/cosmos_h_surgical_simulator_quant_eval.py``
(see ``scripts/README_EVALUATION.md``). SurgOS re-implements them so they can run without the
Cosmos/torch stack, with one change that does not alter results: shifted generated frames are
computed once per frame and reused across the temporal tolerance window (upstream recomputes
them for every GT frame). Exact numerical parity with the upstream functions is enforced by
``tests/test_baseline_parity.py``.

SurgOS additions: per-frame score curves and the per-frame tool-presence penalty ``p_t`` are
returned so the failure detectors can localise tool disappearance.

Both metrics REQUIRE tool masks. The masks' provenance must be recorded (see
``surgos.segmentation``); if none are available, the metrics return ``available=False``.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from surgos.metrics.fidelity import UPSTREAM_CHUNK_RANGES


@dataclass
class GATCConfig:
    k_translation_px: int = 3
    dilate_radius_px: int = 10
    time_tolerance: tuple[int, ...] = (-1, 0, 1)
    eps: float = 1e-6
    min_mask_pixels: int = 50
    use_gradient_mag: bool = False


@dataclass
class TCDConfig:
    min_instance_area_px: int = 50
    D_miss_mode: str = "half_diag"
    D_miss_custom: float = 0.0


def _to_gray_float(frame_rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0


def _grad_mag(gray01: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(gray01, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray01, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def dilate_mask(mask: np.ndarray, radius_px: int) -> np.ndarray:
    if radius_px <= 0:
        return mask.astype(bool)
    k = 2 * radius_px + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.dilate(mask.astype(np.uint8) * 255, kernel, iterations=1) > 0


def _masked_zncc(a: np.ndarray, b: np.ndarray, mask: np.ndarray, eps: float = 1e-6) -> float:
    if mask.sum() < 10:
        return float("nan")
    x = a[mask].astype(np.float32)
    y = b[mask].astype(np.float32)
    x = x - x.mean()
    y = y - y.mean()
    denom = (np.sqrt((x * x).mean()) * np.sqrt((y * y).mean())) + eps
    return float((x * y).mean() / denom)


def _shift_image(img: np.ndarray, dx: int, dy: int) -> np.ndarray:
    h, w = img.shape[:2]
    M = np.array([[1, 0, dx], [0, 1, dy]], dtype=np.float32)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _tool_presence_penalty(grad_gt: np.ndarray, grad_gen: np.ndarray, mask: np.ndarray, eps: float = 1e-6) -> float:
    if mask.sum() < 10:
        return float("nan")
    num = float(np.mean(grad_gen[mask]))
    den = float(np.mean(grad_gt[mask])) + eps
    if den <= 0:
        return 1.0
    return float(min(1.0, num / den))


def _chunk_nanmedian(values: np.ndarray, s: int, e: int) -> float | None:
    sl = values[s:e]
    if sl.size == 0 or np.all(np.isnan(sl)):
        return None
    return float(np.nanmedian(sl))


def compute_gatc(
    gt_frames: np.ndarray,
    gen_frames: np.ndarray,
    gt_masks: list[np.ndarray],
    cfg: GATCConfig | None = None,
    chunk_ranges: dict[str, tuple[int, int]] | None = None,
) -> dict:
    """GATC over the given frames. Callers pass frames[1:] (conditioning frame dropped), as upstream does."""
    cfg = cfg or GATCConfig()
    ranges = chunk_ranges or UPSTREAM_CHUNK_RANGES
    T = min(gt_frames.shape[0], gen_frames.shape[0], len(gt_masks))
    gt_repr, gen_repr, gt_grad, gen_grad = [], [], [], []
    for t in range(T):
        g_gt = _to_gray_float(gt_frames[t])
        g_gen = _to_gray_float(gen_frames[t])
        gt_repr.append(_grad_mag(g_gt) if cfg.use_gradient_mag else g_gt)
        gen_repr.append(_grad_mag(g_gen) if cfg.use_gradient_mag else g_gen)
        gt_grad.append(_grad_mag(g_gt))
        gen_grad.append(_grad_mag(g_gen))

    k = cfg.k_translation_px
    shifts = [(dx, dy) for dy in range(-k, k + 1) for dx in range(-k, k + 1)]  # same order as upstream
    shift_cache: dict[int, list[np.ndarray]] = {}

    def shifted(tt: int) -> list[np.ndarray]:
        if tt not in shift_cache:
            shift_cache[tt] = [_shift_image(gen_repr[tt], dx, dy) for dx, dy in shifts]
            # Bound memory: drop frames that can no longer be referenced.
            for old in [o for o in shift_cache if o < tt - 2 * max(abs(d) for d in cfg.time_tolerance) - 1]:
                del shift_cache[old]
        return shift_cache[tt]

    spt = np.full(T, np.nan, dtype=np.float32)
    presence = np.full(T, np.nan, dtype=np.float32)
    valid = np.zeros(T, dtype=bool)
    for t in range(T):
        m = dilate_mask(gt_masks[t].astype(bool), cfg.dilate_radius_px)
        if int(m.sum()) < cfg.min_mask_pixels:
            continue
        pt = _tool_presence_penalty(gt_grad[t], gen_grad[t], m, eps=cfg.eps)
        presence[t] = pt
        best = -np.inf
        for dt in cfg.time_tolerance:
            tt = t + dt
            if tt < 0 or tt >= T:
                continue
            for Ys in shifted(tt):
                s = _masked_zncc(gt_repr[t], Ys, m, eps=cfg.eps)
                if not math.isnan(s) and s > best:
                    best = s
        if best == -np.inf:
            continue
        spt[t] = float(best) * pt if not math.isnan(pt) else float("nan")
        valid[t] = True

    vals = spt[valid]
    score = float(np.nanmedian(vals)) if vals.size > 0 else float("nan")
    coverage = float(valid.mean()) * 100.0 if valid.size > 0 else 0.0
    return {
        "available": vals.size > 0,
        "score": None if math.isnan(score) else score,
        "coverage": coverage,
        "per_chunk": {c: _chunk_nanmedian(spt, s, e) for c, (s, e) in ranges.items()},
        "per_frame": [None if np.isnan(v) else float(v) for v in spt],
        "presence_per_frame": [None if np.isnan(v) else float(v) for v in presence],
        "config": asdict(cfg),
    }


def mask_centroid_xy(mask: np.ndarray) -> tuple[float, float] | None:
    m = (mask.astype(np.uint8) > 0).astype(np.uint8)
    if m.sum() == 0:
        return None
    M = cv2.moments(m, binaryImage=True)
    if M["m00"] == 0:
        return None
    return (float(M["m10"] / M["m00"]), float(M["m01"] / M["m00"]))


def extract_centroids(instance_masks, min_area_px: int = 50) -> np.ndarray:
    cs = []
    for m in instance_masks:
        if int((m > 0).sum()) < min_area_px:
            continue
        c = mask_centroid_xy(m)
        if c is not None:
            cs.append(c)
    return np.asarray(cs, dtype=np.float32) if cs else np.zeros((0, 2), dtype=np.float32)


def tcd_frame(C_gt: np.ndarray, C_gen: np.ndarray, D_miss: float) -> float:
    N = C_gt.shape[0]
    if N == 0:
        return float("nan")
    if C_gen.shape[0] == 0:
        return float(D_miss)
    diff = C_gt[:, None, :] - C_gen[None, :, :]
    D = np.sqrt(np.sum(diff * diff, axis=2)).astype(np.float32)
    r, c = linear_sum_assignment(D)
    return float((float(D[r, c].sum()) + (N - len(r)) * D_miss) / N)


def compute_tcd(
    gt_instance_masks: list[list[np.ndarray]],
    gen_instance_masks: list[list[np.ndarray]],
    H: int,
    W: int,
    cfg: TCDConfig | None = None,
    chunk_ranges: dict[str, tuple[int, int]] | None = None,
) -> dict:
    cfg = cfg or TCDConfig()
    ranges = chunk_ranges or UPSTREAM_CHUNK_RANGES
    T = min(len(gt_instance_masks), len(gen_instance_masks))
    diag = float(math.sqrt(H * H + W * W))
    if cfg.D_miss_mode == "diag":
        D_miss = diag
    elif cfg.D_miss_mode == "custom" and cfg.D_miss_custom > 0:
        D_miss = float(cfg.D_miss_custom)
    else:
        D_miss = 0.5 * diag
    per_frame = np.full(T, np.nan, dtype=np.float32)
    for t in range(T):
        per_frame[t] = tcd_frame(
            extract_centroids(gt_instance_masks[t], cfg.min_instance_area_px),
            extract_centroids(gen_instance_masks[t], cfg.min_instance_area_px),
            D_miss,
        )
    valid = ~np.isnan(per_frame)
    score = float(np.nanmedian(per_frame[valid])) if valid.any() else float("nan")
    return {
        "available": bool(valid.any()),
        "score": None if math.isnan(score) else score,
        "coverage": float(valid.mean()) * 100.0 if valid.size else 0.0,
        "per_chunk": {c: _chunk_nanmedian(per_frame, s, e) for c, (s, e) in ranges.items()},
        "per_frame": [None if np.isnan(v) else float(v) for v in per_frame],
        "D_miss": D_miss,
        "config": asdict(cfg),
        "units": "pixels (image space)",
    }
