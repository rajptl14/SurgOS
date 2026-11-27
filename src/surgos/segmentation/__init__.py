"""Surgical-instrument mask providers.

SurgOS never silently substitutes a generic detector for validated surgical-instrument
segmentation. Every :class:`MaskSet` carries a ``source`` and a ``validated`` flag:

* ``labels``: masks supplied by the researcher (annotations or an external model);
                          validity is the researcher's responsibility and is recorded as given.
* ``medical-sam3``: the Medical-SAM3 adapter used by the upstream evaluation (requires
                          the CholecSeg8k fine-tuned checkpoint; unverified in this repo's CI).
* ``synthetic-oracle``: exact masks emitted by the SurgOS synthetic renderer.
* ``heuristic-color``: a colour-threshold segmenter for SYNTHETIC videos only. It refuses to
                          run unless ``allow_heuristic=True`` and is flagged ``validated=False``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


class SegmentationUnavailable(RuntimeError):
    """Raised when no suitable instrument segmentation exists for an analysis."""


@dataclass
class MaskSet:
    labels: np.ndarray  # (T, H, W) int, 0 = background, k > 0 = instance id
    source: str
    validated: bool
    consistent_ids: bool = False  # True if instance ids are temporally consistent (tracks)

    def __post_init__(self) -> None:
        if self.labels.ndim != 3:
            raise ValueError(f"mask labels must be (T, H, W); got {self.labels.shape}")

    @property
    def T(self) -> int:
        return int(self.labels.shape[0])

    def unified(self, t: int) -> np.ndarray:
        return (self.labels[t] > 0).astype(np.uint8)

    def instance_ids(self, t: int) -> list[int]:
        return [int(i) for i in np.unique(self.labels[t]) if i > 0]

    def instances(self, t: int) -> list[np.ndarray]:
        return [(self.labels[t] == i).astype(np.uint8) for i in self.instance_ids(t)]

    def slice(self, start: int, stop: int | None = None) -> MaskSet:
        return MaskSet(self.labels[start:stop], self.source, self.validated, self.consistent_ids)

    def provenance(self) -> dict:
        return {"source": self.source, "validated": self.validated, "consistent_ids": self.consistent_ids}


def load_masks(path: str | Path, source: str | None = None, validated: bool = True) -> MaskSet:
    """Load instance masks from ``.npz`` (``labels`` (T,H,W) or ``masks`` (T,N,H,W) binary) or ``.npy``."""
    p = Path(path)
    if not p.exists():
        raise SegmentationUnavailable(f"mask file not found: {p}")
    meta_source, meta_valid, consistent = source, validated, False
    if p.suffix == ".npz":
        with np.load(p, allow_pickle=False) as z:
            if "labels" in z:
                labels = z["labels"].astype(np.int32)
            elif "masks" in z:
                m = z["masks"] > 0
                labels = np.zeros((m.shape[0], m.shape[2], m.shape[3]), dtype=np.int32)
                for i in range(m.shape[1]):
                    labels[m[:, i] & (labels == 0)] = i + 1
            else:
                raise SegmentationUnavailable(f"{p}: expected 'labels' or 'masks' array")
            if "source" in z and meta_source is None:
                meta_source = str(z["source"])
            if "validated" in z:
                meta_valid = bool(z["validated"]) and validated
            if "consistent_ids" in z:
                consistent = bool(z["consistent_ids"])
    elif p.suffix == ".npy":
        labels = np.load(p).astype(np.int32)
    else:
        raise SegmentationUnavailable(f"unsupported mask format {p.suffix}")
    return MaskSet(labels, meta_source or "labels", meta_valid, consistent)


def save_masks(path: str | Path, ms: MaskSet) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        p,
        labels=ms.labels.astype(np.uint8 if ms.labels.max() < 256 else np.int32),
        source=np.array(ms.source),
        validated=np.array(ms.validated),
        consistent_ids=np.array(ms.consistent_ids),
    )
    return p


class HeuristicColorSegmenter:
    """Colour-threshold instrument segmenter for SurgOS SYNTHETIC videos only.

    Synthetic instruments are rendered as low-saturation grey/metal objects on saturated
    tissue-like backgrounds; thresholding saturation isolates them. This is NOT a surgical
    instrument segmentation model and must not be used on real surgical video.
    """

    source = "heuristic-color"

    def __init__(self, allow_heuristic: bool = False, max_saturation: int = 50, min_value: int = 60, min_area: int = 30):
        if not allow_heuristic:
            raise SegmentationUnavailable("HeuristicColorSegmenter is only for synthetic validation; pass allow_heuristic=True explicitly")
        self.max_s, self.min_v, self.min_area = max_saturation, min_value, min_area

    def segment(self, video: np.ndarray) -> MaskSet:
        labels = np.zeros(video.shape[:3], dtype=np.int32)
        for t, fr in enumerate(video):
            hsv = cv2.cvtColor(fr, cv2.COLOR_RGB2HSV)
            m = ((hsv[..., 1] <= self.max_s) & (hsv[..., 2] >= self.min_v)).astype(np.uint8)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            n, lab, st, _ = cv2.connectedComponentsWithStats(m)
            k = 0
            for i in range(1, n):
                if st[i, cv2.CC_STAT_AREA] >= self.min_area:
                    k += 1
                    labels[t][lab == i] = k
        return MaskSet(labels, self.source, validated=False, consistent_ids=False)


class MedicalSAM3Segmenter:  # pragma: no cover - requires Medical-SAM3 + GPU weights
    """Adapter mirroring upstream ``SAM3ToolSegmenter`` (same prompt / score threshold semantics).

    Requires ``sam3_inference`` (Medical-SAM3) on PYTHONPATH and a CholecSeg8k fine-tuned
    checkpoint, exactly as documented in upstream ``scripts/README_EVALUATION.md``.
    Not exercised in SurgOS CI (no weights available); see docs/VALIDATION_STATUS.md.
    """

    def __init__(self, checkpoint: str, prompt: str = "surgical tool", score_threshold: float = 0.3):
        try:
            from sam3_inference import SAM3Model  # type: ignore
        except ImportError as e:
            raise SegmentationUnavailable("sam3_inference (Medical-SAM3) is not importable; GATC/TCD/tracking require tool masks") from e
        if not Path(checkpoint).is_file():
            raise SegmentationUnavailable(f"Medical-SAM3 checkpoint not found: {checkpoint}")
        self.model = SAM3Model(checkpoint_path=checkpoint, confidence_threshold=0.1)
        self.model.load_model()
        if getattr(self.model, "processor", None) is None or not hasattr(self.model.processor, "set_text_prompt"):
            raise SegmentationUnavailable("Medical-SAM3 processor lacks set_text_prompt()")
        self.prompt, self.thr, self.ckpt = prompt, score_threshold, checkpoint
        self.source = f"medical-sam3:{Path(checkpoint).name}"

    def segment(self, video: np.ndarray) -> MaskSet:
        labels = np.zeros(video.shape[:3], dtype=np.int32)
        for t, fr in enumerate(video):
            state = self.model.encode_image(fr)
            ts = self.model.processor.set_text_prompt(self.prompt, state)
            masks, scores = ts.get("masks"), ts.get("scores")
            if masks is None or len(masks) == 0:
                continue
            m = masks.float().cpu().numpy() if hasattr(masks, "cpu") else np.asarray(masks)
            m = (m > 0).astype(np.uint8)
            if m.ndim == 2:
                m = m[None]
            if scores is not None and len(scores) == m.shape[0]:
                sc = scores.float().cpu().numpy() if hasattr(scores, "cpu") else np.asarray(scores)
                m = m[sc >= self.thr]
            for i, mi in enumerate(m):
                mi = np.squeeze(mi)
                labels[t][(mi > 0) & (labels[t] == 0)] = i + 1
        return MaskSet(labels, self.source, validated=True, consistent_ids=False)
