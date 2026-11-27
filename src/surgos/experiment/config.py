"""Experiment configuration (validated with pydantic, serialised verbatim into every run)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FidelityCfg(_Strict):
    enabled: bool = True
    l1_threshold: float | None = 0.3


class GATCCfg(_Strict):
    enabled: bool = True
    k_translation_px: int = 3
    dilate_radius_px: int = 10
    min_mask_pixels: int = 50
    use_gradient_mag: bool = False


class TCDCfg(_Strict):
    enabled: bool = True
    min_instance_area_px: int = 50
    D_miss_mode: Literal["half_diag", "diag", "custom"] = "half_diag"
    D_miss_custom: float = 0.0


class TrackingCfg(_Strict):
    enabled: bool = True
    min_area_px: int = 50
    max_jump_px: float = 60.0


class ARCCfg(_Strict):
    enabled: bool = True
    action_lag: int | None = None
    max_lag: int = 3
    min_transitions: int = 8
    min_r2: float = 0.25
    min_expected_px: float = 0.5
    direction_tau_px: float = 0.5
    max_area_change: float = 0.4
    n_boot: int = 300


class CounterfactualCfg(_Strict):
    enabled: bool = True
    separable: float = 1.5
    insensitive: float = 1.2
    coherent_carc: float = 0.5
    incoherent_carc: float = 0.2
    local: float = 1.2


class MetricsCfg(_Strict):
    fidelity: FidelityCfg = Field(default_factory=FidelityCfg)
    gatc: GATCCfg = Field(default_factory=GATCCfg)
    tcd: TCDCfg = Field(default_factory=TCDCfg)
    tracking: TrackingCfg = Field(default_factory=TrackingCfg)
    arc: ARCCfg = Field(default_factory=ARCCfg)
    counterfactual: CounterfactualCfg = Field(default_factory=CounterfactualCfg)


class FailuresCfg(_Strict):
    enabled: bool = True
    params: dict = Field(default_factory=dict)  # overrides for surgos.failures.detectors.FailureConfig
    label_tolerance_frames: int = 2


class SegmentationCfg(_Strict):
    mode: Literal["provided", "heuristic", "sam3", "none"] = "provided"
    allow_heuristic: bool = False
    sam3_checkpoint: str | None = None
    sam3_prompt: str = "surgical tool"
    sam3_score_threshold: float = 0.3


class StatsCfg(_Strict):
    n_boot: int = 2000
    level: float = 0.95
    seed: int = 0
    stratify_by_dataset: bool = True
    horizon_n_boot: int = 300


class FiltersCfg(_Strict):
    datasets: list[str] = Field(default_factory=list)
    embodiments: list[str] = Field(default_factory=list)
    max_samples_per_bundle: int | None = None


class ExperimentConfig(_Strict):
    name: str
    description: str = ""
    bundles: list[str]
    output_root: str = "runs"
    metrics: MetricsCfg = Field(default_factory=MetricsCfg)
    failures: FailuresCfg = Field(default_factory=FailuresCfg)
    segmentation: SegmentationCfg = Field(default_factory=SegmentationCfg)
    stats: StatsCfg = Field(default_factory=StatsCfg)
    filters: FiltersCfg = Field(default_factory=FiltersCfg)
    workers: int = 1
    seed: int = 0
    hash_inputs: bool = True
    cache_dir: str | None = None

    @field_validator("bundles")
    @classmethod
    def _nonempty(cls, v):
        if not v:
            raise ValueError("at least one bundle is required")
        return v

    def metric_config_hash(self) -> str:
        """Hash of everything that changes metric values (not paths/names)."""
        payload = {"metrics": self.metrics.model_dump(), "failures": self.failures.model_dump(), "segmentation_mode": self.segmentation.mode}
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]

    def config_hash(self) -> str:
        return hashlib.sha256(json.dumps(self.model_dump(), sort_keys=True).encode()).hexdigest()[:16]


def load_config(path: str | Path) -> ExperimentConfig:
    p = Path(path)
    with open(p) as f:
        data = yaml.safe_load(f) if p.suffix in (".yml", ".yaml") else json.load(f)
    cfg = ExperimentConfig.model_validate(data)
    # resolve bundle paths relative to the config file
    base = p.parent
    cfg.bundles = [str((base / b).resolve()) if not Path(b).is_absolute() else b for b in cfg.bundles]
    if not Path(cfg.output_root).is_absolute() and "output_root" in data:
        cfg.output_root = str((base / cfg.output_root).resolve())
    return cfg
