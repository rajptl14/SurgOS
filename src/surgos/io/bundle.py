"""SurgOS prediction bundles: the canonical on-disk unit of model outputs to be evaluated.

A bundle groups the predictions of ONE model/checkpoint over a set of episodes::

    <bundle>/bundle.json
    <bundle>/samples/<sample_id>/gt.mp4|.npy
    <bundle>/samples/<sample_id>/pred.mp4|.npy
    <bundle>/samples/<sample_id>/actions.npy            (optional, (N, 44))
    <bundle>/samples/<sample_id>/masks_gt.npz           (optional, key "labels": (T, H, W) instance ids)
    <bundle>/samples/<sample_id>/masks_pred.npz         (optional)
    <bundle>/samples/<sample_id>/cf/<cf_id>/pred.mp4    (optional counterfactual predictions)
    <bundle>/samples/<sample_id>/cf/<cf_id>/actions.npy

All relative paths in bundle.json are resolved against the bundle directory. ``synthetic``
is mandatory and propagated into every result, report and UI view.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from surgos import SCHEMA_VERSION
from surgos.embodiments import get_embodiment
from surgos.io.actions import ActionSequence, NormalizationStats, load_actions


class BundleError(ValueError):
    pass


@dataclass
class CounterfactualRecord:
    cf_id: str
    perturbation: dict  # serialized PerturbationSpec
    pred_video: str
    actions: str | None = None
    seed: int | None = None
    generated_by: str = "unknown"  # "cosmos" | "synthetic-renderer" | "import"


@dataclass
class SampleRecord:
    sample_id: str
    dataset: str
    embodiment: str
    episode_id: str
    gt_video: str
    pred_video: str
    procedure: str | None = None
    seed: int | None = None
    actions: str | None = None
    action_space: str = "normalized"
    stats: str | None = None  # path to stats_cosmos*.json OR embedded via stats_inline
    stats_inline: dict | None = None
    action_lag: int = 0
    masks_gt: str | None = None
    masks_pred: str | None = None
    segmentation_source: str | None = None  # provenance of masks, e.g. "medical-sam3:<ckpt>", "synthetic-oracle"
    labels: str | None = None  # independent failure annotations (json)
    calibration: dict | None = None  # optional camera model for robot->image projection
    arm_track_map: dict | None = None  # optional {arm: instance_id} for GT/pred masks
    fps: float = 10.0
    counterfactuals: list[CounterfactualRecord] = field(default_factory=list)
    extra: dict = field(default_factory=dict)

    @property
    def episode_key(self) -> str:
        """Cluster identifier for resampling: seeds of the same episode are NOT independent."""
        return f"{self.dataset}/{self.episode_id}"


@dataclass
class Bundle:
    root: Path
    bundle_id: str
    model: dict
    synthetic: bool
    samples: list[SampleRecord]
    provenance: dict = field(default_factory=dict)
    schema: str = SCHEMA_VERSION

    # ------------------------------------------------------------------
    def path(self, rel: str | None) -> Path | None:
        if rel is None:
            return None
        p = Path(rel)
        return p if p.is_absolute() else (self.root / p)

    def sample(self, sample_id: str) -> SampleRecord:
        for s in self.samples:
            if s.sample_id == sample_id:
                return s
        raise KeyError(sample_id)

    def load_actions(self, s: SampleRecord) -> ActionSequence | None:
        p = self.path(s.actions)
        if p is None:
            return None
        vals = load_actions(p)
        spec = get_embodiment(s.embodiment)
        stats = None
        if s.stats_inline is not None:
            stats = (
                NormalizationStats.from_dict(s.stats_inline)
                if "covered" in s.stats_inline
                else NormalizationStats.from_cosmos_stats(s.stats_inline, spec, source="inline")
            )
        elif s.stats is not None:
            stats = NormalizationStats.from_file(self.path(s.stats), spec)  # type: ignore[arg-type]
        return ActionSequence(vals, s.embodiment, s.action_space, stats, action_lag=s.action_lag)  # type: ignore[arg-type]

    def to_json(self) -> dict:
        return {
            "schema": self.schema,
            "bundle_id": self.bundle_id,
            "model": self.model,
            "synthetic": self.synthetic,
            "provenance": self.provenance,
            "samples": [asdict(s) for s in self.samples],
        }

    def save(self) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        out = self.root / "bundle.json"
        with open(out, "w") as f:
            json.dump(self.to_json(), f, indent=2, default=_json_default)
        return out


def _json_default(o: Any):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


_REQUIRED_SAMPLE = ("sample_id", "dataset", "embodiment", "episode_id", "gt_video", "pred_video")


def load_bundle(path: str | Path, check_files: bool = True) -> Bundle:
    p = Path(path)
    root = p.parent if p.is_file() else p
    meta = root / "bundle.json"
    if not meta.exists():
        raise BundleError(f"no bundle.json in {root}")
    with open(meta) as f:
        d = json.load(f)
    if d.get("schema") != SCHEMA_VERSION:
        raise BundleError(f"{meta}: unsupported schema {d.get('schema')!r} (expected {SCHEMA_VERSION})")
    if "synthetic" not in d:
        raise BundleError(f"{meta}: 'synthetic' flag is mandatory")
    samples = []
    seen = set()
    for i, sd in enumerate(d.get("samples", [])):
        missing = [k for k in _REQUIRED_SAMPLE if k not in sd]
        if missing:
            raise BundleError(f"{meta}: sample #{i} missing fields {missing}")
        if sd["sample_id"] in seen:
            raise BundleError(f"{meta}: duplicate sample_id {sd['sample_id']!r}")
        seen.add(sd["sample_id"])
        get_embodiment(sd["embodiment"])  # validates tag
        cfs = [CounterfactualRecord(**c) for c in sd.pop("counterfactuals", [])]
        sd["episode_id"] = str(sd["episode_id"])
        samples.append(SampleRecord(**sd, counterfactuals=cfs))
    b = Bundle(
        root=root,
        bundle_id=d["bundle_id"],
        model=d.get("model", {}),
        synthetic=bool(d["synthetic"]),
        samples=samples,
        provenance=d.get("provenance", {}),
    )
    if check_files:
        for s in b.samples:
            for attr in ("gt_video", "pred_video", "actions", "masks_gt", "masks_pred", "labels", "stats"):
                rel = getattr(s, attr)
                if rel is not None and not b.path(rel).exists():  # type: ignore[union-attr]
                    raise BundleError(f"sample {s.sample_id}: {attr} file not found: {b.path(rel)}")
    return b


# ----------------------------------------------------------------------
# Importers for upstream Cosmos-H-Surgical-Simulator outputs
# ----------------------------------------------------------------------
_OPEN_H_EP = re.compile(r"episode_(\d+)\.mp4$")
_QUANT_EP = re.compile(r"ep(\d+)_seed(\d+)\.mp4$")


def import_upstream_inference(
    save_root: str | Path,
    out_dir: str | Path,
    *,
    embodiment: str,
    dataset: str,
    model_name: str,
    checkpoint_id: str,
    procedure: str | None = None,
    seed: int | None = None,
    actions_dir: str | Path | None = None,
    stats_path: str | Path | None = None,
    fps: float = 10.0,
) -> Bundle:
    """Import outputs of upstream ``inference_open_h.py`` / ``inference_cmr.py``.

    Expects ``<save_root>/[<embodiment>/]{predicted,comparison}/episode_XXXX.mp4``. Ground truth
    is recovered from the LEFT half of ``comparison/`` videos (upstream writes GT|pred), so
    ``--save_comparison`` must have been used. Upstream does not save actions; pass
    ``actions_dir`` containing ``episode_XXXX.npy`` (normalized model-facing actions, e.g. exported
    with ``surgos.adapters.cosmos_runner``) to enable action-aware metrics.
    """
    from surgos.io.video import read_video, split_side_by_side, write_video

    root = Path(save_root)
    if (root / embodiment / "predicted").is_dir():
        root = root / embodiment
    pred_dir, cmp_dir = root / "predicted", root / "comparison"
    if not pred_dir.is_dir():
        raise BundleError(f"{pred_dir} not found (expected upstream inference output layout)")
    if not cmp_dir.is_dir():
        raise BundleError(f"{cmp_dir} not found: ground truth is only recoverable from comparison videos (re-run upstream inference with --save_comparison)")
    out = Path(out_dir)
    samples = []
    for f in sorted(pred_dir.glob("episode_*.mp4")):
        m = _OPEN_H_EP.search(f.name)
        if not m:
            continue
        ep = int(m.group(1))
        cmp = cmp_dir / f.name
        if not cmp.exists():
            continue
        pred = read_video(f)
        gt, _pred_from_cmp = split_side_by_side(read_video(cmp))
        T = min(len(gt), len(pred))
        sid = f"{dataset}-ep{ep:05d}" + (f"-s{seed}" if seed is not None else "")
        sdir = out / "samples" / sid
        write_video(sdir / "gt.npy", gt[:T])
        write_video(sdir / "pred.npy", pred[:T])
        rec = SampleRecord(
            sample_id=sid,
            dataset=dataset,
            embodiment=embodiment,
            episode_id=str(ep),
            gt_video=f"samples/{sid}/gt.npy",
            pred_video=f"samples/{sid}/pred.npy",
            procedure=procedure,
            seed=seed,
            fps=fps,
            extra={"source_pred": str(f), "source_comparison": str(cmp)},
        )
        if actions_dir is not None:
            ap = Path(actions_dir) / f"episode_{ep:04d}.npy"
            if ap.exists():
                np.save(sdir / "actions.npy", np.load(ap))
                rec.actions = f"samples/{sid}/actions.npy"
        if stats_path is not None:
            rec.stats = str(Path(stats_path).resolve())
        samples.append(rec)
    if not samples:
        raise BundleError(f"no importable episodes found under {root}")
    b = Bundle(
        root=out,
        bundle_id=f"{model_name}@{checkpoint_id}:{dataset}",
        model={"name": model_name, "checkpoint_id": checkpoint_id, "adapter": "import:upstream-inference"},
        synthetic=False,
        samples=samples,
        provenance={"imported_from": str(Path(save_root).resolve())},
    )
    b.save()
    return b


def import_upstream_quant_eval_videos(
    save_path: str | Path,
    out_dir: str | Path,
    *,
    checkpoint_label: str,
    embodiment: str = "cmr_versius",
    model_name: str = "cosmos-h-surgical-simulator",
    fps: float = 10.0,
) -> Bundle:
    """Import videos written by upstream ``cosmos_h_surgical_simulator_quant_eval.py --save_videos``.

    Layout: ``<save_path>/<label>/<dataset>/{generated,comparison}/ep#####_seed#.mp4``.
    """
    from surgos.io.video import read_video, split_side_by_side, write_video

    base = Path(save_path) / checkpoint_label
    if not base.is_dir():
        raise BundleError(f"{base} not found")
    out = Path(out_dir)
    samples = []
    for ds_dir in sorted(p for p in base.iterdir() if p.is_dir()):
        for f in sorted((ds_dir / "comparison").glob("ep*_seed*.mp4")):
            m = _QUANT_EP.search(f.name)
            if not m:
                continue
            ep, seed = int(m.group(1)), int(m.group(2))
            gt, pred = split_side_by_side(read_video(f))
            sid = f"{ds_dir.name}-ep{ep:05d}-s{seed}"
            sdir = out / "samples" / sid
            write_video(sdir / "gt.npy", gt)
            write_video(sdir / "pred.npy", pred)
            samples.append(
                SampleRecord(
                    sample_id=sid,
                    dataset=ds_dir.name,
                    procedure=ds_dir.name,
                    embodiment=embodiment,
                    episode_id=str(ep),
                    seed=seed,
                    gt_video=f"samples/{sid}/gt.npy",
                    pred_video=f"samples/{sid}/pred.npy",
                    fps=fps,
                    extra={"source_comparison": str(f)},
                )
            )
    if not samples:
        raise BundleError(f"no comparison videos found under {base}")
    b = Bundle(
        root=out,
        bundle_id=f"{model_name}@{checkpoint_label}",
        model={"name": model_name, "checkpoint_id": checkpoint_label, "adapter": "import:upstream-quant-eval"},
        synthetic=False,
        samples=samples,
        provenance={"imported_from": str(base.resolve())},
    )
    b.save()
    return b
