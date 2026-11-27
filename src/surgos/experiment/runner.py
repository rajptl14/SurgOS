"""Experiment runner: evaluates every sample of every bundle, runs counterfactual analysis per
episode, aggregates with episode-level statistics and writes a fully self-describing run directory.

Run directory::

    <output_root>/<run_id>/
        manifest.json          config, config hash, environment, input hashes, timings, status
        config.json            resolved experiment configuration
        results/samples.jsonl  one line per (model, sample): scalars, availability, failures
        results/details/<model>/<sample>.json   full per-frame / per-step detail
        results/counterfactual.json             per (model, episode) sensitivity results
        results/summary.json                    aggregates, CIs, paired comparisons, detection P/R/F1
        results/results.csv                     flat scalar table
"""

from __future__ import annotations

import csv
import json
import os
import re
import time
import traceback
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields
from pathlib import Path

import numpy as np
import psutil

from surgos import __version__
from surgos.counterfactual import (
    PerturbationSpec,
    SensitivityThresholds,
    dose_response,
    sensitivity_analysis,
)
from surgos.experiment.config import ExperimentConfig
from surgos.experiment.provenance import environment_record, now_iso
from surgos.failures.detectors import FailureConfig, counterfactual_failures, run_detectors
from surgos.io.actions import ActionSequence, load_actions, validate_actions
from surgos.io.bundle import Bundle, SampleRecord, load_bundle
from surgos.io.video import align_pair, file_sha256, read_video
from surgos.metrics.arc import ARCConfig, compute_arc
from surgos.metrics.fidelity import compute_fidelity
from surgos.metrics.tools import GATCConfig, TCDConfig, compute_gatc, compute_tcd
from surgos.metrics.tracking import trajectory_analysis
from surgos.segmentation import HeuristicColorSegmenter, MaskSet, SegmentationUnavailable, load_masks


def _slug(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "-", s).strip("-").lower()[:40] or "run"


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if np.isfinite(f) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _failure_cfg(cfg: ExperimentConfig) -> FailureConfig:
    names = {f.name for f in fields(FailureConfig)}
    unknown = set(cfg.failures.params) - names
    if unknown:
        raise ValueError(f"unknown failure detector parameters: {sorted(unknown)}")
    return FailureConfig(**cfg.failures.params)


# ----------------------------------------------------------------------
# segmentation resolution
# ----------------------------------------------------------------------
def resolve_masks(bundle: Bundle, s: SampleRecord, which: str, video: np.ndarray, cfg: ExperimentConfig, rel: str | None = None) -> tuple[MaskSet | None, str]:
    mode = cfg.segmentation.mode
    if mode == "none":
        return None, "segmentation disabled in configuration"
    if mode == "provided":
        path = rel if rel is not None else (s.masks_gt if which == "gt" else s.masks_pred)
        if path is None:
            return None, f"no {which} instrument masks provided in bundle"
        try:
            ms = load_masks(bundle.path(path), source=s.segmentation_source)
        except SegmentationUnavailable as e:
            return None, str(e)
        if video.shape[0] > ms.T or ms.labels.shape[1:] != video.shape[1:3]:
            return None, f"{which} masks shape {ms.labels.shape} incompatible with video {video.shape[:3]}"
        return ms.slice(0, video.shape[0]), "ok"
    if mode == "heuristic":
        try:
            seg = HeuristicColorSegmenter(allow_heuristic=cfg.segmentation.allow_heuristic and bundle.synthetic)
        except SegmentationUnavailable as e:
            return None, str(e) + (" (heuristic segmentation is refused for non-synthetic bundles)" if not bundle.synthetic else "")
        return seg.segment(video), "ok"
    if mode == "sam3":  # pragma: no cover - requires Medical-SAM3 weights
        from surgos.segmentation import MedicalSAM3Segmenter

        try:
            seg = MedicalSAM3Segmenter(cfg.segmentation.sam3_checkpoint or "", cfg.segmentation.sam3_prompt, cfg.segmentation.sam3_score_threshold)
        except SegmentationUnavailable as e:
            return None, str(e)
        return seg.segment(video), "ok"
    return None, f"unknown segmentation mode {mode}"


# ----------------------------------------------------------------------
# per-sample evaluation
# ----------------------------------------------------------------------
SCALAR_SPECS = {
    # name: (higher_is_better, origin)
    "fds_mean_l1": (False, "upstream"),
    "mean_ssim": (True, "upstream"),
    "mean_psnr": (True, "established"),
    "l1_slope": (False, "upstream"),
    "l1_early_c1": (False, "upstream"),
    "l1_mid_c2c3": (False, "upstream"),
    "l1_late_c4c6": (False, "upstream"),
    "gatc": (True, "upstream"),
    "tcd_px": (False, "upstream"),
    "arc": (True, "surgos"),
    "arc_trimmed": (True, "surgos"),
    "arc_gain": (None, "surgos"),
    "arc_gt_reference": (True, "surgos"),
    "traj_mean_drift_px": (False, "surgos"),
    "presence_recall": (True, "surgos"),
    "presence_precision": (True, "surgos"),
    "n_failures": (False, "surgos"),
}


def evaluate_sample(bundle_root: str, sample_id: str, cfg_dict: dict) -> dict:
    cfg = ExperimentConfig.model_validate(cfg_dict)
    bundle = load_bundle(bundle_root, check_files=False)
    s = bundle.sample(sample_id)
    proc = psutil.Process(os.getpid())
    timing: dict[str, float] = {}
    t0 = time.perf_counter()
    out: dict = {
        "model": bundle.model.get("name"),
        "checkpoint_id": bundle.model.get("checkpoint_id"),
        "bundle_id": bundle.bundle_id,
        "sample_id": s.sample_id,
        "dataset": s.dataset,
        "procedure": s.procedure,
        "embodiment": s.embodiment,
        "episode_id": s.episode_id,
        "episode_key": s.episode_key,
        "seed": s.seed,
        "synthetic": bundle.synthetic,
        "status": "ok",
        "availability": {},
    }
    try:
        gt = read_video(bundle.path(s.gt_video), cfg.cache_dir)
        pred = read_video(bundle.path(s.pred_video), cfg.cache_dir)
        gt, pred, align = align_pair(gt, pred)
        out["alignment"] = align
        out["frames"] = int(gt.shape[0])
        out["resolution"] = [int(gt.shape[1]), int(gt.shape[2])]
        timing["decode"] = time.perf_counter() - t0

        # actions
        t = time.perf_counter()
        seq = None
        try:
            seq = bundle.load_actions(s)
        except Exception as e:  # invalid inputs are reported, not fatal
            out["action_validation"] = {"ok": False, "errors": [f"failed to load actions: {e}"], "warnings": [], "info": {}}
        if seq is not None:
            rep = validate_actions(seq, gt.shape[0])
            out["action_validation"] = rep.to_dict()
            if not rep.ok:
                seq = None
            elif seq.n + 1 > gt.shape[0]:
                seq = ActionSequence(seq.values[: gt.shape[0] - 1], seq.embodiment, seq.space, seq.stats, seq.chunk_size, seq.action_lag)
        elif "action_validation" not in out:
            out["action_validation"] = {"ok": False, "errors": [], "warnings": ["no actions in bundle"], "info": {}}
        timing["actions"] = time.perf_counter() - t

        # masks
        t = time.perf_counter()
        mg, why_g = resolve_masks(bundle, s, "gt", gt, cfg)
        mp, why_p = resolve_masks(bundle, s, "pred", pred, cfg)
        out["segmentation"] = {
            "gt": mg.provenance() if mg else {"unavailable": why_g},
            "pred": mp.provenance() if mp else {"unavailable": why_p},
            "mode": cfg.segmentation.mode,
        }
        timing["segmentation"] = time.perf_counter() - t

        m: dict = {}
        if cfg.metrics.fidelity.enabled:
            t = time.perf_counter()
            m["fidelity"] = compute_fidelity(gt, pred, l1_threshold=cfg.metrics.fidelity.l1_threshold)
            timing["fidelity"] = time.perf_counter() - t
        if cfg.metrics.gatc.enabled:
            t = time.perf_counter()
            if mg is not None:
                gc = GATCConfig(**cfg.metrics.gatc.model_dump(exclude={"enabled"}))
                m["gatc"] = compute_gatc(gt[1:], pred[1:], [mg.unified(i) for i in range(1, mg.T)], gc)
            else:
                m["gatc"] = {"available": False, "reason": why_g}
            timing["gatc"] = time.perf_counter() - t
        if cfg.metrics.tcd.enabled:
            t = time.perf_counter()
            if mg is not None and mp is not None:
                tc = TCDConfig(**cfg.metrics.tcd.model_dump(exclude={"enabled"}))
                m["tcd"] = compute_tcd([mg.instances(i) for i in range(1, mg.T)], [mp.instances(i) for i in range(1, mp.T)], gt.shape[1], gt.shape[2], tc)
            else:
                m["tcd"] = {"available": False, "reason": why_g if mg is None else why_p}
            timing["tcd"] = time.perf_counter() - t
        if cfg.metrics.tracking.enabled:
            t = time.perf_counter()
            if mg is not None and mp is not None:
                m["trajectory"] = trajectory_analysis(mg, mp, cfg.metrics.tracking.min_area_px, cfg.metrics.tracking.max_jump_px)
            else:
                m["trajectory"] = {"available": False, "reason": why_g if mg is None else why_p}
            timing["tracking"] = time.perf_counter() - t
        if cfg.metrics.arc.enabled:
            t = time.perf_counter()
            ac = ARCConfig(**cfg.metrics.arc.model_dump(exclude={"enabled"}), seed=cfg.seed)
            arc, _, _, _ = compute_arc(seq, mg, mp, ac, calibration=s.calibration, arm_track_map=s.arm_track_map)
            m["arc"] = arc
            timing["arc"] = time.perf_counter() - t
        out["metrics"] = m

        if cfg.failures.enabled:
            t = time.perf_counter()
            dets, avail = run_detectors(s.sample_id, gt, pred, m.get("fidelity"), m.get("gatc"), m.get("trajectory"), m.get("arc"), _failure_cfg(cfg))
            out["failures"] = [d.to_dict() for d in dets]
            out["detector_availability"] = avail
            timing["failures"] = time.perf_counter() - t
        else:
            out["failures"] = []

        if s.labels is not None and bundle.path(s.labels).exists():
            with open(bundle.path(s.labels)) as f:
                lab = json.load(f)
            out["labels"] = {
                "source": lab.get("source"),
                "events": lab.get("events", []),
                "exclude_categories": lab.get("exclude_categories", []),
                "systematic": lab.get("systematic", {}),
            }

        out["scalars"] = _scalars(m, out["failures"])
        for k, v in m.items():
            out["availability"][k] = "ok" if v.get("available", True) else v.get("reason", "unavailable")
    except Exception as e:
        out["status"] = "error"
        out["error"] = f"{type(e).__name__}: {e}"
        out["traceback"] = traceback.format_exc()
        out.setdefault("scalars", {})
        out.setdefault("failures", [])
    timing["total"] = time.perf_counter() - t0
    out["timing_s"] = timing
    out["rss_mb"] = proc.memory_info().rss / 2**20
    return _jsonable(out)


def _scalars(m: dict, failures: list) -> dict:
    f = m.get("fidelity") or {}
    pc = f.get("per_chunk_l1") or {}
    g = m.get("gatc") or {}
    tc = m.get("tcd") or {}
    tr = m.get("trajectory") or {}
    a = m.get("arc") or {}
    pres = tr.get("presence") or {}
    return {
        "fds_mean_l1": f.get("fds_mean_l1"),
        "mean_ssim": f.get("mean_ssim"),
        "mean_psnr": f.get("mean_psnr"),
        "l1_slope": f.get("l1_slope"),
        "l1_early_c1": pc.get("early_c1"),
        "l1_mid_c2c3": pc.get("mid_c2c3"),
        "l1_late_c4c6": pc.get("late_c4c6"),
        "gatc": g.get("score") if g.get("available") else None,
        "tcd_px": tc.get("score") if tc.get("available") else None,
        "arc": a.get("arc") if a.get("available") else None,
        "arc_trimmed": a.get("arc_trimmed") if a.get("available") else None,
        "arc_gain": a.get("gain") if a.get("available") else None,
        "arc_gt_reference": a.get("arc_gt_reference") if a.get("available") else None,
        "traj_mean_drift_px": tr.get("mean_drift_px") if tr.get("available") else None,
        "presence_recall": pres.get("recall"),
        "presence_precision": pres.get("precision"),
        "n_failures": len(failures),
    }


# ----------------------------------------------------------------------
# counterfactual stage (per model x episode)
# ----------------------------------------------------------------------
def evaluate_counterfactuals(bundle_root: str, episode_key: str, cfg_dict: dict) -> dict | None:
    cfg = ExperimentConfig.model_validate(cfg_dict)
    bundle = load_bundle(bundle_root, check_files=False)
    samples = [s for s in bundle.samples if s.episode_key == episode_key]
    if not any(s.counterfactuals for s in samples):
        return None
    t0 = time.perf_counter()
    ref = samples[0]
    gt = read_video(bundle.path(ref.gt_video), cfg.cache_dir)
    base_videos, base_masks, cf_videos, cf_masks, cf_actions, specs = {}, {}, defaultdict(dict), defaultdict(dict), {}, {}
    for s in samples:
        seed = s.seed if s.seed is not None else 0
        pv = read_video(bundle.path(s.pred_video), cfg.cache_dir)
        _, pv, _ = align_pair(gt, pv)
        base_videos[seed] = pv
        mp, _ = resolve_masks(bundle, s, "pred", pv, cfg)
        if mp is not None:
            base_masks[seed] = mp
        for c in s.counterfactuals:
            cv = read_video(bundle.path(c.pred_video), cfg.cache_dir)
            cs = c.seed if c.seed is not None else seed
            cf_videos[c.cf_id][cs] = cv
            masks_rel = str(Path(c.pred_video).parent / "masks.npz")
            if cfg.segmentation.mode == "provided" and bundle.path(masks_rel).exists():
                cm, _ = resolve_masks(bundle, s, "pred", cv, cfg, rel=masks_rel)
            elif cfg.segmentation.mode != "provided":
                cm, _ = resolve_masks(bundle, s, "pred", cv, cfg)
            else:
                cm = None
            if cm is not None:
                cf_masks[c.cf_id][cs] = cm
            specs[c.cf_id] = PerturbationSpec.from_dict(c.perturbation)
            if c.actions and c.cf_id not in cf_actions:
                vals = load_actions(bundle.path(c.actions))
                base = bundle.load_actions(ref)
                cf_actions[c.cf_id] = ActionSequence(
                    vals, ref.embodiment, base.space if base else ref.action_space, base.stats if base else None, action_lag=ref.action_lag
                )  # type: ignore[arg-type]
    base_actions = bundle.load_actions(ref)
    mg, _ = resolve_masks(bundle, ref, "gt", gt, cfg)
    first_seed = sorted(base_videos)[0]
    model, gt_tracks = None, []
    if base_actions is not None and mg is not None and first_seed in base_masks:
        ac = ARCConfig(**cfg.metrics.arc.model_dump(exclude={"enabled"}), seed=cfg.seed)
        _, model, gt_tracks, _ = compute_arc(base_actions, mg, base_masks[first_seed], ac, calibration=ref.calibration, arm_track_map=ref.arm_track_map)
    th = SensitivityThresholds(**cfg.metrics.counterfactual.model_dump(exclude={"enabled"}))
    results, cf_dets = [], []
    for cf_id in sorted(cf_videos):
        r = sensitivity_analysis(
            specs[cf_id], base_videos, cf_videos[cf_id], base_masks, cf_masks.get(cf_id), model, base_actions, cf_actions.get(cf_id), gt_tracks, th
        )
        results.append(r)
        if cfg.failures.enabled:
            for seed, v in cf_videos[cf_id].items():
                if seed in base_videos:
                    sid = next((s.sample_id for s in samples if (s.seed or 0) == seed), ref.sample_id)
                    cf_dets += [d.to_dict() for d in counterfactual_failures(sid, cf_id, base_videos[seed], v, _failure_cfg(cfg))]
    return _jsonable(
        {
            "model": bundle.model.get("name"),
            "bundle_id": bundle.bundle_id,
            "episode_key": episode_key,
            "dataset": ref.dataset,
            "embodiment": ref.embodiment,
            "synthetic": bundle.synthetic,
            "generated_by": sorted({c.generated_by for s in samples for c in s.counterfactuals}),
            "seeds": sorted(base_videos),
            "response_model": model.to_dict() if model else None,
            "results": [r.to_dict() for r in results],
            "dose_response": dose_response(results),
            "failures": cf_dets,
            "timing_s": time.perf_counter() - t0,
        }
    )


# ----------------------------------------------------------------------
# orchestration
# ----------------------------------------------------------------------
def _signature(bundle: Bundle, rows: list[dict], cfg: ExperimentConfig) -> dict:
    ok = [r for r in rows if r.get("status") == "ok"]
    return {
        "metric_config_hash": cfg.metric_config_hash(),
        "episode_keys": sorted({r["episode_key"] for r in ok}),
        "datasets": sorted({r["dataset"] for r in ok}),
        "embodiments": sorted({r["embodiment"] for r in ok}),
        "seeds": sorted({r["seed"] for r in ok if r.get("seed") is not None}),
        "horizons": sorted({r["frames"] for r in ok}),
        "resolutions": sorted({tuple(r["resolution"]) for r in ok}),
        "preprocessing": "native resolution; no resizing; frame 0 = conditioning frame",
        "segmentation_sources": sorted({str(r["segmentation"]["gt"].get("source", "none")) for r in ok}),
    }


def run_experiment(cfg: ExperimentConfig, progress=None, run_id: str | None = None) -> Path:
    started = time.perf_counter()
    created = now_iso()
    rid = run_id or f"{time.strftime('%Y%m%d-%H%M%S')}-{_slug(cfg.name)}-{cfg.config_hash()[:6]}"
    rdir = Path(cfg.output_root) / rid
    (rdir / "results" / "details").mkdir(parents=True, exist_ok=True)
    if cfg.cache_dir is None:
        cfg = cfg.model_copy(update={"cache_dir": str(Path(cfg.output_root) / ".cache")})
    with open(rdir / "config.json", "w") as f:
        json.dump(cfg.model_dump(), f, indent=2)
    manifest = {
        "run_id": rid,
        "name": cfg.name,
        "description": cfg.description,
        "created": created,
        "status": "running",
        "config_hash": cfg.config_hash(),
        "metric_config_hash": cfg.metric_config_hash(),
        "seed": cfg.seed,
        "environment": environment_record(),
        "inputs": [],
    }
    _write_json(rdir / "manifest.json", manifest)

    bundles = [load_bundle(b) for b in cfg.bundles]
    names = [b.model.get("name") for b in bundles]
    if len(set(names)) != len(names):
        raise ValueError(f"model names must be unique across bundles: {names}")
    tasks = []
    for b in bundles:
        ss = [
            s
            for s in b.samples
            if (not cfg.filters.datasets or s.dataset in cfg.filters.datasets) and (not cfg.filters.embodiments or s.embodiment in cfg.filters.embodiments)
        ]
        if cfg.filters.max_samples_per_bundle:
            ss = ss[: cfg.filters.max_samples_per_bundle]
        inp = {
            "bundle_id": b.bundle_id,
            "bundle_path": str(b.root.resolve()),
            "model": b.model,
            "synthetic": b.synthetic,
            "provenance": b.provenance,
            "bundle_json_sha256": file_sha256(b.root / "bundle.json"),
            "n_samples": len(ss),
        }
        if cfg.hash_inputs:
            hashes = {}
            for s in ss:
                for attr in ("gt_video", "pred_video", "actions", "masks_gt", "masks_pred", "labels"):
                    rel = getattr(s, attr)
                    if rel is not None:
                        p = b.path(rel)
                        key = str(p.resolve())
                        if key not in hashes and p.is_file():
                            hashes[key] = file_sha256(p)
            inp["file_sha256"] = hashes
        manifest["inputs"].append(inp)
        tasks += [(str(b.root), s.sample_id) for s in ss]

    cfg_dict = cfg.model_dump()
    rows: list[dict] = []
    if cfg.workers > 1:
        with ProcessPoolExecutor(max_workers=cfg.workers) as ex:
            futs = [ex.submit(evaluate_sample, br, sid, cfg_dict) for br, sid in tasks]
            for i, fu in enumerate(futs):
                rows.append(fu.result())
                if progress:
                    progress("samples", i + 1, len(tasks))
    else:
        for i, (br, sid) in enumerate(tasks):
            rows.append(evaluate_sample(br, sid, cfg_dict))
            if progress:
                progress("samples", i + 1, len(tasks))

    # counterfactuals
    cf_rows = []
    if cfg.metrics.counterfactual.enabled:
        cf_tasks = []
        for b in bundles:
            keys = sorted({s.episode_key for s in b.samples if s.counterfactuals})
            cf_tasks += [(str(b.root), k) for k in keys]
        for i, (br, k) in enumerate(cf_tasks):
            r = evaluate_counterfactuals(br, k, cfg_dict)
            if r is not None:
                cf_rows.append(r)
            if progress:
                progress("counterfactuals", i + 1, len(cf_tasks))

    # write per-sample results
    lean_rows = []
    for r in rows:
        ddir = rdir / "results" / "details" / _slug(r["model"] or "model")
        ddir.mkdir(parents=True, exist_ok=True)
        _write_json(ddir / f"{r['sample_id']}.json", r)
        lean = {k: v for k, v in r.items() if k not in ("metrics", "traceback")}
        lean["detail_path"] = str((ddir / f"{r['sample_id']}.json").relative_to(rdir))
        lean_rows.append(lean)
    with open(rdir / "results" / "samples.jsonl", "w") as f:
        for r in lean_rows:
            f.write(json.dumps(r) + "\n")
    _write_json(rdir / "results" / "counterfactual.json", cf_rows)

    from surgos.experiment.aggregate import summarize

    signatures = {b.model.get("name"): _signature(b, [r for r in rows if r["bundle_id"] == b.bundle_id], cfg) for b in bundles}
    summary = summarize(rows, cf_rows, cfg, signatures)
    _write_json(rdir / "results" / "summary.json", summary)
    _write_csv(rdir / "results" / "results.csv", rows)

    manifest.update(
        {
            "status": "complete" if all(r["status"] == "ok" for r in rows) else "complete_with_errors",
            "finished": now_iso(),
            "wall_time_s": time.perf_counter() - started,
            "n_samples": len(rows),
            "n_errors": sum(r["status"] != "ok" for r in rows),
            "n_counterfactual_episodes": len(cf_rows),
            "models": names,
            "synthetic": any(b.synthetic for b in bundles),
            "all_synthetic": all(b.synthetic for b in bundles),
            "signatures": signatures,
            "surgos_version": __version__,
        }
    )
    _write_json(rdir / "manifest.json", manifest)
    return rdir


def _write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(_jsonable(obj), f, indent=1)
    os.replace(tmp, path)


def _write_csv(path: Path, rows: list[dict]) -> None:
    keys = list(SCALAR_SPECS)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "checkpoint_id", "synthetic", "dataset", "embodiment", "episode_id", "seed", "sample_id", "status", "frames", *keys])
        for r in rows:
            sc = r.get("scalars", {})
            w.writerow(
                [
                    r.get("model"),
                    r.get("checkpoint_id"),
                    r.get("synthetic"),
                    r.get("dataset"),
                    r.get("embodiment"),
                    r.get("episode_id"),
                    r.get("seed"),
                    r.get("sample_id"),
                    r.get("status"),
                    r.get("frames"),
                    *[sc.get(k) for k in keys],
                ]
            )
