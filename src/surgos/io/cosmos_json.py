"""Import results JSON written by upstream ``cosmos_h_surgical_simulator_quant_eval.py``.

The upstream JSON stores per-episode aggregated scores (per-frame curves are stripped by
``save_results_json._sanitise``) and checkpoint aggregates. SurgOS imports it as a read-only
"imported" run so upstream results can be browsed and compared next to SurgOS runs. Only the
scalars upstream computed are available; SurgOS-only metrics are marked unavailable, never filled.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

from surgos.experiment.config import ExperimentConfig
from surgos.experiment.provenance import environment_record, now_iso
from surgos.io.video import file_sha256


def _num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def parse_upstream_json(path: str | Path) -> dict:
    with open(path) as f:
        d = json.load(f)
    if "checkpoints" not in d or "metadata" not in d:
        raise ValueError(f"{path}: not an upstream quant-eval results file (missing 'checkpoints'/'metadata')")
    meta = d["metadata"]
    emb_by_ds = {}
    for ds in meta.get("datasets", []):
        emb_by_ds[ds.get("name")] = ds.get("embodiment") or ds.get("embodiment_tag")
    rows = []
    for ck in d["checkpoints"]:
        for ep in ck.get("episodes", []):
            fd = ep.get("frame_decay", {})
            pc = fd.get("per_chunk", {})
            g, t = ep.get("gatc", {}), ep.get("tcd", {})
            ds = ep.get("dataset_name")
            rows.append(
                {
                    "model": ck.get("label"),
                    "checkpoint_id": ck.get("label"),
                    "checkpoint_path": ck.get("path"),
                    "bundle_id": f"upstream-json:{ck.get('label')}",
                    "sample_id": f"{ds}-ep{ep.get('episode_id')}-s{ep.get('seed')}",
                    "dataset": ds,
                    "procedure": ds,
                    "embodiment": emb_by_ds.get(ds) or "cmr_versius",
                    "episode_id": str(ep.get("episode_id")),
                    "episode_key": f"{ds}/{ep.get('episode_id')}",
                    "seed": ep.get("seed"),
                    "synthetic": False,
                    "status": "ok",
                    "frames": (ep.get("num_frames") or 0),
                    "resolution": None,
                    "segmentation": {"gt": {"source": f"medical-sam3:{Path(str(meta.get('sam3_checkpoint') or 'unknown')).name}"}, "pred": {}},
                    "availability": {"arc": "not computed by upstream", "trajectory": "not computed by upstream"},
                    "scalars": {
                        "fds_mean_l1": _num(fd.get("mean_l1")),
                        "mean_ssim": _num(fd.get("mean_ssim")),
                        "l1_slope": _num(fd.get("l1_slope")),
                        "l1_early_c1": _num((pc.get("early_c1") or {}).get("l1")),
                        "l1_mid_c2c3": _num((pc.get("mid_c2c3") or {}).get("l1")),
                        "l1_late_c4c6": _num((pc.get("late_c4c6") or {}).get("l1")),
                        "gatc": _num(g.get("score")),
                        "tcd_px": _num(t.get("score")),
                        "mean_psnr": None,
                        "arc": None,
                        "arc_trimmed": None,
                        "arc_gain": None,
                        "arc_gt_reference": None,
                        "traj_mean_drift_px": None,
                        "presence_recall": None,
                        "presence_precision": None,
                        "n_failures": None,
                    },
                    "failures": [],
                    "timing_s": {},
                    "source": "upstream-json",
                }
            )
    return {"metadata": meta, "rows": rows, "aggregated": {ck.get("label"): ck.get("aggregated") for ck in d["checkpoints"]}}


def import_upstream_json(path: str | Path, output_root: str | Path, name: str | None = None) -> Path:
    from surgos.experiment.aggregate import summarize
    from surgos.experiment.runner import _write_json

    parsed = parse_upstream_json(path)
    rows = parsed["rows"]
    if not rows:
        raise ValueError(f"{path}: no episodes found")
    rid = f"{time.strftime('%Y%m%d-%H%M%S')}-upstream-json-{file_sha256(path)[:6]}"
    rdir = Path(output_root) / rid
    (rdir / "results").mkdir(parents=True, exist_ok=True)
    cfg = ExperimentConfig(name=name or f"Imported upstream results ({Path(path).name})", bundles=[str(path)], output_root=str(output_root))
    sigs = {}
    for m in sorted({r["model"] for r in rows}):
        mr = [r for r in rows if r["model"] == m]
        sigs[m] = {
            "metric_config_hash": "upstream-quant-eval",
            "episode_keys": sorted({r["episode_key"] for r in mr}),
            "datasets": sorted({r["dataset"] for r in mr}),
            "seeds": sorted({r["seed"] for r in mr if r["seed"] is not None}),
            "horizons": sorted({r["frames"] for r in mr}),
            "resolutions": "unknown (not recorded upstream)",
            "preprocessing": "upstream quant-eval",
            "segmentation_sources": sorted({r["segmentation"]["gt"]["source"] for r in mr}),
        }
    summary = summarize(rows, [], cfg, sigs)
    summary["imported_upstream_aggregates"] = parsed["aggregated"]
    summary["notes"].append("Imported from upstream quant-eval JSON: only upstream metrics are available; per-frame curves were not stored upstream.")
    _write_json(rdir / "results" / "summary.json", summary)
    with open(rdir / "results" / "samples.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    _write_json(rdir / "config.json", cfg.model_dump())
    _write_json(rdir / "results" / "counterfactual.json", [])
    _write_json(
        rdir / "manifest.json",
        {
            "run_id": rid,
            "name": cfg.name,
            "created": now_iso(),
            "finished": now_iso(),
            "status": "imported",
            "source": "upstream-json",
            "imported_file": str(Path(path).resolve()),
            "imported_sha256": file_sha256(path),
            "upstream_metadata": parsed["metadata"],
            "n_samples": len(rows),
            "n_errors": 0,
            "n_counterfactual_episodes": 0,
            "models": sorted({r["model"] for r in rows}),
            "synthetic": False,
            "all_synthetic": False,
            "signatures": sigs,
            "environment": environment_record(),
            "config_hash": cfg.config_hash(),
            "metric_config_hash": "upstream-quant-eval",
            "seed": None,
            "inputs": [],
            "wall_time_s": 0.0,
            "surgos_version": environment_record()["surgos_version"],
        },
    )
    return rdir
