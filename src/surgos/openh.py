"""Real-data evaluation on NVIDIA's public Open-H dataset without a GPU.

Clips are produced by `tools/openh_extract.py` with NVIDIA's own data pipeline (the exact 13-frame windows
and normalised 44-D actions Cosmos consumes). This module turns them into SurgOS bundles: the ground
truth, plus predictions from classical, action-blind REFERENCE PREDICTORS. These predictors are not world
models and not stand-ins for Cosmos; they are lower bounds that any useful world model must beat, and they
let SurgOS's full pipeline run on real surgical video on a CPU. Cosmos predictions for the same clips can be
added as another bundle once generated on a GPU (`surgos.adapters.cosmos`), and are then directly comparable
(same episodes, same frames, same actions).

Reference predictors (no access to any frame after the conditioning frame):

* ``hold``: every predicted frame equals the conditioning frame (a model that predicts no change).
* ``flow``: constant-velocity optical-flow extrapolation: dense Farnebäck flow from the frame one
  timestep before the conditioning frame to the conditioning frame, extrapolated linearly; frame t is the
  conditioning frame backward-warped by t·flow (border replicated).
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from surgos import __version__
from surgos.io.bundle import Bundle, SampleRecord
from surgos.io.video import write_video

PREDICTORS = {
    "hold": "Reference predictor: hold last frame (action-blind, predicts no change)",
    "flow": "Reference predictor: constant-velocity optical-flow extrapolation (action-blind)",
}


def predict_hold(gt: np.ndarray, history: np.ndarray) -> np.ndarray:
    return np.repeat(gt[:1], gt.shape[0], axis=0)


def predict_flow(gt: np.ndarray, history: np.ndarray) -> np.ndarray:
    cond = gt[0]
    g0 = cv2.cvtColor(history, cv2.COLOR_RGB2GRAY)
    g1 = cv2.cvtColor(cond, cv2.COLOR_RGB2GRAY)
    flow = cv2.calcOpticalFlowFarneback(g0, g1, None, 0.5, 4, 21, 3, 7, 1.5, 0)  # history -> cond, px per timestep
    H, W = cond.shape[:2]
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    out = np.empty_like(gt)
    out[0] = cond
    for t in range(1, gt.shape[0]):
        out[t] = cv2.remap(cond, gx - t * flow[..., 0], gy - t * flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out


PREDICT_FN = {"hold": predict_hold, "flow": predict_flow}


def build_openh_bundles(
    clips_dir: str | Path, out_dir: str | Path, stats_path: str | Path, predictors=("hold", "flow"), dataset: str = "cholecystectomy", fps: float = 10.0
) -> dict:
    clips_dir, out_dir = Path(clips_dir), Path(out_dir)
    man = json.loads((clips_dir / "extract_manifest.json").read_text())
    stats_path = Path(stats_path).resolve()
    if not stats_path.is_file():
        raise FileNotFoundError(stats_path)
    gt_dir = out_dir / "gt"
    records = {p: [] for p in predictors}
    for c in man["clips"]:
        z = np.load(clips_dir / f"{c['clip_id']}.npz")
        gt, actions, history = z["gt"], z["actions"], z["history"]
        cdir = gt_dir / c["clip_id"]
        cdir.mkdir(parents=True, exist_ok=True)
        write_video(cdir / "gt.mp4", gt, fps)
        np.save(cdir / "actions.npy", actions)
        for p in predictors:
            pred = PREDICT_FN[p](gt, history)
            sid = f"{dataset}-{c['clip_id']}"
            sdir = out_dir / "bundles" / p / "samples" / sid
            sdir.mkdir(parents=True, exist_ok=True)
            write_video(sdir / "pred.mp4", pred, fps)
            rel = f"../../gt/{c['clip_id']}"
            records[p].append(
                SampleRecord(
                    sample_id=sid,
                    dataset=dataset,
                    procedure=dataset,
                    embodiment=man["embodiment"],
                    episode_id=str(c["episode_id"]),
                    seed=None,
                    gt_video=f"{rel}/gt.mp4",
                    pred_video=f"samples/{sid}/pred.mp4",
                    actions=f"{rel}/actions.npy",
                    action_space="normalized",
                    stats=str(stats_path),
                    fps=fps,
                    extra={
                        "clip_id": c["clip_id"],
                        "recording_id": c.get("recording_id"),
                        "base_indices": c["base_indices"],
                        "source": "NVIDIA Open-H (CC BY 4.0) via NVIDIA data pipeline",
                    },
                )
            )
    out = {}
    for p, recs in records.items():
        b = Bundle(
            root=out_dir / "bundles" / p,
            bundle_id=f"reference-{p}:open-h:{dataset}",
            model={
                "name": f"reference-{p}",
                "checkpoint_id": f"classical-{p}-v1",
                "adapter": "classical-reference-predictor",
                "kind": "reference predictor (not a world model)",
                "description": PREDICTORS[p],
            },
            synthetic=False,
            samples=recs,
            provenance={
                "data": "NVIDIA Open-H, CMR Versius cholecystectomy (CC BY 4.0)",
                "extraction": man["pipeline"],
                "source": man["source"],
                "surgos_version": __version__,
            },
        )
        b.save()
        out[p] = str(b.root)
    (out_dir / "openh_bundles.json").write_text(json.dumps({"clips": len(man["clips"]), "bundles": out}, indent=1))
    return out
