"""Extract evaluation clips from real Open-H episodes with NVIDIA's own data pipeline.

Runs in the NVIDIA environment (CPU is enough), NOT the SurgOS environment:

    SURGOS_UPSTREAM_REPO=<repo> PYTHONPATH=<repo>:surgos/tools/nvidia_cpu_shim \
        surgos/.venv-nvidia/bin/python surgos/tools/openh_extract.py DATASET_DIR OUT_DIR

It reproduces the data path of NVIDIA's `inference_open_h.py` exactly:
`construct_modality_config_and_transforms(num_frames=13, embodiment)` (test transforms, i.e. resize +
relative-action conversion + motion scaling + mean-std normalisation), `WrappedLeRobotSingleDataset`,
consecutive non-overlapping 12-step chunks starting at the episode's first valid base index, action
zero-padding to 44-D, and stitching (`chunk0 + chunk_i[1:]`). Each clip is the 13-frame window
sequence that Cosmos would receive, with the normalised 44-D actions that would condition it.

For every clip we also keep the frame immediately before the conditioning frame (the last frame of
the preceding chunk), used only by the constant-velocity baseline predictor in SurgOS.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import cosmos_predict2._src.predict2.action.datasets.gr00t_dreams.data.dataset as nvidia_dataset
import numpy as np
import torch
from cosmos_predict2._src.predict2.action.datasets.gr00t_dreams.data.dataset import WrappedLeRobotSingleDataset
from cosmos_predict2._src.predict2.action.datasets.gr00t_dreams.groot_configs import (
    EMBODIMENT_REGISTRY,
    MAX_ACTION_DIM,
    construct_modality_config_and_transforms,
)

# --- CPU adaptations (runtime only; no NVIDIA file is modified) -------------------------------------
# 1. WrappedLeRobotSingleDataset.__getitem__ moves four placeholder fields (zero T5 embeddings, mask,
#    image_size, padding_mask) to CUDA. Video and actions do not depend on them; on CPU we keep them on CPU.
torch.Tensor.cuda = lambda self, *args, **kwargs: self  # type: ignore[method-assign]


# 2. On any exception, __getitem__ silently retries a RANDOM index, which would substitute a different
#    clip. Make that path raise so every extracted clip is exactly the requested one.
def _no_random_retry(*args, **kwargs):
    raise RuntimeError("NVIDIA loader raised for the requested index (random-index retry disabled by SurgOS)")


nvidia_dataset.randint = _no_random_retry

CHUNK = 12

# torchvision 0.22 (NVIDIA's pinned version) warns on every video read that its video API is deprecated.
warnings.filterwarnings("ignore", message=".*video decoding and encoding capabilities of torchvision.*")


def episode_chunks(ds, timestep_interval: int) -> dict[int, list[int]]:
    """Same logic as inference_open_h.build_episode_index_map + find_chunk_indices."""
    emap: dict[int, dict[int, int]] = {}
    for ds_idx, (ep, base) in enumerate(ds._all_steps):
        emap.setdefault(int(ep), {})[int(base)] = ds_idx
    out = {}
    stride = CHUNK * timestep_interval
    for ep, b2i in emap.items():
        base = min(b2i)
        idx = []
        while base in b2i:
            idx.append(b2i[base])
            base += stride
        out[ep] = idx
    return out


def to_thwc_uint8(v) -> np.ndarray:
    a = v.numpy() if hasattr(v, "numpy") else np.asarray(v)
    if a.ndim == 4 and a.shape[0] == 3:
        a = np.transpose(a, (1, 2, 3, 0))
    if a.dtype != np.uint8:
        a = np.clip(a * (255.0 if a.max() <= 1.0 else 1.0), 0, 255).round().astype(np.uint8)
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset_path")
    ap.add_argument("out_dir")
    ap.add_argument("--embodiment", default="cmr_versius")
    ap.add_argument("--clip_chunks", type=int, default=6, help="predicted chunks per clip (NVIDIA eval uses 6)")
    ap.add_argument("--clips_per_episode", type=int, default=2)
    ap.add_argument("--episodes", default="", help="comma-separated episode ids (default: all available)")
    ap.add_argument("--episode_list", default="", help="file with 'episode_index recording_id' lines (overrides --episodes)")
    a = ap.parse_args()

    emb = a.embodiment
    interval = 6 if emb == "cmr_versius" else EMBODIMENT_REGISTRY[emb]["timestep_interval"]
    config, _, test_transform = construct_modality_config_and_transforms(num_frames=13, embodiment=emb, downscaled_res=False)
    modality_filename = config.pop("modality_filename", None) if isinstance(config, dict) else None
    ds = WrappedLeRobotSingleDataset(
        dataset_path=a.dataset_path,
        modality_configs=config,
        transforms=test_transform,
        embodiment_tag=emb,
        data_split="full",
        modality_filename=modality_filename,
        exclude_splits=None,
    )
    chunks = episode_chunks(ds, interval)
    recording = {}
    if a.episode_list:
        for line in Path(a.episode_list).read_text().splitlines():
            if line.strip() and not line.startswith("#"):
                idx, *rec = line.split()
                recording[int(idx)] = rec[0] if rec else None
        wanted = set(recording)
    else:
        wanted = {int(x) for x in a.episodes.split(",") if x} or None
    # recording (surgery) id per episode, from NVIDIA's metadata: task "<recording-uuid>_<start-frame>"
    for line in (Path(a.dataset_path) / "meta" / "episodes.jsonl").read_text().splitlines():
        e = json.loads(line)
        recording.setdefault(int(e["episode_index"]), e["tasks"][0].rsplit("_", 1)[0] if e.get("tasks") else None)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source": str(Path(a.dataset_path).resolve()),
        "embodiment": emb,
        "timestep_interval": interval,
        "pipeline": "NVIDIA WrappedLeRobotSingleDataset + construct_modality_config_and_transforms (test transforms)",
        "data_split": "full",
        "clip_chunks": a.clip_chunks,
        "clips": [],
    }
    need = a.clip_chunks + 1  # one history chunk + predicted chunks
    data_dir = Path(a.dataset_path) / "data"
    for ep in sorted(chunks):
        if wanted is not None and ep not in wanted:
            continue
        if not list(data_dir.glob(f"chunk-*/episode_{ep:06d}.parquet")):
            continue  # episode not downloaded (partial dataset)
        idx = chunks[ep]
        n_clips = min(a.clips_per_episode, len(idx) // need)
        if n_clips == 0:
            print(f"episode {ep}: only {len(idx)} consecutive chunks (< {need}), skipped")
            continue
        for c in range(n_clips):
            t0 = time.time()
            sel = idx[c * need : (c + 1) * need]
            cid = f"ep{ep:05d}-c{c}"
            if (out / f"{cid}.npz").exists():  # resume: reuse an already extracted clip
                z = np.load(out / f"{cid}.npz")
                manifest["clips"].append(
                    {
                        "clip_id": cid,
                        "episode_id": ep,
                        "base_indices": [int(ds._all_steps[i][1]) for i in sel],
                        "frames": int(z["gt"].shape[0]),
                        "resolution": list(z["gt"].shape[1:3]),
                        "chunk_continuity_mean_abs": None,
                        "resumed": True,
                    }
                )
                continue
            vids, acts = [], []
            for di in sel:
                d = ds[di]
                vids.append(to_thwc_uint8(d["video"]))
                act = d["action"].numpy() if hasattr(d["action"], "numpy") else np.asarray(d["action"])
                if act.shape[-1] < MAX_ACTION_DIM:
                    act = np.pad(act, [(0, 0)] * (act.ndim - 1) + [(0, MAX_ACTION_DIM - act.shape[-1])])
                acts.append(act.astype(np.float32))
            history = vids[0][CHUNK - 1]  # frame just before the conditioning frame
            pred_vids, pred_acts = vids[1:], acts[1:]
            gt = np.concatenate([pred_vids[0]] + [v[1:] for v in pred_vids[1:]], axis=0)
            actions = np.concatenate(pred_acts, axis=0)
            assert gt.shape[0] == actions.shape[0] + 1, (gt.shape, actions.shape)
            # continuity check: last frame of chunk i equals first frame of chunk i+1 (same timestamp)
            cont = [float(np.abs(pred_vids[i][-1].astype(int) - pred_vids[i + 1][0].astype(int)).mean()) for i in range(len(pred_vids) - 1)]
            np.savez_compressed(out / f"{cid}.npz", gt=gt, actions=actions, history=history)
            base_idx = [int(ds._all_steps[i][1]) for i in sel]
            manifest["clips"].append(
                {
                    "clip_id": cid,
                    "episode_id": ep,
                    "base_indices": base_idx,
                    "frames": int(gt.shape[0]),
                    "resolution": list(gt.shape[1:3]),
                    "chunk_continuity_mean_abs": cont,
                }
            )
            print(f"{cid}: {gt.shape} actions {actions.shape} continuity {np.round(cont, 2).tolist()} ({time.time() - t0:.1f}s)")
    (out / "extract_manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"{len(manifest['clips'])} clips written to {out}")


if __name__ == "__main__":
    main()
