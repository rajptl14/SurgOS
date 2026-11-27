"""Adapter for REAL NVIDIA Cosmos-H-Surgical-Simulator inference.

SurgOS does not reimplement, retrain or modify the Cosmos model. This adapter:

1. ``preflight``: checks, without downloading anything, that the upstream repository, the
   checkpoint (``.safetensors`` / ``.pt``), the dataset's required ``meta/`` files (per
   docs/inference_surgical.md §Dataset metadata requirements), torch and CUDA are present.
2. ``inference_command``: builds the exact upstream ``inference_open_h.py`` command
   (with ``--save_comparison`` so ground truth can be recovered), for launching or for printing.
3. ``CosmosCounterfactualRunner``: run INSIDE the upstream environment on a GPU. It loads episodes
   exactly as ``inference_open_h.py`` does (``WrappedLeRobotSingleDataset`` +
   ``construct_modality_config_and_transforms``), records the model-facing (normalized, 44D-padded)
   actions, applies SurgOS perturbations in physical space via the dataset's own
   ``stats_cosmos*.json``, and calls ``ActionVideo2WorldInference.step_inference`` with the same
   autoregressive chunking and per-chunk seeding (``seed + chunk_idx``) as upstream. Output is a SurgOS
   bundle with ``synthetic=false`` and ``generated_by="cosmos"``.

The GPU path is NOT exercised by SurgOS's CPU test suite; it is unit-tested with an injected fake
engine and fake dataset (tests/test_cosmos_adapter.py). See docs/VALIDATION_STATUS.md.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shlex
import subprocess
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from surgos.counterfactual import PerturbationSpec, apply_perturbation, check_validity
from surgos.embodiments import COSMOS_CHUNK_SIZE, MAX_ACTION_DIM, get_embodiment
from surgos.io.actions import ActionSequence, NormalizationStats
from surgos.io.bundle import Bundle, CounterfactualRecord, SampleRecord

OPEN_H_EXPERIMENT = "cosmos_predict2p5_2B_action_conditioned_open_h-fixed_13frame_8nodes_release_oss"
INFERENCE_SCRIPT = Path("cosmos_predict2/_src/predict2/action/inference/inference_open_h.py")


def required_meta(embodiment: str) -> list[str]:
    if embodiment == "cmr_versius":
        return ["meta/info.json", "meta/episodes.jsonl", "meta/stats_cosmos-44D.json", "meta/modality-44D.json", "meta/cmr_filter_cache_*.json"]
    return ["meta/info.json", "meta/episodes.jsonl", "meta/stats_cosmos.json", "meta/modality.json"]


def stats_file(embodiment: str) -> str:
    return "meta/stats_cosmos-44D.json" if embodiment == "cmr_versius" else "meta/stats_cosmos.json"


@dataclass
class PreflightReport:
    ok: bool
    checks: dict = field(default_factory=dict)
    missing: list = field(default_factory=list)
    notes: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def preflight(
    repo_root: str | Path, ckpt_path: str | Path | None, dataset_path: str | Path | None, embodiment: str, require_gpu: bool = True
) -> PreflightReport:
    repo = Path(repo_root)
    rep = PreflightReport(ok=True)
    script = repo / INFERENCE_SCRIPT
    rep.checks["upstream_inference_script"] = script.is_file()
    if not script.is_file():
        rep.missing.append(f"upstream inference script {script}")
    try:
        get_embodiment(embodiment)
        rep.checks["embodiment_known"] = True
    except KeyError:
        rep.checks["embodiment_known"] = False
        rep.missing.append(f"unknown embodiment {embodiment}")
    if ckpt_path is None:
        rep.missing.append("checkpoint path not configured (download explicitly; SurgOS never downloads checkpoints)")
        rep.checks["checkpoint"] = False
    else:
        c = Path(ckpt_path)
        ok = c.is_file() and c.suffix in (".safetensors", ".pt")
        rep.checks["checkpoint"] = ok
        if not ok:
            rep.missing.append(f"checkpoint {c} not found or not .safetensors/.pt")
        elif c.stat().st_size < 1 << 20:
            rep.notes.append(f"checkpoint {c} is < 1 MiB, possibly a Git LFS pointer, not weights")
    if dataset_path is None:
        rep.missing.append("dataset path not configured")
        rep.checks["dataset"] = False
    else:
        d = Path(dataset_path)
        rep.checks["dataset"] = d.is_dir()
        for pat in required_meta(embodiment):
            hits = list(d.glob(pat)) if d.is_dir() else []
            rep.checks[pat] = bool(hits)
            if not hits:
                rep.missing.append(f"{d / pat}")
            elif any(h.stat().st_size < 400 and h.read_bytes().startswith(b"version https://git-lfs") for h in hits):
                rep.missing.append(f"{pat} is a Git LFS pointer stub (run `git lfs pull`)")
    has_torch = importlib.util.find_spec("torch") is not None
    rep.checks["torch_importable"] = has_torch
    cuda = False
    if has_torch:
        try:
            import torch  # type: ignore

            cuda = bool(torch.cuda.is_available())
        except Exception:  # pragma: no cover
            cuda = False
    rep.checks["cuda_available"] = cuda
    if require_gpu and not cuda:
        rep.missing.append("CUDA GPU not available (Cosmos inference requires a CUDA GPU; CPU-only mode can only evaluate existing predictions)")
    rep.ok = not rep.missing
    return rep


def inference_command(
    repo_root,
    ckpt_path,
    dataset_path,
    embodiment,
    episode_ids,
    save_root,
    data_split="full",
    seed=42,
    exclude_splits=None,
    experiment=OPEN_H_EXPERIMENT,
    max_chunks=20,
    gpu="0",
) -> tuple[list[str], dict]:
    cmd = [
        "python",
        str(INFERENCE_SCRIPT),
        "--experiment",
        experiment,
        "--ckpt_path",
        str(ckpt_path),
        "--dataset_path",
        str(dataset_path),
        "--embodiment",
        embodiment,
        "--data_split",
        data_split,
        "--episode_ids",
        ",".join(str(e) for e in episode_ids),
        "--seed",
        str(seed),
        "--save_root",
        str(save_root),
        "--save_comparison",
        "--max_chunks",
        str(max_chunks),
    ]
    if exclude_splits:
        cmd += ["--exclude_splits", *exclude_splits]
    env = {"CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONPATH": str(Path(repo_root).resolve())}
    return cmd, env


def format_command(cmd: list[str], env: dict) -> str:
    return " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items()) + " " + " ".join(shlex.quote(c) for c in cmd)


def launch_inference(repo_root, cmd: list[str], env: dict, log_path: str | Path) -> int:  # pragma: no cover - GPU
    full_env = {**os.environ, **env}
    with open(log_path, "w") as log:
        p = subprocess.run(cmd, cwd=repo_root, env=full_env, stdout=log, stderr=subprocess.STDOUT)
    return p.returncode


# ----------------------------------------------------------------------
# Counterfactual runner (GPU, inside the upstream environment)
# ----------------------------------------------------------------------
class InferenceEngine(Protocol):
    def step_inference(self, img_array, action, guidance, seed, num_latent_conditional_frames): ...


def rollout(
    engine: InferenceEngine, first_frame: np.ndarray, actions: np.ndarray, seed: int, guidance: float = 0.0, chunk_size: int = COSMOS_CHUNK_SIZE
) -> tuple[np.ndarray, list[float]]:
    """Autoregressive rollout matching upstream ``inference_open_h.py``: chunk ``i`` is conditioned on
    the last predicted frame of chunk ``i-1`` and seeded with ``seed + i``; chunks are stitched by
    dropping each subsequent chunk's first frame."""
    if actions.ndim != 2 or actions.shape[1] != MAX_ACTION_DIM:
        raise ValueError(f"actions must be (N, {MAX_ACTION_DIM})")
    if actions.shape[0] % chunk_size:
        raise ValueError(f"number of actions {actions.shape[0]} must be a multiple of {chunk_size}")
    cur = first_frame
    chunks, times = [], []
    for ci in range(actions.shape[0] // chunk_size):
        t = time.perf_counter()
        nxt, vid = engine.step_inference(
            img_array=cur,
            action=actions[ci * chunk_size : (ci + 1) * chunk_size].astype(np.float32),
            guidance=guidance,
            seed=seed + ci,
            num_latent_conditional_frames=1,
        )
        times.append(time.perf_counter() - t)
        chunks.append(vid)
        cur = nxt
    video = np.concatenate([chunks[0]] + [c[1:] for c in chunks[1:]], axis=0)
    return video, times


@dataclass
class CounterfactualJob:
    dataset_path: str
    embodiment: str
    episode_ids: list[int]
    seeds: list[int]
    perturbations: list[dict]
    out_dir: str
    ckpt_path: str
    model_name: str = "cosmos-h-surgical-simulator"
    checkpoint_id: str = "unspecified"
    experiment: str = OPEN_H_EXPERIMENT
    data_split: str = "full"
    exclude_splits: list[str] | None = None
    max_chunks: int = 6
    guidance: float = 0.0
    dataset_name: str | None = None
    procedure: str | None = None
    fps: float = 10.0


class CosmosCounterfactualRunner:
    def __init__(self, job: CounterfactualJob, engine_factory: Callable | None = None, episode_loader: Callable | None = None):
        self.job = job
        self.engine_factory = engine_factory or self._default_engine
        self.episode_loader = episode_loader or self._default_loader

    # --- upstream integration (imports only inside the upstream environment) ---
    def _default_engine(self):  # pragma: no cover - GPU
        from cosmos_predict2._src.predict2.action.inference.inference_pipeline import ActionVideo2WorldInference

        return ActionVideo2WorldInference(self.job.experiment, self.job.ckpt_path, "credentials/s3_checkpoint.secret", context_parallel_size=1)

    def _default_loader(self):  # pragma: no cover - GPU env
        """Yield (episode_id, gt_video (T,H,W,3) uint8, actions (N,44) normalized) like inference_open_h.py."""
        from cosmos_predict2._src.predict2.action.datasets.gr00t_dreams.data.dataset import WrappedLeRobotSingleDataset
        from cosmos_predict2._src.predict2.action.datasets.gr00t_dreams.data.embodiment_tags import EmbodimentTag
        from cosmos_predict2._src.predict2.action.datasets.gr00t_dreams.groot_configs import EMBODIMENT_REGISTRY, construct_modality_config_and_transforms
        from cosmos_predict2._src.predict2.action.inference.inference_open_h import build_episode_index_map, find_chunk_indices, pad_action

        emb = self.job.embodiment
        interval = 6 if emb == EmbodimentTag.CMR_VERSIUS.value else EMBODIMENT_REGISTRY[emb]["timestep_interval"]
        config, _, test_transform = construct_modality_config_and_transforms(num_frames=13, embodiment=emb, downscaled_res=False)
        modality_filename = config.pop("modality_filename", None) if isinstance(config, dict) else None
        ds = WrappedLeRobotSingleDataset(
            dataset_path=self.job.dataset_path,
            modality_configs=config,
            transforms=test_transform,
            embodiment_tag=emb,
            data_split=self.job.data_split,
            modality_filename=modality_filename,
            exclude_splits=self.job.exclude_splits,
        )
        emap = build_episode_index_map(ds)
        for ep in self.job.episode_ids:
            idx = find_chunk_indices(emap, ep, interval)
            if not idx:
                continue
            idx = idx[: self.job.max_chunks]
            vids, acts = [], []
            for di in idx:
                d = ds[di]
                v = d["video"]
                v = v.permute(1, 2, 3, 0).numpy() if hasattr(v, "permute") else np.transpose(v, (1, 2, 3, 0))
                a = d["action"].numpy() if hasattr(d["action"], "numpy") else np.asarray(d["action"])
                vids.append(v)
                acts.append(pad_action(a, MAX_ACTION_DIM))
            gt = np.concatenate([vids[0]] + [c[1:] for c in vids[1:]], axis=0)
            yield ep, gt, np.concatenate(acts, axis=0)

    # --- main ---
    def run(self) -> Bundle:
        from surgos.io.video import write_video

        job = self.job
        spec = get_embodiment(job.embodiment)
        stats_path = Path(job.dataset_path) / stats_file(job.embodiment)
        stats = NormalizationStats.from_file(stats_path, spec) if stats_path.is_file() else None
        engine = self.engine_factory()
        out = Path(job.out_dir)
        ds_name = job.dataset_name or Path(job.dataset_path).name
        samples, timing = [], []
        for ep, gt, actions in self.episode_loader():
            base = ActionSequence(actions, job.embodiment, "normalized", stats)
            valid = []
            for pd in job.perturbations:
                ps = PerturbationSpec.from_dict(pd)
                ok, why = check_validity(ps, base)
                if ok:
                    valid.append((ps, apply_perturbation(ps, base)))
                else:
                    print(f"[surgos] skip perturbation {ps.cf_id} for episode {ep}: {why}")
            for seed in job.seeds:
                sid = f"{ds_name}-ep{ep:05d}-s{seed}"
                sdir = out / "samples" / sid
                sdir.mkdir(parents=True, exist_ok=True)
                write_video(sdir / "gt.mp4", gt, job.fps)
                np.save(sdir / "actions.npy", base.values)
                pred, t = rollout(engine, gt[0], base.values, seed, job.guidance)
                timing += t
                write_video(sdir / "pred.mp4", pred, job.fps)
                rec = SampleRecord(
                    sample_id=sid,
                    dataset=ds_name,
                    procedure=job.procedure,
                    embodiment=job.embodiment,
                    episode_id=str(ep),
                    seed=seed,
                    gt_video=f"samples/{sid}/gt.mp4",
                    pred_video=f"samples/{sid}/pred.mp4",
                    actions=f"samples/{sid}/actions.npy",
                    action_space="normalized",
                    stats=str(stats_path.resolve()) if stats else None,
                    fps=job.fps,
                )
                for ps, seq in valid:
                    cdir = sdir / "cf" / ps.cf_id
                    cdir.mkdir(parents=True, exist_ok=True)
                    cv, t = rollout(engine, gt[0], seq.values, seed, job.guidance)
                    timing += t
                    write_video(cdir / "pred.mp4", cv, job.fps)
                    np.save(cdir / "actions.npy", seq.values)
                    rec.counterfactuals.append(
                        CounterfactualRecord(
                            ps.cf_id, ps.to_dict(), f"samples/{sid}/cf/{ps.cf_id}/pred.mp4", f"samples/{sid}/cf/{ps.cf_id}/actions.npy", seed, "cosmos"
                        )
                    )
                samples.append(rec)
        if not samples:
            raise RuntimeError("no episodes were generated")
        b = Bundle(
            root=out,
            bundle_id=f"{job.model_name}@{job.checkpoint_id}:{ds_name}:cf",
            model={
                "name": job.model_name,
                "checkpoint_id": job.checkpoint_id,
                "checkpoint_path": job.ckpt_path,
                "adapter": "cosmos-counterfactual-runner",
                "experiment": job.experiment,
            },
            synthetic=False,
            samples=samples,
            provenance={
                "job": asdict(job),
                "chunk_inference_s": {"n": len(timing), "mean": float(np.mean(timing)) if timing else None, "total": float(np.sum(timing))},
            },
        )
        b.save()
        return b


def main(argv=None) -> None:  # pragma: no cover - GPU entry point
    import argparse

    p = argparse.ArgumentParser(description="SurgOS counterfactual generation with REAL Cosmos inference (run in the upstream env, on GPU)")
    p.add_argument("--job", required=True, help="JSON file with CounterfactualJob fields")
    a = p.parse_args(argv)
    job = CounterfactualJob(**json.loads(Path(a.job).read_text()))
    b = CosmosCounterfactualRunner(job).run()
    print(f"wrote bundle {b.root / 'bundle.json'} with {len(b.samples)} samples")


if __name__ == "__main__":  # pragma: no cover
    main()
