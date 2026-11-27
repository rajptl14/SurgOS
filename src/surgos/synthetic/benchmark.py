"""Build the SurgOS SYNTHETIC validation benchmark (bundles + labels + counterfactuals).

Output layout::

    <out>/benchmark.json                       manifest (synthetic=true, all generator parameters)
    <out>/stats_cosmos.json                    synthetic normalization statistics (upstream format)
    <out>/gt/<episode>/gt.<ext>, masks.npz, actions.npy (normalized, model-facing)
    <out>/bundles/<model>/bundle.json + samples/<sample>/{pred.<ext>, masks_pred.npz, labels.json, cf/...}
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from surgos import __version__
from surgos.counterfactual import PerturbationSpec, apply_perturbation
from surgos.embodiments import get_embodiment
from surgos.io.actions import ActionSequence, NormalizationStats
from surgos.io.bundle import Bundle, CounterfactualRecord, SampleRecord
from surgos.io.video import write_video
from surgos.segmentation import MaskSet, save_masks
from surgos.synthetic import models as sm
from surgos.synthetic.renderer import ARMS, EMBODIMENT, actions_from_trajectory, render, sample_trajectory, tissue_background

DEFAULT_PERTURBATIONS = [
    {"kind": "scale", "alpha": 0.0},
    {"kind": "scale", "alpha": 0.5},
    {"kind": "scale", "alpha": 1.5},
    {"kind": "scale", "alpha": 2.0},
    {"kind": "reverse_direction"},
    {"kind": "zero_motion"},
    {"kind": "swap_arms", "swap": ["a", "b"]},
]


@dataclass
class BenchmarkConfig:
    procedures: list[str] = field(default_factory=lambda: ["synthetic_suturing", "synthetic_retraction"])
    episodes_per_procedure: int = 6
    n_chunks: int = 3
    seeds: list[int] = field(default_factory=lambda: [0, 1])
    models: list[str] = field(default_factory=lambda: ["faithful", "drifting", "action_blind", "mirrored"])
    injection_rate: float = 0.5
    cf_episodes_per_procedure: int = 2
    perturbations: list[dict] = field(default_factory=lambda: list(DEFAULT_PERTURBATIONS))
    video_format: str = "mp4"  # "mp4" (browser playable) or "npy" (lossless)
    fps: float = 10.0
    master_seed: int = 20251126


def _write(path: Path, video: np.ndarray, fmt: str, fps: float) -> str:
    p = path.with_suffix(".mp4" if fmt == "mp4" else ".npy")
    write_video(p, video, fps=fps)
    return p.name


def build_benchmark(out: str | Path, cfg: BenchmarkConfig | None = None) -> dict:
    cfg = cfg or BenchmarkConfig()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    T = 1 + 12 * cfg.n_chunks
    spec = get_embodiment(EMBODIMENT)
    rng_master = np.random.default_rng(cfg.master_seed)

    # ---- episodes: GT trajectories, physical actions ----------------------------------
    episodes = []
    for pi, proc in enumerate(cfg.procedures):
        style = "suturing" if "sutur" in proc else "retraction"
        for e in range(cfg.episodes_per_procedure):
            ep_seed = int(rng_master.integers(1, 2**31 - 1))
            traj = sample_trajectory(ep_seed, T, style)
            episodes.append({"procedure": proc, "episode_id": f"{pi}{e:03d}", "seed": ep_seed, "style": style, "traj": traj})
    phys_all = np.concatenate([actions_from_trajectory(ep["traj"]) for ep in episodes])
    stats_payload = {}
    for g in spec.groups:
        blk = phys_all[:, g.start : g.end]
        std = blk.std(axis=0)
        stats_payload[f"action.{g.name}"] = {"mean": blk.mean(axis=0).tolist(), "std": std.tolist()}
    with open(out / "stats_cosmos.json", "w") as f:
        json.dump(stats_payload, f, indent=2)
    stats = NormalizationStats.from_cosmos_stats(stats_payload, spec, source="synthetic stats_cosmos.json")

    gt_dir = out / "gt"
    for ep in episodes:
        ed = gt_dir / f"{ep['procedure']}-{ep['episode_id']}"
        ed.mkdir(parents=True, exist_ok=True)
        bg = tissue_background(ep["seed"], ep["style"])
        frames, labels = render(bg, ep["traj"])
        ep["gt_file"] = _write(ed / "gt", frames, cfg.video_format, cfg.fps)
        save_masks(ed / "masks.npz", MaskSet(labels, "synthetic-oracle", validated=True, consistent_ids=True))
        phys = actions_from_trajectory(ep["traj"])
        np.save(ed / "actions.npy", stats.normalize(phys))
        ep["phys"] = phys
        ep["dir"] = ed
        ep["scene"] = sm.Scene(ep["seed"], ep["style"], {a: ep["traj"].tips[a][0] for a in ARMS}, {a: float(ep["traj"].grip[a][0]) for a in ARMS})

    # ---- predictions per synthetic model -------------------------------------------------
    manifest_models = {}
    for model in cfg.models:
        bdir = out / "bundles" / model
        samples = []
        n_injected = 0
        for ei, ep in enumerate(episodes):
            cf_ok = (ei % cfg.episodes_per_procedure) < cfg.cf_episodes_per_procedure
            for seed in cfg.seeds:
                sid = f"{ep['procedure']}-{ep['episode_id']}-s{seed}"
                sdir = bdir / "samples" / sid
                sdir.mkdir(parents=True, exist_ok=True)
                rng = np.random.default_rng([cfg.master_seed, ei, seed, cfg.models.index(model)])
                drive = ep["phys"]
                events = []
                injections = []
                # Episodes used for counterfactual analysis are never injected: an injected failure in the
                # base prediction would contaminate the differential (counterfactual - base) motion.
                if not cf_ok and rng.random() < cfg.injection_rate:
                    pool = list(sm.INJECTIONS[:-1]) + (["reverse"] if model in ("faithful", "drifting") else [])
                    injections = list(rng.choice(pool, size=int(rng.integers(1, 3)), replace=False))
                if "reverse" in injections:
                    g = spec.group(f"arm_{rng.choice(ARMS)}_pose")
                    drive, ev = sm.reverse_window_actions(drive, rng, slice(g.start, g.start + 3))
                    events.append(ev)
                pred, plab = sm.predict(model, ep["scene"], drive, seed)
                used = [(e["frame_start"], e["frame_end"]) for e in events]
                for kind in injections:
                    if kind == "reverse":
                        continue
                    for _ in range(10):  # avoid overlapping injected events
                        pred2, plab2, ev = sm.inject(kind, pred, plab, rng, ep["scene"])
                        if all(ev["frame_end"] + 2 < a or ev["frame_start"] - 2 > b for a, b in used):
                            pred, plab = pred2, plab2
                            events.append(ev)
                            used.append((ev["frame_start"], ev["frame_end"]))
                            break
                n_injected += bool(events)
                pf = _write(sdir / "pred", pred, cfg.video_format, cfg.fps)
                save_masks(sdir / "masks_pred.npz", MaskSet(plab, "synthetic-oracle", validated=True, consistent_ids=True))
                with open(sdir / "labels.json", "w") as f:
                    lab = {"sample_id": sid, "source": "synthetic-injection", "synthetic": True, "events": events}
                    # Sample-level systematic behaviour, true BY CONSTRUCTION of the synthetic model.
                    lab["systematic"] = {
                        "inconsistent_tool_motion": model in ("action_blind", "mirrored"),
                        "progressive_divergence": model == "drifting",
                        "detail_loss": model == "drifting",
                    }
                    json.dump(lab, f, indent=2)
                rel_gt = f"../../gt/{ep['procedure']}-{ep['episode_id']}"
                rec = SampleRecord(
                    sample_id=sid,
                    dataset=ep["procedure"],
                    procedure=ep["procedure"],
                    embodiment=EMBODIMENT,
                    episode_id=ep["episode_id"],
                    seed=seed,
                    gt_video=f"{rel_gt}/{ep['gt_file']}",
                    pred_video=f"samples/{sid}/{pf}",
                    actions=f"{rel_gt}/actions.npy",
                    action_space="normalized",
                    stats="../../stats_cosmos.json",
                    masks_gt=f"{rel_gt}/masks.npz",
                    masks_pred=f"samples/{sid}/masks_pred.npz",
                    segmentation_source="synthetic-oracle",
                    labels=f"samples/{sid}/labels.json",
                    fps=cfg.fps,
                    extra={"synthetic_model": model, "injections": [e["injection"] for e in events]},
                )
                if cf_ok:
                    base_seq = ActionSequence(stats.normalize(ep["phys"]), EMBODIMENT, "normalized", stats)
                    for pd in cfg.perturbations:
                        ps = PerturbationSpec.from_dict(pd)
                        cf_seq = apply_perturbation(ps, base_seq)
                        cdir = sdir / "cf" / ps.cf_id
                        cdir.mkdir(parents=True, exist_ok=True)
                        cvid, clab = sm.predict(model, ep["scene"], cf_seq.physical(), seed, perturbation_key=ps.cf_id)
                        cfn = _write(cdir / "pred", cvid, cfg.video_format, cfg.fps)
                        np.save(cdir / "actions.npy", cf_seq.values)
                        save_masks(cdir / "masks.npz", MaskSet(clab, "synthetic-oracle", validated=True, consistent_ids=True))
                        rec.counterfactuals.append(
                            CounterfactualRecord(
                                cf_id=ps.cf_id,
                                perturbation=ps.to_dict(),
                                pred_video=f"samples/{sid}/cf/{ps.cf_id}/{cfn}",
                                actions=f"samples/{sid}/cf/{ps.cf_id}/actions.npy",
                                seed=seed,
                                generated_by="synthetic-renderer",
                            )
                        )
                samples.append(rec)
        b = Bundle(
            root=bdir,
            bundle_id=f"SYNTHETIC:{model}",
            model={
                "name": f"SYNTHETIC-{model}",
                "checkpoint_id": f"synthetic-{model}-v1",
                "adapter": "synthetic-renderer",
                "description": sm.__doc__.split("\n\n")[1].strip() if sm.__doc__ else "",
            },
            synthetic=True,
            samples=samples,
            provenance={"generator": "surgos.synthetic.benchmark", "surgos_version": __version__, "config": asdict(cfg)},
        )
        b.save()
        manifest_models[model] = {"bundle": str((bdir / "bundle.json").relative_to(out)), "n_samples": len(samples), "n_with_injected_failures": n_injected}

    manifest = {
        "synthetic": True,
        "notice": "SYNTHETIC benchmark for implementation verification only. Not surgical data; not model results.",
        "surgos_version": __version__,
        "config": asdict(cfg),
        "frames_per_episode": T,
        "resolution": [int(x) for x in (108, 192)],
        "embodiment": EMBODIMENT,
        "episodes": [{"procedure": e["procedure"], "episode_id": e["episode_id"], "seed": e["seed"]} for e in episodes],
        "models": manifest_models,
    }
    with open(out / "benchmark.json", "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest
