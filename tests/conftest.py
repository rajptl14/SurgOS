"""Shared fixtures. All data generated here is SYNTHETIC and used only to verify implementation correctness."""

from __future__ import annotations

import numpy as np
import pytest

from surgos.experiment.config import ExperimentConfig
from surgos.experiment.runner import run_experiment
from surgos.synthetic.benchmark import BenchmarkConfig, build_benchmark


@pytest.fixture(scope="session")
def small_bench(tmp_path_factory):
    out = tmp_path_factory.mktemp("bench")
    cfg = BenchmarkConfig(
        episodes_per_procedure=2,
        models=["faithful", "action_blind"],
        video_format="npy",
        cf_episodes_per_procedure=1,
        perturbations=[{"kind": "scale", "alpha": 0.0}, {"kind": "scale", "alpha": 0.5}, {"kind": "scale", "alpha": 2.0}, {"kind": "reverse_direction"}],
    )
    manifest = build_benchmark(out, cfg)
    return out, manifest


@pytest.fixture(scope="session")
def small_run(small_bench, tmp_path_factory):
    bench, manifest = small_bench
    runs = tmp_path_factory.mktemp("runs")
    cfg = ExperimentConfig(
        name="test-run",
        bundles=[str(bench / v["bundle"]) for v in manifest["models"].values()],
        output_root=str(runs),
        stats={"n_boot": 200, "horizon_n_boot": 50},
    )
    return run_experiment(cfg)


def moving_disk_video(T=25, H=72, W=96, path=None, radius=7, bg_seed=0, noise=0.0, seed=0):
    """Textured background with one bright low-saturation disk following ``path`` (T, 2) pixels."""
    import cv2

    rng = np.random.default_rng(bg_seed)
    bg = cv2.GaussianBlur(rng.uniform(80, 200, (H, W)).astype(np.float32), (0, 0), 3)
    bgc = np.stack([bg, bg * 0.6, bg * 0.55], -1)
    frames = np.empty((T, H, W, 3), np.uint8)
    labels = np.zeros((T, H, W), np.uint8)
    nrng = np.random.default_rng(seed)
    for t in range(T):
        img = bgc.copy()
        m = np.zeros((H, W), np.uint8)
        if path is not None and np.all(np.isfinite(path[t])):
            cv2.circle(m, (int(round(path[t][0])), int(round(path[t][1]))), radius, 1, -1)
            img[m > 0] = (200, 200, 205)
            labels[t] = m
        if noise:
            img = img + nrng.normal(0, noise, img.shape)
        frames[t] = np.clip(img, 0, 255).astype(np.uint8)
    return frames, labels
