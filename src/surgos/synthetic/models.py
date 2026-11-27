"""SYNTHETIC stand-in "world models" with known behaviour, plus failure injection.

Each synthetic model maps (context scene, physical action sequence, seed) -> predicted video by
re-integrating the actions autoregressively and rendering, then applying a controlled distortion:

* ``faithful``     follows actions; small positional noise and mild blur/noise.
* ``drifting``     follows actions with accumulating positional error and progressive blur/colour drift.
* ``action_blind`` ignores actions: instruments follow a seed-driven smooth motion of similar magnitude.
* ``mirrored``     follows actions but with the image x-axis response sign-flipped.
* ``unstable``     follows actions but re-textures the background with a perturbation-dependent seed.

These models are SurgOS test fixtures. They are not, and do not approximate, Cosmos.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import cv2
import numpy as np

from surgos.synthetic.renderer import ARMS, Trajectory, integrate_actions, render, tissue_background

SYNTHETIC_MODELS = ("faithful", "drifting", "action_blind", "mirrored", "unstable")


@dataclass
class Scene:
    background_seed: int
    style: str
    start_tips: dict
    start_grip: dict


def _grip_from_actions(phys: np.ndarray) -> dict:
    from surgos.embodiments import get_embodiment
    from surgos.synthetic.renderer import EMBODIMENT

    spec = get_embodiment(EMBODIMENT)
    return {a: np.clip(phys[:, spec.group(f"arm_{a}_gripper").start], 0, 1) for a in ARMS}


def predict(model: str, scene: Scene, phys_actions: np.ndarray, seed: int, perturbation_key: str = "") -> tuple[np.ndarray, np.ndarray]:
    if model not in SYNTHETIC_MODELS:
        raise ValueError(f"unknown synthetic model {model!r}")
    # Same (model, seed) -> same noise realisation regardless of actions, mimicking a fixed sampler seed.
    rng = np.random.default_rng([seed, SYNTHETIC_MODELS.index(model)])
    N = phys_actions.shape[0]
    T = N + 1
    phys = phys_actions.copy()
    if model == "mirrored":
        # flip the commanded x axis -> image-x response reversed
        from surgos.embodiments import get_embodiment
        from surgos.synthetic.renderer import EMBODIMENT

        spec = get_embodiment(EMBODIMENT)
        for a in ARMS:
            phys[:, spec.group(f"arm_{a}_pose").start] *= -1
    tips = integrate_actions(phys, scene.start_tips)
    if model == "action_blind":
        tips = {}
        for a in ARMS:
            P = np.empty((T, 3))
            P[0] = scene.start_tips[a]
            v = np.zeros(3)
            for t in range(1, T):
                v = 0.85 * v + rng.normal(0, 0.0007, 3) * np.array([1, 1, 0.25])
                P[t] = P[t - 1] + v
            tips[a] = P
    noise_scale = {"faithful": 0.00025, "drifting": 0.0005, "action_blind": 0.00025, "mirrored": 0.00025, "unstable": 0.00025}[model]
    for a in ARMS:
        jitter = rng.normal(0, noise_scale, size=(T, 3))
        jitter[0] = 0
        if model == "drifting":
            jitter = np.cumsum(jitter, axis=0)  # accumulating error
        tips[a] = tips[a] + jitter * np.array([1, 1, 0.3])
    # constrain instruments to the same workspace as the ground-truth generator (renderer bounds)
    for a in ARMS:
        tips[a][:, 0] = np.clip(tips[a][:, 0], -0.034, 0.034)
        tips[a][:, 1] = np.clip(tips[a][:, 1], -0.018, 0.022)
        tips[a][:, 2] = np.clip(tips[a][:, 2], 0.06, 0.11)
    grip = _grip_from_actions(phys)
    grip = {a: np.concatenate([[scene.start_grip[a]], grip[a]]) for a in ARMS}
    traj = Trajectory(tips, grip, {a: np.ones(T, bool) for a in ARMS})
    bg_seed = scene.background_seed
    if model == "unstable" and perturbation_key:
        bg_seed = int(hashlib.sha1(perturbation_key.encode()).hexdigest()[:6], 16)
    bg = tissue_background(bg_seed, scene.style)
    frames, labels = render(bg, traj)
    frames = frames.astype(np.float32)
    for t in range(1, T):
        f = frames[t]
        if model == "drifting":
            sigma = 0.4 + 2.2 * t / T
            f = cv2.GaussianBlur(f, (0, 0), sigma)
            f = f * (1 - 0.25 * t / T) + np.array([30, 10, 0]) * (t / T)
        else:
            f = cv2.GaussianBlur(f, (0, 0), 0.5)
        f = f + rng.normal(0, 2.0, f.shape)
        frames[t] = f
    return np.clip(frames, 0, 255).astype(np.uint8), labels


# ----------------------------------------------------------------------
# Failure injection (labels are recorded by construction, independent of detectors)
# ----------------------------------------------------------------------
INJECTIONS = ("glitch", "collapse", "vanish", "teleport", "freeze", "reverse")

_LABEL = {
    "glitch": ("discontinuity", ["chunk_boundary_discontinuity", "fidelity_drop", "trajectory_jump", "inconsistent_tool_motion"]),
    "collapse": ("fidelity_drop", ["detail_loss", "discontinuity", "chunk_boundary_discontinuity"]),
    "vanish": ("tool_disappearance", ["discontinuity", "chunk_boundary_discontinuity", "fidelity_drop", "trajectory_jump", "inconsistent_tool_motion"]),
    "teleport": ("trajectory_jump", ["discontinuity", "chunk_boundary_discontinuity", "fidelity_drop", "inconsistent_tool_motion"]),
    "freeze": ("motion_freeze", ["inconsistent_tool_motion"]),
    "reverse": ("inconsistent_tool_motion", []),
}


def inject(
    kind: str, frames: np.ndarray, labels: np.ndarray, rng: np.random.Generator, scene: Scene | None = None, tips_fn=None
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Apply one failure to a predicted video in place-safe manner. Returns (frames, labels, event)."""
    T = frames.shape[0]
    f, lab = frames.copy(), labels.copy()
    if kind == "glitch":
        s = int(rng.integers(5, T - 3))
        f[s] = np.roll(f[s], (int(rng.choice([-1, 1]) * 9), int(rng.choice([-1, 1]) * 9)), axis=(0, 1))
        lab[s] = np.roll(lab[s], 0)  # masks follow the original scene content (shift is a render glitch)
        e = (s, s)
    elif kind == "collapse":
        s = int(rng.integers(6, T - 6))
        for t in range(s, s + 4):
            f[t] = np.clip(cv2.GaussianBlur(f[t].astype(np.float32), (0, 0), 4.0) + rng.normal(0, 18, f[t].shape), 0, 255).astype(np.uint8)
        e = (s, s + 3)
    elif kind == "vanish":
        s = int(rng.integers(6, T - 7))
        arm_id = int(rng.integers(1, 3))
        bg = tissue_background(scene.background_seed, scene.style) if scene else None
        for t in range(s, s + 5):
            sel = lab[t] == arm_id
            if bg is not None:
                f[t][sel] = bg[sel]
            lab[t][sel] = 0
        e = (s, s + 4)
    elif kind == "teleport":
        s = int(rng.integers(6, T - 4))
        arm_id = int(rng.integers(1, 3))
        dy, dx = 0, int(rng.choice([-1, 1]) * 28)
        bg = tissue_background(scene.background_seed, scene.style) if scene else None
        for t in range(s, s + 3):
            sel = lab[t] == arm_id
            moved = np.roll(sel, (dy, dx), axis=(0, 1))
            pix = f[t][sel].copy()
            if bg is not None:
                f[t][sel] = bg[sel]
            lab[t][sel] = 0
            f[t][moved] = pix.mean(axis=0) if pix.size else 150
            lab[t][moved & (lab[t] == 0)] = arm_id
        e = (s, s + 2)
    elif kind == "freeze":
        s = int(rng.integers(6, T - 6))
        for t in range(s, s + 5):
            f[t] = f[s - 1]
            lab[t] = lab[s - 1]
        e = (s, s + 4)
    else:
        raise ValueError(kind)
    cat, acceptable = _LABEL[kind]
    return f, lab, {"injection": kind, "category": cat, "acceptable": acceptable, "frame_start": int(e[0]), "frame_end": int(e[1])}


def reverse_window_actions(phys: np.ndarray, rng: np.random.Generator, arm_slice: slice, length: int = 8) -> tuple[np.ndarray, dict]:
    """Make the PREDICTION move against the command in a window by editing the actions the synthetic
    model integrates (the recorded/commanded actions stay unchanged). Returns modified actions + event."""
    N = phys.shape[0]
    s = int(rng.integers(13, N - length - 1))
    out = phys.copy()
    # per-step increments within chunks, negated in the window, re-accumulated
    inc = np.zeros((N, 3))
    for k in range(N):
        prev = np.zeros(3) if k % 12 == 0 else phys[k - 1, arm_slice]
        inc[k] = phys[k, arm_slice] - prev
    inc[s : s + length] *= -2.5
    for k in range(N):
        prev = np.zeros(3) if k % 12 == 0 else out[k - 1, arm_slice]
        out[k, arm_slice] = prev + inc[k]
    cat, acceptable = _LABEL["reverse"]
    # action k drives frame k+1
    return out, {"injection": "reverse", "category": cat, "acceptable": acceptable, "frame_start": s + 1, "frame_end": s + length}
