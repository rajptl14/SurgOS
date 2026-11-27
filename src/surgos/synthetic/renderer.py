"""SYNTHETIC two-instrument surgical-like renderer for SurgOS validation.

Everything produced here is SYNTHETIC. It exists to verify that SurgOS metrics, detectors and
counterfactual analyses are implemented correctly on data with known ground truth (known actions,
known camera, exact masks, known injected failures). It says nothing about real surgical video
or about any real world model.

Geometry: pinhole camera (fx = fy = F_PX, principal point at the image centre), camera frame
x right / y down / z forward (metres). Each instrument is a shaft from a fixed off-screen entry
point to its 3-D tip, drawn as a thick low-saturation grey line with a two-jaw gripper.
Because the mask spans the shaft, its centroid moves by roughly half the tip displacement -
like real instrument masks, the centroid is not the tool tip.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from surgos.embodiments import COSMOS_CHUNK_SIZE, MAX_ACTION_DIM, get_embodiment
from surgos.io.actions import ROT6D_IDENTITY

H, W = 108, 192
F_PX = 160.0
Z0 = 0.08  # nominal tip depth (m)
EMBODIMENT = "surgos_synthetic_dual_arm"
ARMS = ("a", "b")
ENTRY = {"a": np.array([-30.0, H + 30.0]), "b": np.array([W + 30.0, H + 30.0])}
SHAFT_COLOR = {"a": (170, 170, 172), "b": (140, 141, 145)}


def project(P: np.ndarray) -> np.ndarray:
    """Pinhole projection of (..., 3) camera-frame points to (..., 2) pixels."""
    return np.stack([F_PX * P[..., 0] / P[..., 2] + W / 2.0, F_PX * P[..., 1] / P[..., 2] + H / 2.0], axis=-1)


def tissue_background(seed: int, style: str = "suturing") -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.zeros((H, W, 3), np.float32)
    for scale, amp in ((24, 1.0), (10, 0.5), (4, 0.25)):
        n = rng.normal(size=(H // 2 + 1, W // 2 + 1)).astype(np.float32)
        n = cv2.resize(n, (W, H), interpolation=cv2.INTER_CUBIC)
        n = cv2.GaussianBlur(n, (0, 0), scale / 3)
        base[..., 0] += amp * n
    base[..., 0] = (base[..., 0] - base[..., 0].min()) / (np.ptp(base[..., 0]) + 1e-6)
    hue = (175, 120, 115) if style == "suturing" else (190, 95, 90)
    img = np.empty((H, W, 3), np.float32)
    for c in range(3):
        img[..., c] = hue[c] * (0.65 + 0.5 * base[..., 0])
    # vessel-like structures
    for _ in range(4):
        pts = np.cumsum(rng.normal(0, 6, size=(12, 2)), axis=0) + rng.uniform([0, 0], [W, H])
        cv2.polylines(img, [pts.astype(np.int32)], False, (120, 40, 45), 1, cv2.LINE_AA)
    return np.clip(img, 0, 255).astype(np.uint8)


@dataclass
class Trajectory:
    tips: dict  # arm -> (T, 3) tip positions (m)
    grip: dict  # arm -> (T,) opening in [0, 1]
    visible: dict = field(default_factory=dict)  # arm -> (T,) bool


def sample_trajectory(seed: int, T: int, style: str = "suturing") -> Trajectory:
    rng = np.random.default_rng(seed)
    tips, grip = {}, {}
    speed = 0.0008 if style == "suturing" else 0.0011  # m per frame scale (≈1.6 / 2.2 px at Z0)
    for _i, a in enumerate(ARMS):
        start = np.array([(-0.018 if a == "a" else 0.018) + rng.normal(0, 0.004), rng.normal(0.004, 0.004), Z0 + rng.normal(0, 0.004)])
        v = np.zeros(3)
        P = np.empty((T, 3))
        P[0] = start
        for t in range(1, T):
            v = 0.85 * v + rng.normal(0, speed * 0.6, 3) * np.array([1.0, 1.0, 0.25])
            P[t] = P[t - 1] + v
            # keep the tip in view
            P[t, 0] = np.clip(P[t, 0], -0.03, 0.03)
            P[t, 1] = np.clip(P[t, 1], -0.014, 0.018)
            P[t, 2] = np.clip(P[t, 2], 0.065, 0.1)
        tips[a] = P
        g = 0.5 + 0.4 * np.sin(np.linspace(0, rng.uniform(2, 6), T) + rng.uniform(0, 6))
        grip[a] = np.clip(g, 0, 1)
    return Trajectory(tips, grip, {a: np.ones(T, bool) for a in ARMS})


def render(background: np.ndarray, traj: Trajectory, tip_offsets: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Render frames and exact instance labels (1 = arm a, 2 = arm b)."""
    T = next(iter(traj.tips.values())).shape[0]
    frames = np.empty((T, H, W, 3), np.uint8)
    labels = np.zeros((T, H, W), np.uint8)
    for t in range(T):
        img = background.copy()
        lab = np.zeros((H, W), np.uint8)
        for k, a in enumerate(ARMS, start=1):
            if not traj.visible[a][t]:
                continue
            tip = project(traj.tips[a][t])
            if tip_offsets and a in tip_offsets:
                tip = tip + tip_offsets[a][t]
            thick = max(4, int(round(7 * Z0 / traj.tips[a][t, 2])))
            m = np.zeros((H, W), np.uint8)
            p0, p1 = tuple(np.round(ENTRY[a]).astype(int)), tuple(np.round(tip).astype(int))
            cv2.line(m, p0, p1, 1, thick, cv2.LINE_AA)
            d = tip - ENTRY[a]
            d = d / (np.linalg.norm(d) + 1e-9)
            nrm = np.array([-d[1], d[0]])
            op = 2 + 5 * traj.grip[a][t]
            for s in (-1, 1):
                jaw = tip + d * 7 + s * nrm * op
                cv2.line(m, p1, tuple(np.round(jaw).astype(int)), 1, 2, cv2.LINE_AA)
            sel = m > 0
            img[sel] = SHAFT_COLOR[a]
            # specular stripe for texture inside the tool (gives GATC gradients)
            stripe = np.zeros((H, W), np.uint8)
            cv2.line(stripe, p0, p1, 1, max(1, thick // 4), cv2.LINE_AA)
            img[(stripe > 0) & sel] = (215, 215, 218)
            lab[sel & (lab == 0)] = k
        frames[t] = img
        labels[t] = lab
    return frames, labels


def actions_from_trajectory(traj: Trajectory, chunk_size: int = COSMOS_CHUNK_SIZE) -> np.ndarray:
    """Physical 44D actions in the Cosmos chunk-relative convention.

    Action k of chunk c (global index i = 12c + k) is the tip position at frame i + 1 relative to
    the tip position at the chunk reference frame 12c (lag 0), with identity relative rotation.
    """
    spec = get_embodiment(EMBODIMENT)
    T = next(iter(traj.tips.values())).shape[0]
    N = T - 1
    A = np.zeros((N, MAX_ACTION_DIM))
    for a in ARMS:
        pg = spec.group(f"arm_{a}_pose")
        gg = spec.group(f"arm_{a}_gripper")
        for i in range(N):
            ref = (i // chunk_size) * chunk_size
            A[i, pg.start : pg.start + 3] = traj.tips[a][i + 1] - traj.tips[a][ref]
            A[i, pg.start + 3 : pg.end] = ROT6D_IDENTITY
            A[i, gg.start] = traj.grip[a][i + 1]
    return A


def integrate_actions(phys: np.ndarray, start_tips: dict, chunk_size: int = COSMOS_CHUNK_SIZE) -> dict:
    """Inverse of :func:`actions_from_trajectory` for the translation part (autoregressive)."""
    spec = get_embodiment(EMBODIMENT)
    N = phys.shape[0]
    out = {}
    for a in ARMS:
        pg = spec.group(f"arm_{a}_pose")
        P = np.empty((N + 1, 3))
        P[0] = start_tips[a]
        for i in range(N):
            ref = (i // chunk_size) * chunk_size
            P[i + 1] = P[ref] + phys[i, pg.start : pg.start + 3]
        out[a] = P
    return out
