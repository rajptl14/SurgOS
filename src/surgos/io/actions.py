"""Action-sequence representation, validation, (de)normalization and frame alignment.

Conventions (mirroring the upstream Cosmos-H-Surgical-Simulator pipeline):

* A stitched episode of ``n_chunks`` autoregressive chunks has ``T = 1 + 12 * n_chunks``
  video frames and ``N = 12 * n_chunks`` action timesteps (``inference_open_h.py``).
* Model-facing actions are mean-std normalized per action key
  (``StateActionTransform``; ``x_norm = (x - mean) / std``, identity where ``std == 0``).
* ``rel_xyz_rot6d`` translations are *cumulative relative to the chunk's reference
  state* (the state at the chunk's first frame), not per-step deltas
  (``convert_to_hybrid_relative``). ``delta_xyz`` (Moon) is already a per-step delta.
* Alignment assumption (configurable, ``action_lag``): action ``i`` (global index) is the
  command whose effect is visible at predicted frame ``i + 1 + action_lag``. With the
  default ``action_lag = 0`` this matches how upstream conditions 12 predicted frames on
  12 actions. ARC's lag analysis reports the empirically best lag on ground truth.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

from surgos.embodiments import COSMOS_CHUNK_SIZE, MAX_ACTION_DIM, EmbodimentSpec, get_embodiment

ActionSpace = Literal["normalized", "physical"]

ROT6D_IDENTITY = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])  # column convention [r00,r10,r20,r01,r11,r21]


class ActionValidationError(ValueError):
    pass


@dataclass
class NormalizationStats:
    """Per-dimension mean/std over the 44D layout. Dims without stats use identity (mean 0, std 1)."""

    mean: np.ndarray
    std: np.ndarray
    covered: np.ndarray  # bool mask: dims for which statistics were actually provided
    source: str = "unspecified"

    @classmethod
    def identity(cls, dim: int = MAX_ACTION_DIM) -> NormalizationStats:
        return cls(np.zeros(dim), np.ones(dim), np.zeros(dim, dtype=bool), "identity")

    @classmethod
    def from_cosmos_stats(cls, payload: dict, embodiment: EmbodimentSpec, source: str = "dict") -> NormalizationStats:
        """Parse an upstream ``stats_cosmos*.json`` payload (``{"action.<key>": {"mean": [...], "std": [...]}}``).

        Also accepts the nested form ``{"action": {"<key>": {...}}}``.
        """
        mean = np.zeros(MAX_ACTION_DIM)
        std = np.ones(MAX_ACTION_DIM)
        covered = np.zeros(MAX_ACTION_DIM, dtype=bool)
        nested = payload.get("action") if isinstance(payload.get("action"), dict) else None
        for g in embodiment.groups:
            entry = payload.get(f"action.{g.name}")
            if entry is None and nested is not None:
                entry = nested.get(g.name)
            if entry is None:
                continue
            m = np.atleast_1d(np.asarray(entry["mean"], dtype=np.float64))
            s = np.atleast_1d(np.asarray(entry["std"], dtype=np.float64))
            if m.size != g.size or s.size != g.size:
                raise ActionValidationError(f"stats for action.{g.name} have size {m.size}/{s.size}, layout expects {g.size}")
            mean[g.start : g.end] = m
            std[g.start : g.end] = s
            covered[g.start : g.end] = True
        return cls(mean, std, covered, source)

    @classmethod
    def from_file(cls, path: str | Path, embodiment: EmbodimentSpec) -> NormalizationStats:
        with open(path) as f:
            return cls.from_cosmos_stats(json.load(f), embodiment, source=str(path))

    def normalize(self, x: np.ndarray) -> np.ndarray:
        safe = self.std != 0
        out = np.array(x, dtype=np.float64, copy=True)
        out[..., safe] = (x[..., safe] - self.mean[safe]) / self.std[safe]
        return out

    def denormalize(self, z: np.ndarray) -> np.ndarray:
        # Exact inverse of ``normalize`` (identity where std == 0). Note: upstream
        # Normalizer.unnormalize returns ``mean`` where std == 0, which is not an exact
        # inverse of its forward pass; SurgOS keeps the round trip exact.
        safe = self.std != 0
        out = np.array(z, dtype=np.float64, copy=True)
        out[..., safe] = z[..., safe] * self.std[safe] + self.mean[safe]
        return out

    def to_dict(self) -> dict:
        return {
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "covered": self.covered.tolist(),
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, d: dict) -> NormalizationStats:
        return cls(
            np.asarray(d["mean"], float),
            np.asarray(d["std"], float),
            np.asarray(d["covered"], bool),
            d.get("source", "dict"),
        )


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    info: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict:
        return {"ok": self.ok, "errors": self.errors, "warnings": self.warnings, "info": self.info}


@dataclass
class ActionSequence:
    values: np.ndarray  # (N, 44)
    embodiment: str
    space: ActionSpace = "normalized"
    stats: NormalizationStats | None = None
    chunk_size: int = COSMOS_CHUNK_SIZE
    action_lag: int = 0

    def __post_init__(self) -> None:
        v = np.asarray(self.values, dtype=np.float64)
        if v.ndim != 2:
            raise ActionValidationError(f"actions must be 2-D (N, D); got shape {v.shape}")
        spec = self.spec
        if v.shape[1] > MAX_ACTION_DIM:
            raise ActionValidationError(f"action width {v.shape[1]} exceeds unified width {MAX_ACTION_DIM}")
        if v.shape[1] < MAX_ACTION_DIM:
            if not spec.native_dim_variable and v.shape[1] != spec.native_dim:
                raise ActionValidationError(f"{self.embodiment}: native action width is {spec.native_dim}, got {v.shape[1]}")
            v = np.concatenate([v, np.zeros((v.shape[0], MAX_ACTION_DIM - v.shape[1]))], axis=1)
        self.values = v
        if self.space not in ("normalized", "physical"):
            raise ActionValidationError(f"unknown action space {self.space!r}")

    @property
    def spec(self) -> EmbodimentSpec:
        return get_embodiment(self.embodiment)

    @property
    def n(self) -> int:
        return int(self.values.shape[0])

    def physical(self) -> np.ndarray:
        """Return actions in physical units. Raises if normalized without statistics."""
        if self.space == "physical":
            return self.values.copy()
        if self.stats is None or not self.stats.covered.any():
            raise ActionValidationError(
                "actions are normalized but no normalization statistics were provided; physical quantities (direction, magnitude, zero-motion) are undefined"
            )
        return self.stats.denormalize(self.values)

    def has_physical(self) -> bool:
        return self.space == "physical" or (self.stats is not None and bool(self.stats.covered.any()))

    def with_physical(self, phys: np.ndarray) -> ActionSequence:
        """Return a copy carrying ``phys`` (physical units) re-expressed in this sequence's space."""
        vals = phys if self.space == "physical" else self.stats.normalize(phys)  # type: ignore[union-attr]
        return ActionSequence(vals, self.embodiment, self.space, self.stats, self.chunk_size, self.action_lag)

    # ------------------------------------------------------------------
    # Translation extraction
    # ------------------------------------------------------------------
    def incremental_translation(self, arm: str) -> np.ndarray:
        """Per-step commanded translation (N, 3) for ``arm`` in physical units.

        For ``pose_rel_xyz_rot6d`` (chunk-relative cumulative): ``du_k = u_k - u_{k-1}`` with
        ``u_{-1} = 0`` at each chunk start (the chunk reference pose). For ``delta_xyz`` the
        values are already per-step deltas.
        """
        g = self.spec.pose_group_for_arm(arm)
        if g is None:
            raise ActionValidationError(f"{self.embodiment}: arm {arm!r} has no translational channel")
        phys = self.physical()[:, g.translation_slice]
        if g.kind == "delta_xyz":
            return phys
        out = np.zeros_like(phys)
        for k in range(self.n):
            within = k % self.chunk_size
            prev = np.zeros(3) if within == 0 else phys[k - 1]
            out[k] = phys[k] - prev
        return out

    def translational_arms(self) -> list[str]:
        return [a for a in self.spec.arms if self.spec.pose_group_for_arm(a) is not None]

    def to_meta(self) -> dict:
        return {
            "embodiment": self.embodiment,
            "space": self.space,
            "chunk_size": self.chunk_size,
            "action_lag": self.action_lag,
            "n": self.n,
            "stats": self.stats.to_dict() if self.stats is not None else None,
        }


def expected_frame_count(n_actions: int) -> int:
    return n_actions + 1


def validate_actions(
    seq: ActionSequence,
    n_video_frames: int | None = None,
    rot6d_tol: float = 0.05,
    z_outlier: float = 10.0,
) -> ValidationReport:
    """Validate an action sequence against the unified 44D layout and (optionally) a video."""
    rep = ValidationReport()
    spec = seq.spec
    v = seq.values
    rep.info.update(
        {
            "embodiment": spec.tag,
            "n_actions": seq.n,
            "native_dim": None if spec.native_dim_variable else spec.native_dim,
            "space": seq.space,
            "stats_available": seq.has_physical(),
        }
    )
    if not np.all(np.isfinite(v)):
        bad = np.argwhere(~np.isfinite(v))
        rep.errors.append(f"{len(bad)} non-finite action values (first at step {bad[0][0]}, dim {bad[0][1]})")
    if not spec.native_dim_variable:
        pad = v[:, spec.native_dim :]
        if pad.size and np.any(pad != 0):
            dims = sorted(set(np.argwhere(pad != 0)[:, 1] + spec.native_dim))
            rep.errors.append(f"padding dims beyond native width {spec.native_dim} are non-zero: {dims[:8]}")
    if seq.n == 0:
        rep.errors.append("empty action sequence")
    if seq.n % seq.chunk_size != 0:
        rep.warnings.append(f"{seq.n} actions is not a multiple of chunk size {seq.chunk_size}")
    if n_video_frames is not None:
        exp = expected_frame_count(seq.n)
        rep.info["n_video_frames"] = n_video_frames
        if n_video_frames != exp:
            msg = f"video has {n_video_frames} frames; {seq.n} actions imply {exp} (1 context + N)"
            if abs(n_video_frames - exp) > seq.chunk_size:
                rep.errors.append(msg)
            else:
                rep.warnings.append(msg + "; analysis will use the overlapping prefix")
    if seq.space == "normalized":
        # Only continuous kinematic channels are checked: sparse controls (buttons, thumbsticks) have tiny
        # standard deviations, so rare genuine activations legitimately reach very large |z|.
        kin = [g for g in spec.groups if g.kind in ("pose_rel_xyz_rot6d", "delta_xyz", "joints_relative", "gripper")]
        rep.info["max_abs_z"] = {g.name: float(np.abs(v[:, g.start : g.end]).max()) for g in spec.groups} if np.all(np.isfinite(v)) and seq.n else {}
        if np.all(np.isfinite(v)) and any(np.any(np.abs(v[:, g.start : g.end]) > z_outlier) for g in kin):
            rep.warnings.append(f"kinematic (pose/gripper) normalized actions contain |z| > {z_outlier}; check normalization statistics")
        if not seq.has_physical():
            rep.warnings.append(
                "no normalization statistics: physical direction/magnitude analyses (ARC, zero-motion counterfactuals) will be reported as unavailable"
            )
    if seq.has_physical() and not rep.errors:
        phys = seq.physical()
        for g in spec.groups:
            block = phys[:, g.start : g.end]
            if g.kind == "binary" and not np.all(np.isin(np.round(block, 6), [0.0, 1.0])):
                rep.warnings.append(f"binary channel {g.name} has non-binary physical values")
            if g.kind == "pose_rel_xyz_rot6d":
                r = block[:, 3:9]
                c1, c2 = r[:, 0:3], r[:, 3:6]
                n1, n2 = np.linalg.norm(c1, axis=1), np.linalg.norm(c2, axis=1)
                dot = np.abs(np.sum(c1 * c2, axis=1))
                if np.any(np.abs(n1 - 1) > rot6d_tol) or np.any(np.abs(n2 - 1) > rot6d_tol) or np.any(dot > rot6d_tol):
                    rep.warnings.append(f"{g.name}: rot6d columns deviate from orthonormal (tol {rot6d_tol}); possibly not in physical space")
    return rep


def load_actions(path: str | Path) -> np.ndarray:
    p = Path(path)
    if p.suffix == ".npy":
        return np.load(p)
    if p.suffix == ".npz":
        with np.load(p) as z:
            key = "actions" if "actions" in z else next(iter(z.keys()))
            return z[key]
    if p.suffix == ".json":
        with open(p) as f:
            d = json.load(f)
        return np.asarray(d["actions"] if isinstance(d, dict) else d, dtype=np.float64)
    if p.suffix == ".csv":
        return np.loadtxt(p, delimiter=",", ndmin=2)
    raise ActionValidationError(f"unsupported action file type: {p.suffix}")
