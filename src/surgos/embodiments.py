"""Embodiment metadata and unified 44D action layouts.

This module *mirrors* the action layouts defined upstream in
``cosmos_predict2/_src/predict2/action/datasets/gr00t_dreams/groot_configs.py``
(``EMBODIMENT_REGISTRY``, ``MAX_ACTION_DIM``) and documented in
``scripts/README_ACTION_SPACE.md``. SurgOS does not import the upstream module (it
requires the full Cosmos/torch stack); instead ``tests/test_embodiments.py`` parses the
upstream source and fails if timestep intervals or action keys drift.

Layout assumption (documented, verified by the drift test against key order only):
the model-facing action vector is the concatenation of the embodiment's
``action_keys`` in registry order (``ConcatTransform.action_concat_order``), each
``rel_xyz_rot6d`` key contributing 9 dims (xyz 3 + rot6d 6), followed by zero padding
to 44 dims.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

MAX_ACTION_DIM = 44
COSMOS_NUM_FRAMES = 13  # 1 context + 12 predicted frames per autoregressive chunk
COSMOS_CHUNK_SIZE = 12  # action timesteps per chunk

GroupKind = Literal[
    "pose_rel_xyz_rot6d",  # xyz relative to chunk reference (3) + rot6d relative (6)
    "delta_xyz",  # per-step delta translation (already a delta)
    "joints_relative",  # joint angles relative to reference state
    "gripper",  # absolute gripper opening
    "binary",  # binary button / switch
    "continuous",  # continuous pass-through (e.g. thumbstick)
    "state_cond",  # absolute state conditioning (CMR dims 30-43)
]


@dataclass(frozen=True)
class ChannelGroup:
    name: str  # upstream key without the "action." prefix
    start: int
    end: int  # exclusive
    kind: GroupKind
    arm: str | None = None  # logical arm identifier for pose / gripper groups

    @property
    def size(self) -> int:
        return self.end - self.start

    @property
    def translation_slice(self) -> slice | None:
        if self.kind in ("pose_rel_xyz_rot6d", "delta_xyz"):
            return slice(self.start, self.start + 3)
        return None

    @property
    def rotation_slice(self) -> slice | None:
        if self.kind == "pose_rel_xyz_rot6d":
            return slice(self.start + 3, self.start + 9)
        return None


@dataclass(frozen=True)
class EmbodimentSpec:
    tag: str
    robot: str
    timestep_interval: int | None
    groups: tuple[ChannelGroup, ...]
    native_dim_variable: bool = False
    translation_frame: str = "unspecified"
    notes: str = ""
    synthetic: bool = False
    extra: dict = field(default_factory=dict)

    @property
    def native_dim(self) -> int:
        return max((g.end for g in self.groups), default=0)

    @property
    def arms(self) -> list[str]:
        out: list[str] = []
        for g in self.groups:
            if g.arm and g.arm not in out:
                out.append(g.arm)
        return out

    def group(self, name: str) -> ChannelGroup:
        for g in self.groups:
            if g.name == name:
                return g
        raise KeyError(f"{self.tag}: no channel group named {name!r}")

    def pose_group_for_arm(self, arm: str) -> ChannelGroup | None:
        for g in self.groups:
            if g.arm == arm and g.kind in ("pose_rel_xyz_rot6d", "delta_xyz"):
                return g
        return None

    def to_dict(self) -> dict:
        return {
            "tag": self.tag,
            "robot": self.robot,
            "timestep_interval": self.timestep_interval,
            "native_dim": None if self.native_dim_variable else self.native_dim,
            "padding": None if self.native_dim_variable else MAX_ACTION_DIM - self.native_dim,
            "translation_frame": self.translation_frame,
            "synthetic": self.synthetic,
            "notes": self.notes,
            "arms": self.arms,
            "groups": [{"name": g.name, "start": g.start, "end": g.end, "kind": g.kind, "arm": g.arm} for g in self.groups],
        }


def _build(keys: list[tuple[str, GroupKind, int, str | None]]) -> tuple[ChannelGroup, ...]:
    out = []
    cur = 0
    for name, kind, size, arm in keys:
        out.append(ChannelGroup(name, cur, cur + size, kind, arm))
        cur += size
    return tuple(out)


def _dual_arm(p1: str, g1: str, p2: str, g2: str, a1: str, a2: str) -> tuple[ChannelGroup, ...]:
    return _build(
        [
            (p1, "pose_rel_xyz_rot6d", 9, a1),
            (g1, "gripper", 1, a1),
            (p2, "pose_rel_xyz_rot6d", 9, a2),
            (g2, "gripper", 1, a2),
        ]
    )


_PSM = ("psm1_pose", "psm1_gripper", "psm2_pose", "psm2_gripper", "psm1", "psm2")

_CMR_GROUPS = _build(
    [
        ("left_pose", "pose_rel_xyz_rot6d", 9, "left"),
        ("left_gripper", "gripper", 1, "left"),
        ("right_pose", "pose_rel_xyz_rot6d", 9, "right"),
        ("right_gripper", "gripper", 1, "right"),
        ("left_energy", "binary", 1, "left"),
        ("right_energy", "binary", 1, "right"),
        ("thumbstick_x_left", "continuous", 1, None),
        ("thumbstick_x_right", "continuous", 1, None),
        ("thumbstick_y_left", "continuous", 1, None),
        ("thumbstick_y_right", "continuous", 1, None),
        ("thumbstickBtn_left", "binary", 1, None),
        ("thumbstickBtn_right", "binary", 1, None),
        ("clutchBtn_left", "binary", 1, None),
        ("clutchBtn_right", "binary", 1, None),
        ("cond_hapticengaged_left", "state_cond", 1, None),
        ("cond_hapticengaged_right", "state_cond", 1, None),
        ("cond_armlinkedtohaptic_left", "state_cond", 1, None),
        ("cond_armlinkedtohaptic_right", "state_cond", 1, None),
        ("cond_arm_0_instrtype", "state_cond", 1, None),
        ("cond_arm_1_instrtype", "state_cond", 1, None),
        ("cond_arm_2_instrtype", "state_cond", 1, None),
        ("cond_arm_3_instrtype", "state_cond", 1, None),
        ("cond_arm_0_color", "state_cond", 1, None),
        ("cond_arm_1_color", "state_cond", 1, None),
        ("cond_arm_2_color", "state_cond", 1, None),
        ("cond_arm_3_color", "state_cond", 1, None),
        ("cond_electroSurgeryMode_left", "state_cond", 1, None),
        ("cond_electroSurgeryMode_right", "state_cond", 1, None),
    ]
)


def _dvrk_like(tag: str, robot: str, interval: int, keys=_PSM, notes: str = "") -> EmbodimentSpec:
    return EmbodimentSpec(tag, robot, interval, _dual_arm(*keys), notes=notes)


EMBODIMENTS: dict[str, EmbodimentSpec] = {
    "cmr_versius": EmbodimentSpec(
        "cmr_versius",
        "CMR Surgical Versius",
        6,
        _CMR_GROUPS,
        translation_frame="camera (endoscope) frame, relative to chunk-start pose; motion-scaled to instrument space",
        notes=(
            "Hand-controller poses mapped to instrument space via translation/rotation scaling "
            "(README_ACTION_SPACE.md). Dims 30-43 are absolute state conditioning."
        ),
    ),
    "dvrk": _dvrk_like("dvrk", "da Vinci Research Kit (JHU stereo)", 5),
    "jhu_dvrk_mono": _dvrk_like("jhu_dvrk_mono", "dVRK JHU (monocular)", 5),
    "dvrk_ucb": _dvrk_like("dvrk_ucb", "dVRK UC Berkeley", 3),
    "dvrk_obuda": _dvrk_like("dvrk_obuda", "dVRK Obuda University", 5),
    "dvrk_ucsd": _dvrk_like(
        "dvrk_ucsd",
        "dVRK UCSD Surgical Learning",
        3,
        keys=(
            "psm_retraction_pose",
            "psm_retraction_gripper",
            "psm_cutter_pose",
            "psm_cutter_gripper",
            "retraction",
            "cutter",
        ),
    ),
    "dvrk_stanford_real": _dvrk_like("dvrk_stanford_real", "dVRK Stanford (Euler RPY input)", 3),
    "hamlyn_30hz": _dvrk_like(
        "hamlyn_30hz",
        "Hamlyn Centre dVRK",
        3,
        keys=(
            "left_arm_pose",
            "left_arm_gripper",
            "right_arm_pose",
            "right_arm_gripper",
            "left",
            "right",
        ),
    ),
    "jhu_lscr_miracle": _dvrk_like("jhu_lscr_miracle", "JHU LSCR MIRACLE", 1),
    "jhu_lscr_smarts": _dvrk_like("jhu_lscr_smarts", "JHU LSCR SMARTS", 1),
    "turin_mitic_ex_vivo": EmbodimentSpec(
        "turin_mitic_ex_vivo",
        "Turin MITIC",
        3,
        _build([("psm1_pose", "pose_rel_xyz_rot6d", 9, "psm1"), ("psm2_pose", "pose_rel_xyz_rot6d", 9, "psm2")]),
    ),
    "rob_surgical": EmbodimentSpec(
        "rob_surgical",
        "Rob Surgical bitrack",
        3,
        _build(
            [
                ("left_pose", "pose_rel_xyz_rot6d", 9, "left"),
                ("right_pose", "pose_rel_xyz_rot6d", 9, "right"),
                ("lap_pose", "pose_rel_xyz_rot6d", 9, "lap"),
                ("aux_pose", "pose_rel_xyz_rot6d", 9, "aux"),
            ]
        ),
    ),
    "polyu_sim": EmbodimentSpec(
        "polyu_sim",
        "PolyU Simulated",
        3,
        _build([("psm_cartesian_pose", "pose_rel_xyz_rot6d", 9, "psm"), ("psm_gripper", "gripper", 1, "psm")]),
    ),
    "tud_tundra": EmbodimentSpec(
        "tud_tundra",
        "TUD TUNDRA UR5e",
        3,
        _build([("eef_pose", "pose_rel_xyz_rot6d", 9, "eef"), ("gripper", "gripper", 1, "eef")]),
    ),
    "moon": EmbodimentSpec(
        "moon",
        "Moon Surgical Maestro",
        3,
        _build([("right_arm_delta_xyz", "delta_xyz", 3, "right"), ("left_arm_delta_xyz", "delta_xyz", 3, "left")]),
        notes="Delta-XYZ only; no rotations or grippers.",
    ),
    "ustc_torin": EmbodimentSpec(
        "ustc_torin",
        "USTC Torin",
        2,
        # Joint count is dataset dependent; 6 DOF per arm is the documented typical case.
        _build([("left_joints", "joints_relative", 6, "left"), ("right_joints", "joints_relative", 6, "right")]),
        native_dim_variable=True,
        notes="Joint-space actions; width depends on dataset (typically 2x6). Image-space ARC is unavailable.",
    ),
    # SurgOS synthetic benchmark embodiment (NOT an upstream embodiment).
    "surgos_synthetic_dual_arm": EmbodimentSpec(
        "surgos_synthetic_dual_arm",
        "SYNTHETIC two-instrument renderer (SurgOS validation only)",
        1,
        _dual_arm("arm_a_pose", "arm_a_gripper", "arm_b_pose", "arm_b_gripper", "a", "b"),
        translation_frame="synthetic pinhole camera frame (x right, y down, z forward), metres",
        synthetic=True,
        notes="Synthetic validation embodiment. Not a real robot.",
    ),
}

UPSTREAM_EMBODIMENT_TAGS = [k for k, v in EMBODIMENTS.items() if not v.synthetic]


def get_embodiment(tag: str) -> EmbodimentSpec:
    try:
        return EMBODIMENTS[tag]
    except KeyError as e:
        raise KeyError(f"Unknown embodiment {tag!r}. Known: {sorted(EMBODIMENTS)}") from e
