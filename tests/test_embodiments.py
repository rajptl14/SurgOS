"""Drift test: SurgOS embodiment layouts must mirror the upstream EMBODIMENT_REGISTRY."""

import ast
import hashlib
import json
from pathlib import Path

import pytest

from surgos.baseline.upstream import GROOT_REL, find_upstream_file
from surgos.embodiments import EMBODIMENTS, MAX_ACTION_DIM, UPSTREAM_EMBODIMENT_TAGS

UPSTREAM, ORIGIN = find_upstream_file(GROOT_REL)


def _upstream_registry():
    tree = ast.parse(UPSTREAM.read_text())
    reg, max_dim = None, None
    for node in tree.body:
        tgt = node.target if isinstance(node, ast.AnnAssign) else (node.targets[0] if isinstance(node, ast.Assign) else None)
        if isinstance(tgt, ast.Name) and tgt.id == "EMBODIMENT_REGISTRY":
            reg = node.value
        if isinstance(tgt, ast.Name) and tgt.id == "MAX_ACTION_DIM":
            max_dim = node.value.value
    out = {}
    for k, v in zip(reg.keys, reg.values):
        entry = {}
        for kk, vv in zip(v.keys, v.values):
            if isinstance(kk, ast.Constant) and kk.value == "timestep_interval":
                entry["timestep_interval"] = vv.value
            if isinstance(kk, ast.Constant) and kk.value == "action_keys":
                entry["action_keys"] = [e.value for e in vv.elts]
        out[k.value] = entry
    return out, max_dim


def test_max_action_dim_matches_upstream():
    _, max_dim = _upstream_registry()
    assert max_dim == MAX_ACTION_DIM == 44


def test_every_upstream_embodiment_is_mirrored():
    reg, _ = _upstream_registry()
    for tag, entry in reg.items():
        assert tag in EMBODIMENTS, f"upstream embodiment {tag} missing in SurgOS"
        spec = EMBODIMENTS[tag]
        assert spec.timestep_interval == entry["timestep_interval"], tag
        assert [f"action.{g.name}" for g in spec.groups] == entry["action_keys"], tag


def test_cmr_layout_matches_readme():
    cmr = EMBODIMENTS["cmr_versius"]
    assert cmr.native_dim == 44 and cmr.timestep_interval == 6
    assert (cmr.group("left_pose").start, cmr.group("right_gripper").start, cmr.group("clutchBtn_right").start) == (0, 19, 29)
    assert cmr.group("cond_hapticengaged_left").start == 30 and cmr.group("cond_electroSurgeryMode_right").end == 44


@pytest.mark.parametrize("tag,dim", [("rob_surgical", 36), ("jhu_dvrk_mono", 20), ("turin_mitic_ex_vivo", 18), ("polyu_sim", 10), ("moon", 6)])
def test_native_dims_match_readme(tag, dim):
    assert EMBODIMENTS[tag].native_dim == dim


def test_synthetic_embodiment_is_flagged():
    assert EMBODIMENTS["surgos_synthetic_dual_arm"].synthetic
    assert "surgos_synthetic_dual_arm" not in UPSTREAM_EMBODIMENT_TAGS


def test_vendored_upstream_files_are_byte_identical():
    """Vendored copies must match the recorded checksums, and the live upstream files when present."""
    vend = Path(__file__).resolve().parents[1] / "src/surgos/_vendor/nvidia_cosmos_h"
    meta = json.loads((vend / "UPSTREAM.json").read_text())
    for name, info in meta["files"].items():
        data = (vend / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == info["sha256"], name
        live = Path(__file__).resolve().parents[2] / info["upstream_path"]
        if live.exists():
            assert live.read_bytes() == data, f"vendored {name} differs from upstream checkout"
