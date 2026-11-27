"""Load and execute NVIDIA's ORIGINAL metric code from the upstream evaluation script.

``scripts/cosmos_h_surgical_simulator_quant_eval.py`` imports torch and the Cosmos stack at
module level, so it cannot be imported on a CPU-only machine. Its metric functions, however, only
need NumPy / OpenCV / SciPy / scikit-image. This module parses the upstream file with ``ast``,
extracts exactly those top-level definitions (unmodified source), and executes them in an
isolated namespace. SurgOS uses them for:

* parity testing of SurgOS' re-implementation (tests/test_baseline_parity.py),
* the baseline arm of the baseline-vs-SurgOS comparison (surgos.baseline.compare).

Nothing in the upstream file is modified. The extracted source's SHA-256 is recorded so a parity
result can be tied to the exact upstream revision.
"""

from __future__ import annotations
import __future__ as _future

import ast
import hashlib
import json
import math
import os
import sys
import types
import typing
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

UPSTREAM_REL = Path("scripts/cosmos_h_surgical_simulator_quant_eval.py")

EXTRACT = [
    "NUM_FRAMES",
    "TIMESTEP_INTERVAL",
    "CHUNK_SIZE",
    "MAX_CHUNKS",
    "CHUNK_RANGES",
    "_split_mask_to_instances",
    "_chunk_mean",
    "_chunk_nanmedian",
    "compute_frame_decay",
    "GATCConfig",
    "_to_gray_float",
    "_grad_mag",
    "_dilate_mask",
    "_masked_zncc",
    "_shift_image",
    "_tool_presence_penalty",
    "compute_gatc",
    "TCDConfig",
    "_mask_centroid_xy",
    "_extract_centroids",
    "_tcd_frame",
    "compute_tcd",
    "_ci95",
    "aggregate_checkpoint_results",
]


class UpstreamUnavailable(RuntimeError):
    pass


class _Logger:
    def __getattr__(self, name):
        return lambda *a, **k: None


VENDOR_DIR = Path(__file__).resolve().parents[1] / "_vendor" / "nvidia_cosmos_h"
GROOT_REL = Path("cosmos_predict2/_src/predict2/action/datasets/gr00t_dreams/groot_configs.py")
_VENDORED = {UPSTREAM_REL: "quant_eval.py.upstream", GROOT_REL: "groot_configs.py.upstream"}


def find_upstream_file(rel: Path = UPSTREAM_REL, start: Path | None = None) -> tuple[Path, str]:
    """Locate an upstream file. Order: $SURGOS_UPSTREAM_REPO, an enclosing upstream checkout,
    then the byte-identical vendored copy. Returns (path, origin)."""
    env = os.environ.get("SURGOS_UPSTREAM_REPO")
    if env and (Path(env) / rel).is_file():
        return Path(env) / rel, "upstream-checkout($SURGOS_UPSTREAM_REPO)"
    here = (start or Path(__file__)).resolve()
    for p in [here, *here.parents]:
        cand = p / rel
        if cand.is_file():
            return cand, "upstream-checkout"
    vend = VENDOR_DIR / _VENDORED[rel]
    if vend.is_file():
        return vend, "vendored@" + vendored_commit()
    raise UpstreamUnavailable(f"could not locate {rel}")


def find_upstream(start: Path | None = None) -> Path:
    return find_upstream_file(UPSTREAM_REL, start)[0]


def vendored_commit() -> str:
    try:
        return json.loads((VENDOR_DIR / "UPSTREAM.json").read_text())["commit"][:12]
    except Exception:
        return "unknown"


@dataclass
class UpstreamMetrics:
    module: types.ModuleType
    path: Path
    origin: str
    source_sha256: str
    extracted_sha256: str
    names: list[str]


def load_upstream_metrics(path: str | Path | None = None) -> UpstreamMetrics:
    if path:
        p, origin = Path(path), "explicit"
    else:
        p, origin = find_upstream_file(UPSTREAM_REL)
    raw = p.read_bytes()
    src = raw.decode("utf-8")
    tree = ast.parse(src)
    keep: list[ast.stmt] = []
    found = set()
    for node in tree.body:
        name = None
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            name = node.name
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        elif isinstance(node, ast.Try):
            # the block that defines compute_ssim (skimage first, pytorch_msssim fallback)
            if any(isinstance(n, ast.FunctionDef) and n.name == "compute_ssim" for n in ast.walk(node)):
                keep.append(node)
                found.add("compute_ssim")
            continue
        if name in EXTRACT:
            keep.append(node)
            found.add(name)
    missing = set(EXTRACT) - found
    if missing or "compute_ssim" not in found:
        raise UpstreamUnavailable(f"upstream file {p} lacks expected definitions: {sorted(missing | ({'compute_ssim'} - found))}")
    mod = ast.Module(body=keep, type_ignores=[])
    code_src = ast.unparse(mod)
    modname = "surgos._upstream_quant_eval_metrics"
    module = types.ModuleType(modname)
    sys.modules[modname] = module  # dataclasses resolves annotations via sys.modules[cls.__module__]
    ns = module.__dict__
    ns.update(
        {
            "np": np,
            "cv2": cv2,
            "math": math,
            "torch": None,
            "linear_sum_assignment": linear_sum_assignment,
            "logger": _Logger(),
            "dataclass": dataclass,
            "Dict": dict,
            "List": list,
            "Optional": typing.Optional,
            "Sequence": typing.Sequence,
            "Tuple": tuple,
        }
    )
    code = compile(mod, str(p), "exec", flags=_future.annotations.compiler_flag, dont_inherit=True)
    exec(code, ns)
    return UpstreamMetrics(
        module=module,
        path=p,
        origin=origin,
        source_sha256=hashlib.sha256(raw).hexdigest(),
        extracted_sha256=hashlib.sha256(code_src.encode()).hexdigest(),
        names=sorted(found),
    )


def upstream_episode_eval(
    um: UpstreamMetrics, gt: np.ndarray, gen: np.ndarray, gt_unified: list | None, gt_inst: list | None, gen_inst: list | None, gatc_k: int = 3
) -> dict:
    """Reproduce the per-episode computation of upstream ``evaluate_checkpoint`` (phases 1 + 2) on given inputs.

    Masks are those of frames 1..T-1 (upstream segments ``gt_video[1:]`` / ``gen_video[1:]``).
    """
    m = um.module
    out = {"frame_decay": m.compute_frame_decay(gt, gen)}
    if gt_unified is not None:
        out["gatc"] = m.compute_gatc(gt[1:], gen[1:], gt_unified, m.GATCConfig(k_translation_px=gatc_k))
    if gt_inst is not None and gen_inst is not None:
        out["tcd"] = m.compute_tcd(gt_inst, gen_inst, gt.shape[1], gt.shape[2], m.TCDConfig())
    return out
