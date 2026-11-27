"""Reproducibility manifest: software versions, platform, upstream commit, input hashes."""

from __future__ import annotations

import importlib.metadata as im
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from surgos import RESULT_SCHEMA_VERSION, __version__

_PKGS = ["numpy", "scipy", "opencv-python-headless", "scikit-image", "pydantic", "imageio", "imageio-ffmpeg", "fastapi", "torch"]


def package_versions() -> dict:
    out = {}
    for p in _PKGS:
        try:
            out[p] = im.version(p)
        except im.PackageNotFoundError:
            out[p] = None
    return out


def git_info(path: Path) -> dict:
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=path, capture_output=True, text=True, timeout=5).stdout.strip() or None
        except Exception:
            return None

    commit = run("rev-parse", "HEAD")
    dirty = run("status", "--porcelain")
    return {"commit": commit, "dirty": bool(dirty) if dirty is not None else None, "remote": run("config", "--get", "remote.origin.url")}


def project_root() -> Path:
    """SurgOS source root (the directory containing pyproject.toml), when run from a checkout."""
    return Path(__file__).resolve().parents[3]


def repo_root() -> Path:
    """Upstream Cosmos-H-Surgical-Simulator checkout used for real-model commands.

    $SURGOS_UPSTREAM_REPO, else the directory above SurgOS if it is an upstream checkout, else the
    SurgOS project root (commands will then require --repo)."""
    env = os.environ.get("SURGOS_UPSTREAM_REPO")
    if env:
        return Path(env)
    parent = project_root().parent
    if (parent / "cosmos_predict2").is_dir():
        return parent
    return project_root()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def environment_record() -> dict:
    return {
        "result_schema": RESULT_SCHEMA_VERSION,
        "surgos_version": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "packages": package_versions(),
        "repository": git_info(project_root()),
        "upstream_reference": _upstream_reference(),
    }


def _upstream_reference() -> dict:
    from surgos.baseline.upstream import find_upstream_file

    try:
        p, origin = find_upstream_file()
        meta = json.loads((Path(__file__).resolve().parents[1] / "_vendor" / "nvidia_cosmos_h" / "UPSTREAM.json").read_text())
        return {"metric_source": str(p), "origin": origin, "vendored_commit": meta.get("commit")}
    except Exception as e:  # pragma: no cover
        return {"error": str(e)}
