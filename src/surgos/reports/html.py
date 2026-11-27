"""Self-contained HTML research report (figures embedded as base64; no external assets)."""

from __future__ import annotations

import base64
import json
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from surgos.reports.figures import make_all

TEMPLATES = Path(__file__).parent / "templates"


def _fmt(v, p=4):
    if v is None or type(v).__name__ == "Undefined":
        return "-"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, int):
        return str(v)
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if abs(f) >= 100:
        return f"{f:.1f}"
    return f"{f:.{p}f}"


def _ci(iv, p=3):
    if not iv or iv.get("estimate") is None:
        return "-"
    s = _fmt(iv["estimate"], p)
    if iv.get("lo") is not None:
        s += f" [{_fmt(iv['lo'], p)}, {_fmt(iv['hi'], p)}]"
    return s


def build_report(run_dir: str | Path, out: str | Path | None = None) -> Path:
    rd = Path(run_dir)
    manifest = json.loads((rd / "manifest.json").read_text())
    summary = json.loads((rd / "results" / "summary.json").read_text())
    bc_path = rd / "results" / "baseline_comparison.json"
    baseline = json.loads(bc_path.read_text()) if bc_path.exists() else None
    figdir = rd / "reports" / "figures"
    figs = make_all(summary, figdir)
    embedded = {k: base64.b64encode(Path(v["png"]).read_bytes()).decode() for k, v in figs.items()}
    methods = Path(__file__).parents[3] / "docs" / "METRICS.md"
    env = Environment(loader=FileSystemLoader(TEMPLATES), autoescape=select_autoescape(["html"]))
    env.filters["f"] = _fmt
    env.filters["ci"] = _ci
    html = env.get_template("report.html").render(
        manifest=manifest,
        summary=summary,
        baseline=baseline,
        figs=embedded,
        has_methods=methods.exists(),
        input_hash_count=sum(len(i.get("file_sha256", {})) for i in manifest.get("inputs", [])),
    )
    outp = Path(out) if out else rd / "reports" / "report.html"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(html)
    return outp
