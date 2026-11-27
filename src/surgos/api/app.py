"""SurgOS FastAPI backend. Every number served comes from run result files on disk; nothing is
computed for display that is not also persisted, and synthetic provenance is attached to each
response that carries results."""

from __future__ import annotations

import csv
import io
import json
import threading
import time
import traceback
import uuid
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from surgos import __version__
from surgos.embodiments import EMBODIMENTS
from surgos.failures.detectors import CATEGORIES
from surgos.io.bundle import load_bundle
from surgos.io.video import read_video
from surgos.review.agreement import agreement_report, review_effort
from surgos.stats.compat import check_compatibility
from surgos.stats.inference import paired_comparison
from surgos.workspace import Workspace

DOCS_DIR = Path(__file__).resolve().parents[3] / "docs"
FRONTEND_DIST = Path(__file__).resolve().parents[3] / "frontend" / "dist"


class ReviewIn(BaseModel):
    detection_id: str
    reviewer: str = Field(min_length=1, max_length=64)
    verdict: str
    sample_id: str | None = None
    model: str | None = None
    corrected_category: str | None = None
    notes: str | None = Field(default=None, max_length=4000)
    time_spent_ms: int | None = Field(default=None, ge=0)
    condition: str | None = None
    study_id: str | None = None


class ManualEventIn(BaseModel):
    sample_id: str
    reviewer: str = Field(min_length=1, max_length=64)
    category: str
    frame_start: int = Field(ge=0)
    frame_end: int = Field(ge=0)
    model: str | None = None
    notes: str | None = None
    time_spent_ms: int | None = Field(default=None, ge=0)
    condition: str | None = None
    study_id: str | None = None


class SessionIn(BaseModel):
    sample_id: str
    reviewer: str
    model: str | None = None
    started: float
    finished: float
    active_ms: int = Field(ge=0)
    condition: str | None = None
    study_id: str | None = None


class RunIn(BaseModel):
    config: dict


def _read_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def create_app(workspace: str | Path | None = None, frontend: str | Path | None = None) -> FastAPI:
    ws = Workspace(workspace)
    ws.sync()
    app = FastAPI(
        title="SurgOS API", version=__version__, description="Action-aware reliability evaluation for surgical world models (research software, non-clinical)."
    )
    app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"], allow_methods=["*"], allow_headers=["*"])
    jobs: dict[str, dict] = {}

    # ---------------- helpers ----------------
    def run_dir(rid: str) -> Path:
        p = ws.store.run_path(rid)
        if p is None or not (p / "manifest.json").exists():
            raise HTTPException(404, f"run {rid} not found")
        return p

    @lru_cache(maxsize=64)
    def _json(path: str, mtime: float):
        return json.loads(Path(path).read_text())

    def load(path: Path):
        if not path.exists():
            raise HTTPException(404, f"{path.name} not found")
        return _json(str(path), path.stat().st_mtime)

    def samples(rid: str) -> list[dict]:
        p = run_dir(rid) / "results" / "samples.jsonl"
        return _cached_jsonl(str(p), p.stat().st_mtime if p.exists() else 0)

    @lru_cache(maxsize=32)
    def _cached_jsonl(path: str, mtime: float):
        return _read_jsonl(Path(path))

    @lru_cache(maxsize=16)
    def bundle_for(bundle_path: str):
        return load_bundle(bundle_path, check_files=False)

    def find_sample(rid: str, model: str, sid: str):
        m = load(run_dir(rid) / "manifest.json")
        for inp in m.get("inputs", []):
            if inp["model"].get("name") == model:
                b = bundle_for(inp["bundle_path"])
                try:
                    return b, b.sample(sid)
                except KeyError:
                    break
        raise HTTPException(404, f"sample {model}/{sid} not available for frame access in run {rid}")

    @lru_cache(maxsize=24)
    def video(path: str) -> np.ndarray:
        return read_video(path, ws.cache_dir)

    @lru_cache(maxsize=24)
    def masks(path: str):
        from surgos.segmentation import load_masks

        return load_masks(path)

    def detail(rid: str, model: str, sid: str) -> dict:
        for r in samples(rid):
            if r["model"] == model and r["sample_id"] == sid:
                if "detail_path" not in r:
                    return r
                return load(run_dir(rid) / r["detail_path"])
        raise HTTPException(404, f"sample {model}/{sid} not in run {rid}")

    def png(img: np.ndarray) -> Response:
        _ok, buf = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        return Response(buf.tobytes(), media_type="image/png", headers={"Cache-Control": "max-age=3600"})

    # ---------------- system ----------------
    @app.get("/api/health")
    def health():
        return {"status": "ok", "version": __version__, "workspace": str(ws.root), "n_runs": len(ws.store.runs())}

    @app.get("/api/embodiments")
    def embodiments():
        return [e.to_dict() for e in EMBODIMENTS.values()]

    @app.get("/api/categories")
    def categories():
        return CATEGORIES

    @app.get("/api/docs/{name}")
    def docs(name: str):
        safe = Path(name).name
        p = DOCS_DIR / (safe if safe.endswith(".md") else f"{safe}.md")
        if not p.exists():
            raise HTTPException(404, "document not found")
        return {"name": p.name, "markdown": p.read_text()}

    @app.get("/api/docs")
    def docs_index():
        return sorted(p.name for p in DOCS_DIR.glob("*.md")) if DOCS_DIR.exists() else []

    # ---------------- runs ----------------
    @app.get("/api/runs")
    def runs():
        out = []
        for r in ws.store.runs():
            try:
                m = load(Path(r["path"]) / "manifest.json")
            except HTTPException:
                continue
            out.append(
                {
                    k: m.get(k)
                    for k in (
                        "run_id",
                        "name",
                        "description",
                        "created",
                        "finished",
                        "status",
                        "n_samples",
                        "n_errors",
                        "n_counterfactual_episodes",
                        "models",
                        "synthetic",
                        "all_synthetic",
                        "wall_time_s",
                        "source",
                        "config_hash",
                        "metric_config_hash",
                    )
                }
            )
        return out

    @app.get("/api/runs/{rid}")
    def run(rid: str):
        rd = run_dir(rid)
        return {
            "manifest": load(rd / "manifest.json"),
            "summary": load(rd / "results" / "summary.json"),
            "has_baseline": (rd / "results" / "baseline_comparison.json").exists(),
            "has_report": (rd / "reports" / "report.html").exists(),
        }

    @app.delete("/api/runs/{rid}")
    def unregister(rid: str):
        run_dir(rid)
        ws.store.delete_run(rid)
        return {"unregistered": rid, "note": "files on disk were not deleted"}

    @app.get("/api/runs/{rid}/samples")
    def run_samples(rid: str, model: str | None = None, dataset: str | None = None):
        rows = samples(rid)
        out = []
        for r in rows:
            if (model and r["model"] != model) or (dataset and r["dataset"] != dataset):
                continue
            out.append(
                {
                    k: r.get(k)
                    for k in (
                        "model",
                        "sample_id",
                        "dataset",
                        "procedure",
                        "embodiment",
                        "episode_id",
                        "episode_key",
                        "seed",
                        "synthetic",
                        "status",
                        "error",
                        "frames",
                        "resolution",
                        "scalars",
                        "availability",
                    )
                }
                | {"n_failures": len(r.get("failures", [])), "has_labels": bool(r.get("labels"))}
            )
        return out

    @app.get("/api/runs/{rid}/sample")
    def sample_detail(rid: str, model: str, sample: str):
        d = detail(rid, model, sample)
        cf_list = []
        try:
            _b, s = find_sample(rid, model, sample)
            cf_list = [{"cf_id": c.cf_id, "perturbation": c.perturbation, "seed": c.seed, "generated_by": c.generated_by} for c in s.counterfactuals]
            d = {**d, "fps": s.fps, "counterfactuals_available": cf_list, "frame_access": True}
        except HTTPException:
            d = {**d, "frame_access": False}
        return d

    @app.get("/api/runs/{rid}/frame")
    def frame(rid: str, model: str, sample: str, t: int = Query(ge=0), kind: str = "pred", overlay: str = "none"):
        b, s = find_sample(rid, model, sample)
        mpath = None
        if kind == "gt":
            vp, mpath = b.path(s.gt_video), b.path(s.masks_gt) if s.masks_gt else None
        elif kind == "pred":
            vp, mpath = b.path(s.pred_video), b.path(s.masks_pred) if s.masks_pred else None
        elif kind.startswith("cf:"):
            c = next((c for c in s.counterfactuals if c.cf_id == kind[3:]), None)
            if c is None:
                raise HTTPException(404, f"counterfactual {kind[3:]} not found")
            vp = b.path(c.pred_video)
            mp = Path(vp).parent / "masks.npz"
            mpath = mp if mp.exists() else None
        else:
            raise HTTPException(400, "kind must be gt, pred or cf:<id>")
        v = video(str(vp))
        if t >= len(v):
            raise HTTPException(404, f"frame {t} out of range ({len(v)} frames)")
        img = v[t].copy()
        if overlay == "masks" and mpath is not None and Path(mpath).exists():
            ms = masks(str(mpath))
            if t < ms.T:
                cols = [(255, 214, 0), (0, 220, 255), (255, 80, 200), (120, 255, 120)]
                for k, iid in enumerate(ms.instance_ids(t)):
                    m = (ms.labels[t] == iid).astype(np.uint8)
                    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(img, cnts, -1, cols[k % 4], 1)
                    M = cv2.moments(m, binaryImage=True)
                    if M["m00"] > 0:
                        cv2.circle(img, (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])), 2, cols[k % 4], -1)
        return png(img)

    @app.get("/api/runs/{rid}/heatmap")
    def heatmap(rid: str, model: str, sample: str, t: int = Query(ge=0)):
        b, s = find_sample(rid, model, sample)
        g, p = video(str(b.path(s.gt_video))), video(str(b.path(s.pred_video)))
        if t >= min(len(g), len(p)):
            raise HTTPException(404, "frame out of range")
        if g.shape[1:] != p.shape[1:]:
            raise HTTPException(409, "GT and prediction differ in resolution; error heatmap invalid")
        err = np.abs(g[t].astype(np.float32) - p[t].astype(np.float32)).mean(axis=2)
        e8 = np.clip(err / 128.0 * 255.0, 0, 255).astype(np.uint8)  # fixed scale: 0..128 intensity levels
        hm = cv2.applyColorMap(e8, cv2.COLORMAP_INFERNO)
        return png(cv2.cvtColor(hm, cv2.COLOR_BGR2RGB))

    @app.get("/api/runs/{rid}/actions")
    def actions(rid: str, model: str, sample: str, cf: str | None = None):
        from surgos.io.actions import ActionSequence, load_actions, validate_actions

        b, s = find_sample(rid, model, sample)
        seq = b.load_actions(s)
        if seq is None:
            return {"available": False, "reason": "no actions in bundle"}
        rep = validate_actions(seq)
        out = {
            "available": True,
            "embodiment": seq.spec.to_dict(),
            "space": seq.space,
            "normalized": seq.values.tolist() if seq.space == "normalized" else None,
            "physical": seq.physical().tolist() if seq.has_physical() else None,
            "physical_available": seq.has_physical(),
            "validation": rep.to_dict(),
            "chunk_size": seq.chunk_size,
            "action_lag": seq.action_lag,
        }
        if cf:
            c = next((c for c in s.counterfactuals if c.cf_id == cf), None)
            if c is None or not c.actions:
                raise HTTPException(404, "counterfactual actions not found")
            cs = ActionSequence(load_actions(b.path(c.actions)), seq.embodiment, seq.space, seq.stats, seq.chunk_size, seq.action_lag)
            out["cf"] = {
                "cf_id": cf,
                "perturbation": c.perturbation,
                "physical": cs.physical().tolist() if cs.has_physical() else None,
                "normalized": cs.values.tolist(),
            }
        return out

    @app.get("/api/runs/{rid}/counterfactual")
    def counterfactual(rid: str, model: str | None = None):
        rows = load(run_dir(rid) / "results" / "counterfactual.json")
        return [r for r in rows if not model or r["model"] == model]

    # ---------------- failures & reviews ----------------
    @app.get("/api/runs/{rid}/failures")
    def failures(rid: str, model: str | None = None, category: str | None = None, include_cf: bool = True):
        rd = run_dir(rid)
        latest = ws.store.latest_reviews(rid)
        by_det: dict = {}
        for r in latest:
            by_det.setdefault(r["detection_id"], []).append(r)
        out = []
        for r in samples(rid):
            if model and r["model"] != model:
                continue
            for d in r.get("failures", []):
                if category and d["category"] != category:
                    continue
                out.append({**d, "model": r["model"], "dataset": r["dataset"], "synthetic": r["synthetic"], "reviews": by_det.get(d["detection_id"], [])})
        if include_cf and (rd / "results" / "counterfactual.json").exists():
            for c in load(rd / "results" / "counterfactual.json"):
                if model and c["model"] != model:
                    continue
                for d in c.get("failures", []):
                    if category and d["category"] != category:
                        continue
                    out.append({**d, "model": c["model"], "dataset": c["dataset"], "synthetic": c["synthetic"], "reviews": by_det.get(d["detection_id"], [])})
        return out

    @app.post("/api/runs/{rid}/reviews")
    def add_review(rid: str, body: ReviewIn):
        run_dir(rid)
        try:
            i = ws.store.add_review(
                rid,
                body.detection_id,
                body.reviewer,
                body.verdict,
                body.sample_id,
                body.model,
                body.corrected_category,
                body.notes,
                body.time_spent_ms,
                body.condition,
                body.study_id,
            )
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        return {"review_id": i}

    @app.get("/api/runs/{rid}/reviews")
    def reviews(rid: str, history: bool = False):
        run_dir(rid)
        return ws.store.review_history(rid) if history else ws.store.latest_reviews(rid)

    @app.post("/api/runs/{rid}/manual_events")
    def manual_event(rid: str, body: ManualEventIn):
        run_dir(rid)
        try:
            return {
                "event_id": ws.store.add_manual_event(
                    rid,
                    body.sample_id,
                    body.reviewer,
                    body.category,
                    body.frame_start,
                    body.frame_end,
                    body.model,
                    body.notes,
                    body.time_spent_ms,
                    body.condition,
                    body.study_id,
                )
            }
        except ValueError as e:
            raise HTTPException(422, str(e)) from e

    @app.get("/api/runs/{rid}/manual_events")
    def manual_events(rid: str):
        run_dir(rid)
        return ws.store.manual_events(rid)

    @app.post("/api/runs/{rid}/sessions")
    def session(rid: str, body: SessionIn):
        run_dir(rid)
        if body.finished < body.started:
            raise HTTPException(422, "finished must be >= started")
        return {
            "session_id": ws.store.log_session(
                rid, body.sample_id, body.model, body.reviewer, body.started, body.finished, body.active_ms, body.condition, body.study_id
            )
        }

    @app.get("/api/runs/{rid}/reviews/agreement")
    def agreement(rid: str):
        dets = {d["detection_id"]: d for d in failures(rid)}
        latest = ws.store.latest_reviews(rid)
        return {"agreement": agreement_report(latest, dets), "effort": review_effort(latest, ws.store.sessions(run_id=rid))}

    @app.get("/api/runs/{rid}/reviews/export")
    def export_reviews(rid: str):
        rows = ws.store.review_history(rid)
        buf = io.StringIO()
        if rows:
            w = csv.DictWriter(buf, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        return Response(buf.getvalue(), media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="{rid}-reviews.csv"'})

    # ---------------- comparisons ----------------
    @app.get("/api/benchmark")
    def benchmark(dataset: str | None = None, embodiment: str | None = None, include_synthetic: bool = True):
        """Model x metric table across runs, each cell traceable to (run_id, model)."""
        out = []
        for r in runs():
            if not include_synthetic and r.get("synthetic"):
                continue
            summ = load(run_dir(r["run_id"]) / "results" / "summary.json")
            for m, e in summ["per_model"].items():
                if dataset or embodiment:
                    grp = e.get("per_dataset", {}).get(dataset) if dataset else e.get("per_embodiment", {}).get(embodiment)
                    if not grp:
                        continue
                    mets = {k: v for k, v in grp.items() if not k.startswith("_")}
                    n_ep = grp.get("_n_episodes")
                else:
                    mets, n_ep = e["metrics"], e["n_episodes"]
                out.append(
                    {
                        "run_id": r["run_id"],
                        "run_name": r["name"],
                        "model": m,
                        "checkpoint_id": e.get("checkpoint_id"),
                        "synthetic": e["synthetic"],
                        "source": r.get("source") or "surgos",
                        "n_episodes": n_ep,
                        "datasets": e["datasets"],
                        "embodiments": e["embodiments"],
                        "metrics": mets,
                        "metric_config_hash": r.get("metric_config_hash"),
                    }
                )
        return out

    @app.get("/api/compare")
    def compare(run_a: str, model_a: str, run_b: str, model_b: str, force: bool = False):
        ma, mb = load(run_dir(run_a) / "manifest.json"), load(run_dir(run_b) / "manifest.json")
        sa = (ma.get("signatures") or {}).get(model_a)
        sb = (mb.get("signatures") or {}).get(model_b)
        if sa is None or sb is None:
            raise HTTPException(404, "model not found in run signatures")
        ra = [r for r in samples(run_a) if r["model"] == model_a and r["status"] == "ok"]
        rb = [r for r in samples(run_b) if r["model"] == model_b and r["status"] == "ok"]
        compat = check_compatibility(
            {"synthetic": ra[0]["synthetic"] if ra else None, "signature": sa}, {"synthetic": rb[0]["synthetic"] if rb else None, "signature": sb}
        )
        if not compat["compatible"] and not force:
            return JSONResponse(
                {
                    "compatibility": compat,
                    "refused": True,
                    "reason": "incompatible evaluation settings; pass force=true to compute anyway (results will be labelled)",
                },
                status_code=409,
            )
        summ = load(run_dir(run_a) / "results" / "summary.json")
        specs = summ["metric_specs"]
        ka = {f"{r['episode_key']}|{r['seed']}": r for r in ra}
        kb = {f"{r['episode_key']}|{r['seed']}": r for r in rb}
        clusters = {k: k.split("|")[0] for k in list(ka) + list(kb)}
        res = {
            k: paired_comparison(
                {u: r["scalars"].get(k) for u, r in ka.items()},
                {u: r["scalars"].get(k) for u, r in kb.items()},
                clusters,
                higher_is_better=specs.get(k, {}).get("higher_is_better"),
            )
            for k in specs
        }
        return {"compatibility": compat, "forced": force and not compat["compatible"], "metrics": res}

    @app.get("/api/overview")
    def overview():
        rs = runs()
        models, datasets, embs, cats = set(), set(), set(), {}
        snapshot = []
        n_samples = n_failures = 0
        for r in rs:
            try:
                summ = load(run_dir(r["run_id"]) / "results" / "summary.json")
            except HTTPException:
                continue
            for m, e in summ["per_model"].items():
                models.add(m)
                datasets.update(e["datasets"])
                embs.update(e["embodiments"])
                n_samples += e["n_ok"]
                for c, v in e["failures"]["per_category"].items():
                    cats[c] = cats.get(c, 0) + v
                n_failures += e["failures"]["total"]
                snapshot.append(
                    {
                        "run_id": r["run_id"],
                        "run_name": r["name"],
                        "created": r["created"],
                        "model": m,
                        "synthetic": e["synthetic"],
                        "n_episodes": e["n_episodes"],
                        "fds_mean_l1": e["metrics"]["fds_mean_l1"],
                        "mean_ssim": e["metrics"]["mean_ssim"],
                        "arc": e["metrics"]["arc"],
                        "gatc": e["metrics"]["gatc"],
                        "n_failures": e["failures"]["total"],
                    }
                )
        return {
            "n_runs": len(rs),
            "n_models": len(models),
            "models": sorted(models),
            "datasets": sorted(datasets),
            "embodiments": sorted(embs),
            "n_samples": n_samples,
            "n_failures": n_failures,
            "failures_by_category": cats,
            "any_synthetic": any(r.get("synthetic") for r in rs),
            "all_synthetic": all(r.get("synthetic") for r in rs) if rs else None,
            "runs": rs[:20],
            "snapshot": snapshot,
        }

    # ---------------- baseline / reports / exports ----------------
    @app.get("/api/runs/{rid}/baseline")
    def baseline(rid: str):
        return load(run_dir(rid) / "results" / "baseline_comparison.json")

    def _job(kind, fn):
        jid = uuid.uuid4().hex[:10]
        jobs[jid] = {"job_id": jid, "kind": kind, "status": "running", "started": time.time(), "progress": None}

        def work():
            try:
                jobs[jid]["result"] = fn(lambda st, i, n: jobs[jid].update(progress={"stage": st, "i": i, "n": n}))
                jobs[jid]["status"] = "complete"
            except Exception as e:  # surfaced to client
                jobs[jid].update(status="error", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc())
            jobs[jid]["finished"] = time.time()

        threading.Thread(target=work, daemon=True).start()
        return jobs[jid]

    @app.post("/api/runs/{rid}/baseline")
    def compute_baseline(rid: str):
        rd = run_dir(rid)
        from surgos.baseline.compare import run_baseline_comparison

        def fn(progress):
            run_baseline_comparison(rd)
            return {"path": str(rd / "results" / "baseline_comparison.json")}

        return _job("baseline", fn)

    @app.get("/api/runs/{rid}/report", response_class=HTMLResponse)
    def report(rid: str, rebuild: bool = False):
        rd = run_dir(rid)
        p = rd / "reports" / "report.html"
        if rebuild or not p.exists():
            from surgos.reports.html import build_report

            build_report(rd)
        return HTMLResponse(p.read_text())

    @app.get("/api/runs/{rid}/export/{what}")
    def export(rid: str, what: str):
        rd = run_dir(rid)
        files = {
            "csv": rd / "results" / "results.csv",
            "summary": rd / "results" / "summary.json",
            "manifest": rd / "manifest.json",
            "samples": rd / "results" / "samples.jsonl",
            "counterfactual": rd / "results" / "counterfactual.json",
            "baseline": rd / "results" / "baseline_comparison.json",
            "config": rd / "config.json",
        }
        if what not in files or not files[what].exists():
            raise HTTPException(404, f"export {what} not available")
        return FileResponse(files[what], filename=f"{rid}-{files[what].name}")

    @app.get("/api/runs/{rid}/figure/{name}")
    def figure(rid: str, name: str):
        p = run_dir(rid) / "reports" / "figures" / Path(name).name
        if not p.exists():
            raise HTTPException(404, "figure not found (build the report first)")
        return FileResponse(p)

    # ---------------- jobs ----------------
    @app.post("/api/runs")
    def launch(body: RunIn):
        from surgos.experiment.config import ExperimentConfig
        from surgos.experiment.runner import run_experiment

        try:
            cfg = ExperimentConfig.model_validate({**body.config, "output_root": str(ws.runs_dir), "cache_dir": str(ws.cache_dir)})
        except Exception as e:
            raise HTTPException(422, str(e)) from e
        for bp in cfg.bundles:
            if not (Path(bp) / "bundle.json").exists() and not Path(bp).name == "bundle.json":
                raise HTTPException(422, f"bundle not found: {bp}")

        def fn(progress):
            rd = run_experiment(cfg, progress=progress)
            ws.store.register_run(rd)
            return {"run_id": rd.name}

        return _job("run", fn)

    @app.post("/api/demo")
    def demo(episodes: int = 6):
        from surgos.baseline.compare import run_baseline_comparison
        from surgos.experiment.config import ExperimentConfig
        from surgos.experiment.runner import run_experiment
        from surgos.reports.html import build_report
        from surgos.synthetic.benchmark import BenchmarkConfig, build_benchmark

        def fn(progress):
            bench = ws.root / "benchmarks" / "synthetic-v1"
            if not (bench / "benchmark.json").exists():
                progress("building synthetic benchmark", 0, 1)
                build_benchmark(bench, BenchmarkConfig(episodes_per_procedure=episodes))
            man = json.loads((bench / "benchmark.json").read_text())
            cfg = ExperimentConfig(
                name="SYNTHETIC validation demo",
                bundles=[str(bench / v["bundle"]) for v in man["models"].values()],
                output_root=str(ws.runs_dir),
                cache_dir=str(ws.cache_dir),
            )
            rd = run_experiment(cfg, progress=progress)
            progress("baseline comparison", 0, 1)
            run_baseline_comparison(rd)
            build_report(rd)
            ws.store.register_run(rd)
            return {"run_id": rd.name}

        return _job("demo", fn)

    @app.get("/api/jobs/{jid}")
    def job(jid: str):
        if jid not in jobs:
            raise HTTPException(404, "job not found")
        return {k: v for k, v in jobs[jid].items() if k != "traceback"}

    @app.get("/api/studies")
    def studies():
        return ws.store.studies()

    @app.get("/api/studies/{sid}")
    def study(sid: str):
        s = ws.store.study(sid)
        if s is None:
            raise HTTPException(404, "study not found")
        return s

    # ---------------- frontend ----------------
    dist = Path(frontend) if frontend else FRONTEND_DIST
    if dist.exists() and (dist / "index.html").exists():
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str):
            if path.startswith("api/"):
                raise HTTPException(404)
            f = dist / path
            if path and f.is_file():
                return FileResponse(f)
            return FileResponse(dist / "index.html")

    return app


def app_factory():  # for `uvicorn surgos.api.app:app_factory --factory`
    return create_app()
