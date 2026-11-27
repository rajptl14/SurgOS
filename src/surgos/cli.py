"""SurgOS command-line interface.

surgos demo                         CPU-only end-to-end demo on the SYNTHETIC benchmark
surgos synth --out DIR              build the synthetic validation benchmark
surgos validate-bundle PATH         validate a prediction bundle (files, actions, alignment)
surgos run CONFIG.yaml              run an evaluation experiment
surgos baseline RUN_DIR             baseline (upstream workflow) vs SurgOS comparison
surgos report RUN_DIR               self-contained HTML report + figures
surgos parity BUNDLE                SurgOS vs upstream metric code on a bundle
surgos import-upstream-inference …  bundle from inference_open_h.py outputs
surgos import-upstream-videos …     bundle from quant-eval --save_videos outputs
surgos import-upstream-json FILE    import upstream quant-eval results JSON as a run
surgos cosmos-preflight …           check real-Cosmos prerequisites (no downloads)
surgos cosmos-command …             print the exact upstream inference command
surgos study-create / study-analyze reviewer study design and analysis
surgos embodiments                  list embodiment action layouts
surgos serve                        start the API + web UI
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def _progress(stage, i, n):
    sys.stderr.write(f"\r[{stage}] {i}/{n}")
    if i == n:
        sys.stderr.write("\n")
    sys.stderr.flush()


def cmd_synth(a):
    from surgos.synthetic.benchmark import BenchmarkConfig, build_benchmark

    cfg = BenchmarkConfig(episodes_per_procedure=a.episodes, video_format=a.format, cf_episodes_per_procedure=a.cf_episodes)
    if a.models:
        cfg.models = a.models
    m = build_benchmark(a.out, cfg)
    print(json.dumps({"out": str(Path(a.out).resolve()), "models": m["models"], "synthetic": True}, indent=2))


def cmd_validate(a):
    from surgos.io.actions import validate_actions
    from surgos.io.bundle import load_bundle
    from surgos.io.video import read_video

    b = load_bundle(a.bundle)
    n_err = 0
    for s in b.samples:
        gt = read_video(b.path(s.gt_video))
        pr = read_video(b.path(s.pred_video))
        rec = {"sample_id": s.sample_id, "gt": list(gt.shape), "pred": list(pr.shape)}
        if gt.shape[1:] != pr.shape[1:]:
            rec["error"] = "spatial shape mismatch"
            n_err += 1
        seq = b.load_actions(s)
        if seq is not None:
            rep = validate_actions(seq, gt.shape[0])
            rec["actions"] = rep.to_dict()
            n_err += not rep.ok
        else:
            rec["actions"] = "none"
        print(json.dumps(rec))
    print(f"bundle {b.bundle_id}: {len(b.samples)} samples, {n_err} with errors, synthetic={b.synthetic}", file=sys.stderr)
    sys.exit(1 if n_err else 0)


def cmd_run(a):
    from surgos.experiment.config import load_config
    from surgos.experiment.runner import run_experiment
    from surgos.workspace import Workspace

    cfg = load_config(a.config)
    ws = Workspace(a.workspace)
    upd = {}
    if a.workers:
        upd["workers"] = a.workers
    if not Path(cfg.output_root).is_absolute() and a.workspace:
        upd["output_root"] = str(ws.runs_dir)
    if upd:
        cfg = cfg.model_copy(update=upd)
    rd = run_experiment(cfg, progress=_progress)
    if Path(rd).resolve().is_relative_to(ws.runs_dir):
        ws.store.register_run(rd)
    print(rd)


def cmd_baseline(a):
    from surgos.baseline.compare import run_baseline_comparison

    out = run_baseline_comparison(a.run_dir)
    for m, e in out["per_model"].items():
        print(f"{m}: parity {e['parity']['samples_all_agree']}/{e['n_samples']}, runtime {e['runtime']}")
    print(Path(a.run_dir) / "results" / "baseline_comparison.json")


def cmd_report(a):
    from surgos.reports.html import build_report

    print(build_report(a.run_dir, a.out))


def cmd_parity(a):
    from surgos.baseline.compare import parity_for_sample
    from surgos.baseline.upstream import load_upstream_metrics
    from surgos.io.bundle import load_bundle
    from surgos.io.video import align_pair, read_video
    from surgos.metrics.fidelity import compute_fidelity
    from surgos.metrics.tools import compute_gatc, compute_tcd
    from surgos.segmentation import load_masks

    um = load_upstream_metrics()
    b = load_bundle(a.bundle)
    ok = 0
    for s in b.samples[: a.max_samples]:
        gt, pr, _ = align_pair(read_video(b.path(s.gt_video)), read_video(b.path(s.pred_video)))
        mg = load_masks(b.path(s.masks_gt)) if s.masks_gt else None
        mp = load_masks(b.path(s.masks_pred)) if s.masks_pred else None
        m = {"fidelity": compute_fidelity(gt, pr)}
        if mg:
            m["gatc"] = compute_gatc(gt[1:], pr[1:], [mg.unified(i) for i in range(1, mg.T)])
        if mg and mp:
            m["tcd"] = compute_tcd([mg.instances(i) for i in range(1, mg.T)], [mp.instances(i) for i in range(1, mp.T)], gt.shape[1], gt.shape[2])
        r = parity_for_sample(um, gt, pr, mg, mp, m)
        ok += r["all_agree"]
        print(json.dumps({"sample_id": s.sample_id, "all_agree": r["all_agree"], "max_abs_diff": max((v["abs_diff"] or 0) for v in r["checks"].values())}))
    n = min(len(b.samples), a.max_samples)
    print(f"parity: {ok}/{n} samples agree with upstream metric code ({um.path}, sha256 {um.source_sha256[:12]})", file=sys.stderr)
    sys.exit(0 if ok == n else 1)


def cmd_import_inference(a):
    from surgos.io.bundle import import_upstream_inference

    b = import_upstream_inference(
        a.save_root,
        a.out,
        embodiment=a.embodiment,
        dataset=a.dataset,
        model_name=a.model,
        checkpoint_id=a.checkpoint_id,
        procedure=a.procedure,
        seed=a.seed,
        actions_dir=a.actions_dir,
        stats_path=a.stats,
        fps=a.fps,
    )
    print(b.root / "bundle.json")


def cmd_import_videos(a):
    from surgos.io.bundle import import_upstream_quant_eval_videos

    b = import_upstream_quant_eval_videos(a.save_path, a.out, checkpoint_label=a.label, embodiment=a.embodiment, model_name=a.model)
    print(b.root / "bundle.json")


def cmd_import_json(a):
    from surgos.io.cosmos_json import import_upstream_json
    from surgos.workspace import Workspace

    ws = Workspace(a.workspace)
    rd = import_upstream_json(a.json, ws.runs_dir)
    ws.store.register_run(rd)
    print(rd)


def cmd_cosmos_preflight(a):
    from surgos.adapters.cosmos import preflight
    from surgos.experiment.provenance import repo_root

    rep = preflight(a.repo or repo_root(), a.ckpt, a.dataset, a.embodiment, require_gpu=not a.no_gpu)
    print(json.dumps(rep.to_dict(), indent=2))
    sys.exit(0 if rep.ok else 2)


def cmd_cosmos_command(a):
    from surgos.adapters.cosmos import format_command, inference_command
    from surgos.experiment.provenance import repo_root

    cmd, env = inference_command(
        a.repo or repo_root(), a.ckpt, a.dataset, a.embodiment, [int(x) for x in a.episodes.split(",")], a.save_root, a.split, a.seed, a.exclude_splits
    )
    print(format_command(cmd, env))


def cmd_study_create(a):
    from surgos.review.study import balanced_assignment
    from surgos.workspace import Workspace

    ws = Workspace(a.workspace)
    rp = ws.store.run_path(a.run_id)
    if rp is None:
        sys.exit(f"unknown run {a.run_id}")
    rows = [json.loads(line) for line in (rp / "results" / "samples.jsonl").read_text().splitlines() if line.strip()]
    if a.model:
        rows = [r for r in rows if r["model"] == a.model]
    tuning = set(Path(a.tuning_ids).read_text().split()) if a.tuning_ids else set()
    samples = [{"run_id": a.run_id, "sample_id": r["sample_id"], "model": r["model"]} for r in rows[: a.n_samples]]
    assignments, balance = balanced_assignment(samples, a.reviewers, a.seed, tuning)
    sid = a.study_id or f"study-{time.strftime('%Y%m%d-%H%M%S')}"
    ws.store.save_study(sid, {"run_id": a.run_id, "reviewers": a.reviewers, "seed": a.seed, "balance": balance}, assignments)
    print(json.dumps({"study_id": sid, "balance": balance}, indent=2))


def cmd_study_analyze(a):
    from surgos.review.study import analyze_study
    from surgos.workspace import Workspace

    ws = Workspace(a.workspace)
    st = ws.store.study(a.study_id)
    if st is None:
        sys.exit(f"unknown study {a.study_id}")
    run_id = st["design"]["run_id"]
    rp = ws.store.run_path(run_id)
    rows = [json.loads(line) for line in (rp / "results" / "samples.jsonl").read_text().splitlines() if line.strip()]
    dets = {d["detection_id"]: d for r in rows for d in r["failures"]}
    labels = {r["sample_id"]: r["labels"]["events"] for r in rows if r.get("labels")}
    res = analyze_study(
        st["assignments"],
        ws.store.sessions(study_id=a.study_id),
        [r for r in ws.store.latest_reviews(run_id) if r.get("study_id") == a.study_id],
        [m for m in ws.store.manual_events(run_id) if m.get("study_id") == a.study_id],
        dets,
        labels,
    )
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=2, default=str))


def cmd_embodiments(a):
    from surgos.embodiments import EMBODIMENTS

    for tag, e in EMBODIMENTS.items():
        d = e.to_dict()
        print(
            f"{tag:28s} dim={d['native_dim']!s:>4s} pad={d['padding']!s:>4s} interval={d['timestep_interval']!s:>2s} arms={','.join(d['arms'])}{'  [SYNTHETIC]' if e.synthetic else ''}"
        )


def cmd_demo(a):
    from surgos.baseline.compare import run_baseline_comparison
    from surgos.experiment.config import ExperimentConfig
    from surgos.experiment.runner import run_experiment
    from surgos.reports.html import build_report
    from surgos.synthetic.benchmark import BenchmarkConfig, build_benchmark
    from surgos.workspace import Workspace

    ws = Workspace(a.workspace)
    bench = ws.root / "benchmarks" / "synthetic-v1"
    if not (bench / "benchmark.json").exists() or a.rebuild:
        print(f"[demo] building SYNTHETIC benchmark at {bench}", file=sys.stderr)
        build_benchmark(bench, BenchmarkConfig(episodes_per_procedure=a.episodes))
    manifest = json.loads((bench / "benchmark.json").read_text())
    cfg = ExperimentConfig(
        name="SYNTHETIC validation demo",
        description="CPU-only end-to-end demonstration on the SurgOS synthetic benchmark (implementation verification, not model results).",
        bundles=[str(bench / v["bundle"]) for v in manifest["models"].values()],
        output_root=str(ws.runs_dir),
        cache_dir=str(ws.cache_dir),
        workers=a.workers,
    )
    rd = run_experiment(cfg, progress=_progress)
    print("[demo] baseline comparison …", file=sys.stderr)
    run_baseline_comparison(rd)
    rep = build_report(rd)
    ws.store.register_run(rd)
    print(json.dumps({"run_dir": str(rd), "report": str(rep)}, indent=2))


def _print_checks(res, run):
    for c in res["checks"]:
        mark = "PASS" if c["ok"] else "FAIL"
        tol = f" (tol {c['tolerance']})" if c["tolerance"] is not None else ""
        print(f"[{mark}] {c['check']}: observed {c['observed']} vs reference {c['reference']}{tol}")
    print(f"\n{res['n_checks'] - res['n_failed']}/{res['n_checks']} checks passed; run: {run}")
    sys.exit(0 if res["passed"] else 1)


def cmd_selftest(a):
    """Implementation self-test on the SYNTHETIC benchmark (known ground truth) against its reference."""
    from surgos.reproduce import REFERENCE, compare, extract
    from surgos.workspace import Workspace

    ws_dir = a.workspace or "workspace-selftest"
    cmd_demo(argparse.Namespace(workspace=ws_dir, episodes=6, workers=a.workers, rebuild=True))
    runs = sorted(Workspace(ws_dir).runs_dir.iterdir(), key=lambda p: p.stat().st_mtime)
    _print_checks(compare(extract(runs[-1]), json.loads(REFERENCE.read_text())), runs[-1])


def cmd_reproduce(a):
    """Check a real-data (Open-H) run produced by scripts/run_openh_eval.sh against the published reference."""
    from surgos.reproduce import REFERENCE_OPENH, compare, extract
    from surgos.workspace import Workspace

    if a.run_dir:
        run = Path(a.run_dir)
    else:
        cands = sorted((p for p in Workspace(a.workspace).runs_dir.iterdir() if "open-h" in p.name), key=lambda p: p.stat().st_mtime)
        if not cands:
            sys.exit("no Open-H run found: run scripts/run_openh_eval.sh first")
        run = cands[-1]
    if not (run / "results" / "baseline_comparison.json").exists():
        from surgos.baseline.compare import run_baseline_comparison

        run_baseline_comparison(run)
    _print_checks(compare(extract(run), json.loads(REFERENCE_OPENH.read_text())), run)


def cmd_openh_bundles(a):
    from surgos.openh import build_openh_bundles

    out = build_openh_bundles(a.clips, a.out, a.stats, predictors=a.predictors)
    print(json.dumps(out, indent=2))


def cmd_serve(a):
    import uvicorn

    from surgos.api.app import create_app

    app = create_app(a.workspace, a.frontend)
    uvicorn.run(app, host=a.host, port=a.port, log_level="info")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="surgos", description="SurgOS, action-aware reliability evaluation for surgical world models (research software, non-clinical)"
    )
    p.add_argument("--workspace", default=None, help="workspace directory (default $SURGOS_WORKSPACE or ./workspace)")
    sp = p.add_subparsers(dest="cmd", required=True)

    s = sp.add_parser("demo", help="synthetic benchmark + full evaluation (implementation check; see `selftest`)")
    s.add_argument("--episodes", type=int, default=6)
    s.add_argument("--workers", type=int, default=1)
    s.add_argument("--rebuild", action="store_true")
    s.set_defaults(fn=cmd_demo)

    s = sp.add_parser("reproduce", help="check a real-data Open-H run (scripts/run_openh_eval.sh) against the published reference")
    s.add_argument("run_dir", nargs="?", default=None)
    s.set_defaults(fn=cmd_reproduce)

    s = sp.add_parser("selftest", help="implementation self-test on the synthetic benchmark (known ground truth) vs its reference")
    s.add_argument("--workers", type=int, default=1)
    s.set_defaults(fn=cmd_selftest)

    s = sp.add_parser("synth", help="build the synthetic validation benchmark")
    s.add_argument("--out", required=True)
    s.add_argument("--episodes", type=int, default=6)
    s.add_argument("--cf-episodes", type=int, default=2)
    s.add_argument("--format", choices=["mp4", "npy"], default="mp4")
    s.add_argument("--models", nargs="*")
    s.set_defaults(fn=cmd_synth)

    s = sp.add_parser("validate-bundle")
    s.add_argument("bundle")
    s.set_defaults(fn=cmd_validate)

    s = sp.add_parser("run")
    s.add_argument("config")
    s.add_argument("--workers", type=int, default=None)
    s.set_defaults(fn=cmd_run)

    s = sp.add_parser("baseline")
    s.add_argument("run_dir")
    s.set_defaults(fn=cmd_baseline)

    s = sp.add_parser("report")
    s.add_argument("run_dir")
    s.add_argument("--out", default=None)
    s.set_defaults(fn=cmd_report)

    s = sp.add_parser("parity")
    s.add_argument("bundle")
    s.add_argument("--max-samples", type=int, default=10**9)
    s.set_defaults(fn=cmd_parity)

    s = sp.add_parser("import-upstream-inference")
    s.add_argument("save_root")
    s.add_argument("--out", required=True)
    s.add_argument("--embodiment", required=True)
    s.add_argument("--dataset", required=True)
    s.add_argument("--model", default="cosmos-h-surgical-simulator")
    s.add_argument("--checkpoint-id", required=True)
    s.add_argument("--procedure")
    s.add_argument("--seed", type=int)
    s.add_argument("--actions-dir")
    s.add_argument("--stats")
    s.add_argument("--fps", type=float, default=10.0)
    s.set_defaults(fn=cmd_import_inference)

    s = sp.add_parser("import-upstream-videos")
    s.add_argument("save_path")
    s.add_argument("--label", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--embodiment", default="cmr_versius")
    s.add_argument("--model", default="cosmos-h-surgical-simulator")
    s.set_defaults(fn=cmd_import_videos)

    s = sp.add_parser("import-upstream-json")
    s.add_argument("json")
    s.set_defaults(fn=cmd_import_json)

    for name, fn in (("cosmos-preflight", cmd_cosmos_preflight), ("cosmos-command", cmd_cosmos_command)):
        s = sp.add_parser(name)
        s.add_argument("--repo")
        s.add_argument("--ckpt")
        s.add_argument("--dataset")
        s.add_argument("--embodiment", required=True)
        if name == "cosmos-preflight":
            s.add_argument("--no-gpu", action="store_true", help="do not require CUDA (check files only)")
        else:
            s.add_argument("--episodes", default="0,1,2")
            s.add_argument("--save-root", default="results/open_h_eval")
            s.add_argument("--split", default="full")
            s.add_argument("--seed", type=int, default=42)
            s.add_argument("--exclude-splits", nargs="*")
        s.set_defaults(fn=fn)

    s = sp.add_parser("study-create")
    s.add_argument("run_id")
    s.add_argument("--reviewers", nargs="+", required=True)
    s.add_argument("--n-samples", type=int, default=20)
    s.add_argument("--model")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--study-id")
    s.add_argument("--tuning-ids", help="file listing sample ids used for detector tuning (excluded)")
    s.set_defaults(fn=cmd_study_create)

    s = sp.add_parser("study-analyze")
    s.add_argument("study_id")
    s.set_defaults(fn=cmd_study_analyze)

    s = sp.add_parser("openh-bundles", help="bundles from Open-H clips extracted with NVIDIA's pipeline (tools/openh_extract.py)")
    s.add_argument("clips")
    s.add_argument("--stats", required=True, help="meta/stats_cosmos-44D.json of the source dataset")
    s.add_argument("--out", required=True)
    s.add_argument("--predictors", nargs="+", default=["hold", "flow"], choices=["hold", "flow"])
    s.set_defaults(fn=cmd_openh_bundles)

    s = sp.add_parser("embodiments")
    s.set_defaults(fn=cmd_embodiments)

    s = sp.add_parser("serve")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--frontend", default=None, help="path to built frontend (default: surgos/frontend/dist)")
    s.set_defaults(fn=cmd_serve)
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
