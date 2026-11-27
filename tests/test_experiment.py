"""Integration: experiment engine, reproducibility, missing/invalid inputs, baseline comparison, report."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from surgos.baseline.compare import run_baseline_comparison
from surgos.experiment.config import ExperimentConfig
from surgos.experiment.runner import run_experiment
from surgos.io.bundle import BundleError, load_bundle
from surgos.reports.html import build_report
from surgos.synthetic.benchmark import BenchmarkConfig, build_benchmark


def _rows(rd):
    return [json.loads(x) for x in (Path(rd) / "results" / "samples.jsonl").read_text().splitlines()]


def test_run_outputs_and_manifest(small_run):
    rd = Path(small_run)
    m = json.loads((rd / "manifest.json").read_text())
    assert m["status"] == "complete" and m["n_errors"] == 0 and m["synthetic"] and m["all_synthetic"]
    assert m["environment"]["packages"]["numpy"] and m["config_hash"] and m["metric_config_hash"]
    assert all(i["file_sha256"] for i in m["inputs"]) and all(i["bundle_json_sha256"] for i in m["inputs"])
    for f in ("samples.jsonl", "summary.json", "counterfactual.json", "results.csv"):
        assert (rd / "results" / f).exists()
    rows = _rows(rd)
    assert len(rows) == 16 and all(r["synthetic"] for r in rows)
    r = rows[0]
    assert set(r["scalars"]) >= {"fds_mean_l1", "gatc", "tcd_px", "arc", "n_failures"}
    det = json.loads((rd / r["detail_path"]).read_text())
    assert len(det["metrics"]["fidelity"]["per_frame"]["l1"]) == r["frames"] - 1


def test_summary_ranks_synthetic_models_as_constructed(small_run):
    s = json.loads((Path(small_run) / "results" / "summary.json").read_text())
    f, b = s["per_model"]["SYNTHETIC-faithful"], s["per_model"]["SYNTHETIC-action_blind"]
    assert f["metrics"]["arc"]["estimate"] > 0.6 > 0.2 > b["metrics"]["arc"]["estimate"]
    assert f["metrics"]["fds_mean_l1"]["estimate"] < b["metrics"]["fds_mean_l1"]["estimate"]
    assert f["counterfactual"]["verdict_counts"].get("responsive-coherent", 0) > 0
    assert set(b["counterfactual"]["verdict_counts"]) == {"insensitive"}
    assert s["paired"] and s["paired"][0]["compatibility"]["compatible"]
    assert f["horizon"]["l1"]["available"] and len(f["horizon"]["l1"]["mean"]) == 36
    assert f["detection_eval"]["n_samples"] == 8


def test_reproducible_scalars(small_bench, tmp_path):
    bench, manifest = small_bench
    bundles = [str(bench / manifest["models"]["faithful"]["bundle"])]
    cfg = ExperimentConfig(
        name="repro",
        bundles=bundles,
        output_root=str(tmp_path),
        stats={"n_boot": 100, "horizon_n_boot": 20},
        hash_inputs=False,
        metrics={"counterfactual": {"enabled": False}},
    )
    a, b = run_experiment(cfg, run_id="a"), run_experiment(cfg, run_id="b")
    ra, rb = _rows(a), _rows(b)
    assert [x["scalars"] for x in ra] == [x["scalars"] for x in rb]
    assert [x["failures"] for x in ra] == [x["failures"] for x in rb]
    sa = json.loads((a / "results" / "summary.json").read_text())["per_model"]
    sb = json.loads((b / "results" / "summary.json").read_text())["per_model"]
    assert sa["SYNTHETIC-faithful"]["metrics"] == sb["SYNTHETIC-faithful"]["metrics"]


def test_synthetic_benchmark_is_deterministic(tmp_path):
    cfg = BenchmarkConfig(
        episodes_per_procedure=1, procedures=["synthetic_suturing"], models=["faithful"], video_format="npy", cf_episodes_per_procedure=0, seeds=[0]
    )
    build_benchmark(tmp_path / "a", cfg)
    build_benchmark(tmp_path / "b", cfg)
    for rel in ("bundles/faithful/samples/synthetic_suturing-0000-s0/pred.npy", "stats_cosmos.json"):
        assert (tmp_path / "a" / rel).read_bytes() == (tmp_path / "b" / rel).read_bytes()


def _copy_bundle(small_bench, tmp_path, model="faithful"):
    bench, manifest = small_bench
    dst = tmp_path / "bench"
    shutil.copytree(bench, dst)
    return dst / manifest["models"][model]["bundle"]


def test_missing_segmentation_marks_metrics_unavailable(small_bench, tmp_path):
    bj = _copy_bundle(small_bench, tmp_path)
    d = json.loads(bj.read_text())
    for s in d["samples"]:
        s["masks_gt"] = s["masks_pred"] = None
        s["counterfactuals"] = []
    bj.write_text(json.dumps(d))
    rd = run_experiment(ExperimentConfig(name="nomask", bundles=[str(bj.parent)], output_root=str(tmp_path / "r"), stats={"n_boot": 50, "horizon_n_boot": 10}))
    rows = _rows(rd)
    assert all(r["status"] == "ok" for r in rows)
    r = rows[0]
    for k in ("gatc", "tcd_px", "arc", "traj_mean_drift_px"):
        assert r["scalars"][k] is None
    assert "no gt instrument masks" in r["availability"]["gatc"] and "instrument masks" in r["availability"]["arc"]
    assert r["scalars"]["fds_mean_l1"] is not None
    assert "unavailable" in json.dumps(r["detector_availability"])
    s = json.loads((rd / "results" / "summary.json").read_text())
    assert s["per_model"]["SYNTHETIC-faithful"]["metrics"]["gatc"]["n_available"] == 0
    assert s["per_model"]["SYNTHETIC-faithful"]["metrics"]["gatc"]["unavailable_reasons"]


def test_missing_stats_and_actions(small_bench, tmp_path):
    bj = _copy_bundle(small_bench, tmp_path)
    d = json.loads(bj.read_text())
    d["samples"][0]["stats"] = None
    d["samples"][1]["actions"] = None
    for s in d["samples"]:
        s["counterfactuals"] = []
    bj.write_text(json.dumps(d))
    rd = run_experiment(ExperimentConfig(name="nostats", bundles=[str(bj.parent)], output_root=str(tmp_path / "r"), stats={"n_boot": 50, "horizon_n_boot": 10}))
    rows = {r["sample_id"]: r for r in _rows(rd)}
    r0, r1 = rows[d["samples"][0]["sample_id"]], rows[d["samples"][1]["sample_id"]]
    assert r0["scalars"]["arc"] is None and "normalization statistics" in r0["availability"]["arc"]
    assert r1["scalars"]["arc"] is None and "no action" in r1["availability"]["arc"]


def test_invalid_actions_reported_not_fatal(small_bench, tmp_path):
    bj = _copy_bundle(small_bench, tmp_path)
    d = json.loads(bj.read_text())
    bad = bj.parent / "bad_actions.npy"
    a = np.load(bj.parent / d["samples"][0]["actions"])
    a[:, 30] = 1.0  # non-zero padding
    np.save(bad, a)
    d["samples"][0]["actions"] = "bad_actions.npy"
    d["samples"] = d["samples"][:1]
    d["samples"][0]["counterfactuals"] = []
    bj.write_text(json.dumps(d))
    rd = run_experiment(ExperimentConfig(name="bad", bundles=[str(bj.parent)], output_root=str(tmp_path / "r"), stats={"n_boot": 50, "horizon_n_boot": 10}))
    r = _rows(rd)[0]
    assert r["status"] == "ok" and not r["action_validation"]["ok"] and r["scalars"]["arc"] is None


def test_corrupt_inputs(small_bench, tmp_path):
    bj = _copy_bundle(small_bench, tmp_path)
    d = json.loads(bj.read_text())
    d["samples"][0]["pred_video"] = "samples/does_not_exist.npy"
    bj.write_text(json.dumps(d))
    with pytest.raises(BundleError):
        load_bundle(bj.parent)
    d["samples"][0].pop("gt_video")
    bj.write_text(json.dumps(d))
    with pytest.raises(BundleError):
        load_bundle(bj.parent, check_files=False)
    d2 = json.loads(bj.read_text())
    d2.pop("synthetic")
    bj.write_text(json.dumps(d2))
    with pytest.raises(BundleError):
        load_bundle(bj.parent, check_files=False)


def test_unreadable_video_is_a_sample_error(small_bench, tmp_path):
    bj = _copy_bundle(small_bench, tmp_path)
    d = json.loads(bj.read_text())
    (bj.parent / d["samples"][0]["pred_video"]).write_bytes(b"not a video")
    d["samples"] = d["samples"][:2]
    for s in d["samples"]:
        s["counterfactuals"] = []
    bj.write_text(json.dumps(d))
    rd = run_experiment(ExperimentConfig(name="corrupt", bundles=[str(bj.parent)], output_root=str(tmp_path / "r"), stats={"n_boot": 50, "horizon_n_boot": 10}))
    rows = _rows(rd)
    assert [r["status"] for r in rows].count("error") == 1
    assert json.loads((rd / "manifest.json").read_text())["status"] == "complete_with_errors"


def test_config_validation():
    with pytest.raises(ValidationError):
        ExperimentConfig(name="x", bundles=[])
    with pytest.raises(ValidationError):
        ExperimentConfig(name="x", bundles=["a"], metrics={"arc": {"not_a_field": 1}})
    with pytest.raises(ValidationError):
        ExperimentConfig(name="x", bundles=["a"], segmentation={"mode": "yolo"})
    a = ExperimentConfig(name="x", bundles=["a"])
    b = ExperimentConfig(name="y", bundles=["b"])
    assert a.metric_config_hash() == b.metric_config_hash() and a.config_hash() != b.config_hash()


def test_heuristic_segmentation_refused_for_real_bundles(small_bench, tmp_path):
    bj = _copy_bundle(small_bench, tmp_path)
    d = json.loads(bj.read_text())
    d["synthetic"] = False  # pretend a real bundle
    d["samples"] = d["samples"][:1]
    d["samples"][0]["counterfactuals"] = []
    bj.write_text(json.dumps(d))
    rd = run_experiment(
        ExperimentConfig(
            name="h",
            bundles=[str(bj.parent)],
            output_root=str(tmp_path / "r"),
            segmentation={"mode": "heuristic", "allow_heuristic": True},
            stats={"n_boot": 50, "horizon_n_boot": 10},
        )
    )
    r = _rows(rd)[0]
    assert r["scalars"]["gatc"] is None and "refused for non-synthetic" in r["availability"]["gatc"]


def test_baseline_comparison_and_report(small_run):
    out = run_baseline_comparison(small_run)
    for _m, e in out["per_model"].items():
        assert e["parity"]["samples_all_agree"] == e["n_samples"] == 8, e["parity"]["disagreements"]
        assert e["failure_categories"]["upstream_localisable_categories"] == 0
        assert "event_level_category_agnostic" in e["detection_vs_labels"]
        assert e["review_effort_proxy"]["note"].startswith("Simulated")
    assert out["automation_counts"]["surgos_automated"] >= out["automation_counts"]["upstream_automated"]
    html = build_report(small_run).read_text()
    assert "SYNTHETIC DATA" in html and "Baseline (upstream NVIDIA workflow)" in html and "data:image/png;base64" in html
    assert "<script" not in html  # self-contained static report
