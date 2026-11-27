"""CLI, Cosmos adapter (with injected fake engine), and upstream-output importers."""

import json
from pathlib import Path

import numpy as np
import pytest

from surgos.adapters.cosmos import CosmosCounterfactualRunner, CounterfactualJob, format_command, inference_command, preflight, rollout
from surgos.cli import main
from surgos.embodiments import get_embodiment
from surgos.io.bundle import BundleError, import_upstream_inference, import_upstream_quant_eval_videos, load_bundle
from surgos.io.cosmos_json import import_upstream_json, parse_upstream_json
from surgos.io.video import write_video


@pytest.fixture
def fake_repo(tmp_path):
    """Minimal stand-in for an upstream checkout (only the inference script path is checked)."""
    r = tmp_path / "upstream"
    (r / "cosmos_predict2/_src/predict2/action/inference").mkdir(parents=True)
    (r / "cosmos_predict2/_src/predict2/action/inference/inference_open_h.py").write_text("# placeholder\n")
    return r


# ---------------------------------------------------------------- CLI
def test_cli_embodiments(capsys):
    main(["embodiments"])
    out = capsys.readouterr().out
    assert "cmr_versius" in out and "[SYNTHETIC]" in out


def test_cli_synth_validate_parity_run_report(tmp_path, capsys):
    main(["synth", "--out", str(tmp_path / "b"), "--episodes", "1", "--format", "npy", "--cf-episodes", "0", "--models", "faithful"])
    bundle = tmp_path / "b" / "bundles" / "faithful"
    with pytest.raises(SystemExit) as e:
        main(["validate-bundle", str(bundle)])
    assert e.value.code == 0
    with pytest.raises(SystemExit) as e:
        main(["parity", str(bundle)])
    assert e.value.code == 0
    cfg = tmp_path / "exp.yaml"
    cfg.write_text(f"name: cli\nbundles: [{bundle}]\noutput_root: {tmp_path / 'runs'}\nstats: {{n_boot: 50, horizon_n_boot: 10}}\n")
    capsys.readouterr()
    main(["--workspace", str(tmp_path / "ws"), "run", str(cfg)])
    rd = capsys.readouterr().out.strip().splitlines()[-1]
    assert (Path(rd) / "manifest.json").exists()
    main(["report", rd])
    assert (Path(rd) / "reports" / "report.html").exists()


def test_cli_cosmos_preflight_reports_missing(tmp_path, capsys, fake_repo):
    with pytest.raises(SystemExit) as e:
        main(
            [
                "cosmos-preflight",
                "--repo",
                str(fake_repo),
                "--embodiment",
                "cmr_versius",
                "--ckpt",
                str(tmp_path / "missing.safetensors"),
                "--dataset",
                str(tmp_path),
            ]
        )
    assert e.value.code == 2
    rep = json.loads(capsys.readouterr().out)
    assert not rep["ok"] and any("stats_cosmos-44D.json" in m for m in rep["missing"]) and rep["checks"]["upstream_inference_script"]


def test_cli_cosmos_command(capsys):
    main(["cosmos-command", "--embodiment", "cmr_versius", "--ckpt", "ck.safetensors", "--dataset", "ds", "--episodes", "0,1"])
    out = capsys.readouterr().out
    assert "inference_open_h.py" in out and "--save_comparison" in out and "--data_split full" in out and "PYTHONPATH=" in out


# ---------------------------------------------------------------- Cosmos adapter (no GPU)
def test_preflight_passes_with_complete_metadata_and_detects_lfs_pointer(tmp_path, fake_repo):
    ds = tmp_path / "ds"
    (ds / "meta").mkdir(parents=True)
    for f in ("info.json", "episodes.jsonl", "stats_cosmos.json", "modality.json"):
        (ds / "meta" / f).write_text("{}")
    ck = tmp_path / "m.safetensors"
    ck.write_bytes(b"\0" * (2 << 20))
    rep = preflight(fake_repo, ck, ds, "jhu_dvrk_mono", require_gpu=False)
    assert rep.ok, rep.missing
    assert not preflight(tmp_path / "nowhere", ck, ds, "jhu_dvrk_mono", require_gpu=False).ok
    (ds / "meta" / "stats_cosmos.json").write_text("version https://git-lfs.github.com/spec/v1\noid sha256:abc\n")
    rep = preflight(fake_repo, ck, ds, "jhu_dvrk_mono", require_gpu=False)
    assert not rep.ok and any("LFS" in m for m in rep.missing)


class FakeEngine:
    """Deterministic stand-in for ActionVideo2WorldInference.step_inference (records calls)."""

    def __init__(self):
        self.calls = []

    def step_inference(self, img_array, action, guidance, seed, num_latent_conditional_frames):
        self.calls.append({"first": img_array.copy(), "seed": seed, "action": action.copy()})
        n = action.shape[0] + 1
        frames = np.stack([np.clip(img_array.astype(int) + k + int(np.round(action[:, 0].sum())), 0, 255) for k in range(n)]).astype(np.uint8)
        return frames[-1], frames


def test_rollout_matches_upstream_chunking_and_seeding():
    eng = FakeEngine()
    first = np.full((4, 4, 3), 10, np.uint8)
    video, times = rollout(eng, first, np.zeros((36, 44)), seed=42)
    assert video.shape[0] == 37 and len(times) == 3
    assert [c["seed"] for c in eng.calls] == [42, 43, 44]
    assert np.array_equal(eng.calls[1]["first"], eng.calls[0]["first"] + 12)  # conditioned on last predicted frame
    with pytest.raises(ValueError):
        rollout(eng, first, np.zeros((10, 44)), seed=0)


def test_counterfactual_runner_with_fake_engine(tmp_path):
    spec = get_embodiment("jhu_dvrk_mono")
    ds = tmp_path / "ds"
    (ds / "meta").mkdir(parents=True)
    (ds / "meta" / "stats_cosmos.json").write_text(json.dumps({f"action.{g.name}": {"mean": [0.0] * g.size, "std": [0.01] * g.size} for g in spec.groups}))

    def loader():
        gt = np.random.default_rng(0).integers(0, 255, (25, 8, 8, 3), dtype=np.uint8)
        acts = np.zeros((24, 44))
        acts[:, 0] = 1.0
        yield 7, gt, acts

    job = CounterfactualJob(
        dataset_path=str(ds),
        embodiment="jhu_dvrk_mono",
        episode_ids=[7],
        seeds=[0, 1],
        perturbations=[{"kind": "scale", "alpha": 2.0}, {"kind": "time_reverse"}],
        out_dir=str(tmp_path / "out"),
        ckpt_path="fake.safetensors",
    )
    eng = FakeEngine()
    b = CosmosCounterfactualRunner(job, engine_factory=lambda: eng, episode_loader=loader).run()
    assert not b.synthetic and len(b.samples) == 2
    cfs = b.samples[0].counterfactuals
    assert [c.cf_id for c in cfs] == ["scale_2"]  # time_reverse refused for chunk-relative poses
    assert cfs[0].generated_by == "cosmos"
    lb = load_bundle(b.root)
    seq = lb.load_actions(lb.samples[0])
    cf_vals = np.load(lb.path(cfs[0].actions))
    from surgos.io.actions import ActionSequence

    cfp = ActionSequence(cf_vals, "jhu_dvrk_mono", "normalized", seq.stats).physical()
    assert np.allclose(cfp[:, 0], 2 * seq.physical()[:, 0])


def test_inference_command_structure():
    cmd, env = inference_command(Path("/repo"), "c.pt", "d", "dvrk_stanford_real", [0, 2], "out", exclude_splits=["fail", "bad_frames"])
    assert cmd[cmd.index("--embodiment") + 1] == "dvrk_stanford_real" and cmd[-3:] == ["--exclude_splits", "fail", "bad_frames"]
    assert "CUDA_VISIBLE_DEVICES=0" in format_command(cmd, env)


# ---------------------------------------------------------------- importers
def test_import_upstream_inference_layout(tmp_path):
    root = tmp_path / "results" / "cmr_versius"
    (root / "predicted").mkdir(parents=True)
    (root / "comparison").mkdir()
    gt = np.full((13, 16, 16, 3), 50, np.uint8)
    pr = np.full((13, 16, 16, 3), 90, np.uint8)
    write_video(root / "predicted" / "episode_0003.mp4", pr)
    write_video(root / "comparison" / "episode_0003.mp4", np.concatenate([gt, pr], axis=2))
    acts = tmp_path / "acts"
    acts.mkdir()
    np.save(acts / "episode_0003.npy", np.zeros((12, 44)))
    b = import_upstream_inference(
        tmp_path / "results",
        tmp_path / "bundle",
        embodiment="cmr_versius",
        dataset="cholecystectomy",
        model_name="cosmos",
        checkpoint_id="iter12k",
        actions_dir=acts,
    )
    s = b.samples[0]
    assert s.episode_id == "3" and s.actions and not b.synthetic
    lb = load_bundle(tmp_path / "bundle")
    from surgos.io.video import read_video

    g = read_video(lb.path(s.gt_video))
    assert abs(int(g.mean()) - 50) <= 2
    with pytest.raises(BundleError):
        import_upstream_inference(tmp_path / "nothing", tmp_path / "b2", embodiment="cmr_versius", dataset="x", model_name="m", checkpoint_id="c")


def test_import_quant_eval_videos(tmp_path):
    d = tmp_path / "qe" / "10k" / "prostatectomy" / "comparison"
    d.mkdir(parents=True)
    write_video(d / "ep10155_seed1.mp4", np.zeros((13, 8, 16, 3), np.uint8))
    b = import_upstream_quant_eval_videos(tmp_path / "qe", tmp_path / "out", checkpoint_label="10k")
    assert b.samples[0].seed == 1 and b.samples[0].episode_id == "10155"


def _upstream_json(path):
    eps = []
    for ds in ("prostatectomy", "hysterectomy"):
        for e in range(3):
            for s in (0, 1):
                eps.append(
                    {
                        "checkpoint_label": "ck",
                        "dataset_name": ds,
                        "episode_id": e,
                        "seed": s,
                        "num_frames": 73,
                        "frame_decay": {
                            "mean_l1": 0.2 + 0.01 * e,
                            "mean_ssim": 0.5,
                            "l1_slope": 0.001,
                            "per_chunk": {"early_c1": {"l1": 0.1}, "mid_c2c3": {"l1": 0.2}, "late_c4c6": {"l1": float("nan")}},
                        },
                        "gatc": {"score": 0.3, "coverage": 90.0, "per_chunk": {}},
                        "tcd": {"score": 150.0, "coverage": 90.0, "per_chunk": {}},
                    }
                )
    path.write_text(
        json.dumps(
            {
                "metadata": {
                    "timestamp": "x",
                    "seeds": [0, 1],
                    "sam3_checkpoint": "/x/sam3.pt",
                    "datasets": [{"name": "prostatectomy"}, {"name": "hysterectomy"}],
                },
                "checkpoints": [{"label": "ck", "path": "/ck.pt", "aggregated": {"l1_mean": 0.21}, "episodes": eps}],
            }
        )
    )


def test_import_upstream_json(tmp_path):
    p = tmp_path / "quant_eval_results.json"
    _upstream_json(p)
    parsed = parse_upstream_json(p)
    assert len(parsed["rows"]) == 12 and parsed["rows"][0]["scalars"]["l1_late_c4c6"] is None
    rd = import_upstream_json(p, tmp_path / "runs")
    s = json.loads((rd / "results" / "summary.json").read_text())
    pm = s["per_model"]["ck"]
    assert pm["n_episodes"] == 6 and pm["metrics"]["fds_mean_l1"]["estimate"] == pytest.approx(0.21)
    assert pm["metrics"]["arc"]["n_available"] == 0
    assert json.loads((rd / "manifest.json").read_text())["status"] == "imported"
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    with pytest.raises(ValueError):
        parse_upstream_json(bad)
