# Validation status

Three levels are distinguished:

* **Implemented**: code exists and is wired into the CLI/API/UI.
* **Tested**: exercised by the automated test suite (131 tests, `pytest`, all passing on macOS arm64,
  Python 3.14, CPU only) on synthetic or controlled data.
* **Scientifically validated**: shown to measure what it claims on real surgical world-model output
  against independent ground truth. **Nothing in SurgOS has reached this level yet.**

| Capability | Implemented | Tested | Scientifically validated |
|---|---|---|---|
| FDS / SSIM / GATC / TCD | yes | yes: exact parity with NVIDIA's code on random and synthetic inputs | as validated by NVIDIA (upstream) |
| PSNR, horizon curves, Theil-Sen trend | yes | yes | n/a (standard) |
| Video I/O, alignment, caching, importers | yes | yes (incl. upstream layouts with synthetic files) | not run on real upstream output |
| 44-D action layouts / validation / (de)normalisation | yes | yes; layouts drift-tested against upstream registry | stats parsing not run on a real `stats_cosmos*.json` |
| Instrument tracking / drift / presence | yes | yes (controlled geometry) | no, depends on real segmentation |
| ARC | yes | yes (controlled geometry: +1/−1/0, gain, lag, calibration) | **no** |
| Counterfactual sensitivity (CS, LR, cARC, verdicts) | yes | yes (synthetic models with known behaviour) | **no** |
| Failure detectors | yes | yes (constructed signals + injected failures) | **no**, thresholds set on synthetic data |
| Statistics (cluster BCa, paired tests, ICC, Holm) | yes | yes (incl. coverage simulation ≥ 0.85 at nominal 0.95) | standard methods |
| Baseline comparison | yes | yes (synthetic) | no real-data comparison yet |
| Reviewer workflow, agreement, study design/analysis | yes | yes (API + simulated sessions) | no human data collected |
| Cosmos GPU adapter (counterfactual runner) | yes | rollout/stitching/seeding and bundle writing tested with a fake engine; preflight and command construction tested | **not executed on a GPU** |
| Medical-SAM3 segmentation adapter | yes | **not tested** (no weights) | no |
| Web UI | yes | type-checked, built, every page rendered against a live server (headless Chrome screenshots) | n/a |

## Verified on real surgical data (NVIDIA Open-H, CMR Versius cholecystectomy)

Run `20261127-013419-open-h-cholecystectomy-real-data-5dbfe7`: 26 clips x 73 frames, one episode from each of 13 different recorded surgeries
(`configs/openh_episodes.txt`), extracted with NVIDIA's `WrappedLeRobotSingleDataset` + test transforms on CPU.

* NVIDIA's data loader runs on CPU via a documented shim (no NVIDIA file modified); chunk stitching
  continuity 0.0 at every boundary.
* `stats_cosmos-44D.json` parsing and the 44-D channel layout: verified (all 44 dims; de-normalised rot6d
  exactly orthonormal; binary channels exactly 0/1; concat order matches `groot_configs.py` line 1288).
* Shared-metric parity with NVIDIA's code on real video: 52/52 samples, max abs difference 0.0 (FDS, std,
  slope, SSIM, early/mid/late L1).
* Full SurgOS run, baseline comparison, decision-reliability study and HTML report complete without errors;
  UI verified on this run.
* Real-data bugs found and fixed through these runs: video-cache race under concurrent requests; report
  template assuming GATC/TCD exist; spurious |z| warning on sparse CMR controls; a first design that
  sampled consecutive segments of one surgery (replaced by independent surgeries).

## Reproducibility verification (performed)

* Clean-room install: project copied outside the NVIDIA repository (so only the vendored NVIDIA files are
  available), fresh Python 3.12 virtualenv from `requirements-lock.txt`: 126/131 tests pass.
* `surgos reproduce` in that copy (4 parallel workers; reference produced with Python 3.14, 1 worker):
  44/44 checks pass with bit-identical values.
* Frontend: `npm ci`, type-check and production build pass from the lock file.
* Docker image: Dockerfile written and its steps verified individually; **the image itself has not been
  built** in this environment (Docker daemon not running). CI (`.github/workflows/ci.yml`) builds and tests
  on Ubuntu and macOS with Python 3.10/3.12/3.13 but has not run yet (repository not published).

## What remains unverified (requires GPU / weights / data / people)

1. Running `CosmosCounterfactualRunner` on a CUDA GPU with `model_ema_bf16.safetensors`, in particular
   that the dataset loader path in `_default_loader` matches `inference_open_h.py` for every embodiment.
2. Non-CMR `stats_cosmos.json` files (CMR `stats_cosmos-44D.json` verified on real data).
3. Action layouts of non-CMR embodiments on real batches (CMR verified on real data).
4. Medical-SAM3 masks: instance quality on generated frames, and the label-map conversion (overlapping
   instances are resolved first-come).
5. ARC identifiability on real data: CMR endoscope motion (thumbstick) and depth changes may make many
   episodes unavailable; the gate thresholds (R² ≥ 0.25 etc.) were not tuned on real data.
6. Detector thresholds on real predictions (expect different noise levels; tune on a split disjoint from evaluation).
7. Human reviewer effort and agreement (reviewer study).
8. Runtime and memory at real resolution (512×288 or 854×480, 73 frames).

## Checklist of experiments that need real Cosmos outputs and GPU hardware

- [ ] `surgos cosmos-preflight --embodiment cmr_versius --ckpt … --dataset …` passes on the GPU host.
- [ ] Generate baseline predictions with upstream `inference_open_h.py --save_comparison` for ≥ 3 episodes ×
      ≥ 3 seeds per dataset (CMR procedures + ≥ 2 dVRK datasets); import with `surgos import-upstream-inference`
      (supply `--actions-dir` exported by the counterfactual runner to enable ARC).
- [ ] Run the counterfactual job (`python -m surgos.adapters.cosmos --job job.json`) with `scale` {0, 0.5, 1.5, 2},
      `reverse_direction`, `zero_motion`, `swap_arms` and ≥ 3 seeds.
- [ ] Segment GT and predictions with the CholecSeg8k-fine-tuned Medical-SAM3 (`segmentation.mode: sam3`) or
      supply annotated masks; record provenance.
- [ ] `surgos run` + `surgos baseline` + `surgos report`; confirm shared-metric parity with an upstream
      `quant_eval` JSON for the same episodes (`surgos import-upstream-json`).
- [ ] Measure ARC availability rates and GT ceilings per embodiment; report unavailable fractions.
- [ ] Obtain independent failure labels (blinded annotators) on a held-out split; evaluate detectors.
- [ ] Run the reviewer study (REVIEWER_STUDY_PROTOCOL.md) and report time/recall differences with intervals.
- [ ] Compare ≥ 2 checkpoints with paired statistics on shared episodes.
- [ ] Measure runtime/memory at native resolution.
