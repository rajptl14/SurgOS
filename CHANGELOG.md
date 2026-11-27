# Changelog

## 0.1.0, initial release
* Metrics: FDS/SSIM/GATC/TCD (NVIDIA definitions, parity-tested), PSNR, horizon curves, ARC,
  counterfactual separability / locality / differential ARC, instrument tracking.
* Ten heuristic failure-indicator categories with label-based evaluation.
* Episode-cluster statistics, paired comparisons, comparability checks.
* Experiment engine, bundle format, importers for upstream outputs, GPU counterfactual runner (untested on GPU).
* Baseline comparison against NVIDIA's unmodified metric code; reviewer-study tooling.
* FastAPI + React interface; synthetic validation benchmark; `surgos reproduce`.
