# Attribution: NVIDIA's work vs SurgOS contributions

SurgOS is an evaluation and analysis layer built **on top of** NVIDIA's Cosmos-H-Surgical-Simulator. It
does not include, retrain, fine-tune, improve or independently reproduce the Cosmos model.

## NVIDIA Cosmos-H-Surgical-Simulator (upstream; Apache-2.0 code, NVIDIA Open Model License weights)

Everything outside `surgos/` in this repository is upstream and unmodified, including:

* the Cosmos Predict2.5-based action-conditioned surgical world model, its training and inference code
  (`cosmos_predict2/`, `inference_open_h.py`, `inference_cmr.py`, `ActionVideo2WorldInference`);
* the unified 44-D action space, per-embodiment transforms, normalisation and the Open-H data mixture
  (`groot_configs.py`, `state_action.py`, `scripts/README_ACTION_SPACE.md`);
* the quantitative evaluation pipeline and its metrics **FDS, GATC, TCD** and the SSIM configuration
  (`scripts/cosmos_h_surgical_simulator_quant_eval.py`, `scripts/README_EVALUATION.md`), and the
  Medical-SAM3-based tool segmentation wrapper it uses;
* the plotting script (`scripts/plot_quant_eval_results.py`).

Third-party components used upstream (Medical-SAM3, CholecSeg8k, LeRobot, Open-H datasets, etc.) are
listed in the root `ATTRIBUTIONS.md` and carry their own licences.

## SurgOS (this directory)

Implemented in SurgOS (original engineering; scientific novelty **not** claimed without a literature review):

1. **Action-Response Consistency (ARC)**: GT-fitted response map with cross-fitted identifiability
   gate, vector-correlation score, gain, direction, lag analysis, trimmed variant, block bootstrap.
2. **Counterfactual action sensitivity**: physically-valid perturbation algebra over the 44-D layout
   (including the normalised-zero ≠ zero-motion distinction), separability vs seed noise, locality,
   differential ARC, dose-response, heuristic verdicts; GPU runner that drives upstream inference.
3. **Temporal failure localisation**: ten heuristic indicator categories with evidence and thresholds,
   consolidation, chunk-boundary awareness, counterfactual-only failures, label-based P/R/F1 with
   primary/acceptable categories and sample-level systematic behaviours.
4. **Instrument trajectory analysis**: tracking, track matching, drift, presence, smoothness and a
   boundary-sensitivity uncertainty proxy, all explicitly in image space.
5. **Statistics**: episode-cluster BCa bootstrap (stratified), paired comparisons with exact sign-flip
   tests and Holm correction, ICC, composition/ranking checks, run comparability checks.
6. **Experiment engine**: bundle format, importers for upstream outputs, validated configuration,
   provenance manifests with input hashes, reproducible runs, CLI and Python API.
7. **Baseline comparison**: executes NVIDIA's unmodified metric code for parity and builds the
   baseline arm of the SurgOS-vs-upstream comparison; reviewer-study design and analysis.
8. **Web application**: FastAPI backend + React/TypeScript interface; persistent reviewer annotations.
9. **Synthetic validation benchmark**: renderer, synthetic models and failure injection used only to
   verify implementation correctness.

Re-implemented (not invented) by SurgOS: FDS, SSIM configuration, GATC and TCD follow NVIDIA's
definitions exactly and are parity-tested against NVIDIA's code. PSNR, SSIM, Theil-Sen, BCa bootstrap,
Hungarian matching, Cohen's κ, Krippendorff's α and Wilson intervals are standard methods.

## Vendored NVIDIA files

`src/surgos/_vendor/nvidia_cosmos_h/` contains byte-identical copies (checksum-tested) of
`scripts/cosmos_h_surgical_simulator_quant_eval.py` and `groot_configs.py` at upstream commit
`b87686732c9e`, under Apache-2.0 with NVIDIA's copyright notices intact, so SurgOS works standalone.
They are stored with a `.upstream` suffix and never imported; see `NOTICE`.

## Licensing

SurgOS source code is released under Apache-2.0, consistent with the repository's code licence. The
Cosmos-H-Surgical-Simulator weights are under the NVIDIA Open Model License and are never redistributed
or downloaded by SurgOS. Datasets must be used under their own licences; SurgOS requires no
patient-identifiable data.
