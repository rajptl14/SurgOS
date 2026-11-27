# SurgOS: action-aware reliability evaluation for action-conditioned surgical world models

*Methods document (research-paper style). Draft; no experimental results on real world-model outputs are reported here.*

## Abstract

Action-conditioned surgical world models generate future endoscopic video from an initial frame and
a sequence of robot actions. Existing evaluations of such models emphasise visual fidelity and
instrument appearance. We describe SurgOS, an open evaluation framework built on the NVIDIA
Cosmos-H-Surgical-Simulator pipeline that additionally measures (i) whether predicted instruments move
as commanded (Action-Response Consistency, ARC), (ii) whether predictions respond coherently to
controlled counterfactual changes of the action sequence, (iii) where along the prediction horizon
failures occur, and (iv) how reliable model comparisons are under episode-level resampling. All
proposed measures report unavailability explicitly rather than imputing values. We verify the
implementation on a synthetic benchmark with known ground truth and outline the protocol required to
validate the measures on real model outputs.

## 1. Motivation

A world model intended for surgical simulation or planning must do more than produce realistic frames:
its predictions must depend on the commanded actions in the right way. A model can obtain good
pixel-fidelity scores over short horizons while largely ignoring actions, the initial frame already
determines most pixels. Conversely, a model may respond to actions but with unstable rendering that
pixel metrics penalise without explaining. Evaluations therefore need measurements that are
*conditional on actions*, that *localise* failures in time, and statistics that respect the hierarchical
structure of the data (frames within seeds within episodes within procedures).

## 2. Related technical approaches

* **Upstream evaluation (NVIDIA Cosmos-H-Surgical-Simulator).** FDS (frame-level L1 decay), GATC (masked,
  shift-tolerant ZNCC around GT tool regions with a tool-presence penalty) and TCD (Hungarian-matched tool
  centroid distance), computed with Medical-SAM3 masks fine-tuned on CholecSeg8k, aggregated per checkpoint
  with per-chunk breakdowns (`scripts/README_EVALUATION.md`). SurgOS reuses these definitions and verifies
  numerical parity with NVIDIA's code.
* **Generic image/video quality measures** such as PSNR and SSIM (Wang et al., 2004) measure per-frame
  fidelity but not action dependence.
* **Action-conditioned video prediction and world models for robotics** are commonly evaluated with
  fidelity metrics and, in some works, with downstream policy or controllability measures. We have **not**
  performed a systematic literature review; we therefore make no claim that ARC or the counterfactual
  measures are novel, and recommend such a review before any publication claims.
* **Statistical practice.** Clustered/hierarchical bootstrap for dependent observations, paired
  permutation tests, Holm correction, and inter-rater agreement (Cohen's κ, Krippendorff's α) are
  standard tools that SurgOS applies.

## 3. Proposed methodology

Formal definitions are in `METRICS.md`; here we summarise the design rationale.

### 3.1 Action-Response Consistency (ARC)
Commanded per-step instrument translation (from the 44-D action vector, de-normalised and converted from
chunk-relative cumulative poses to increments) is mapped to an expected image displacement by a 2×3
response map `J` fitted on the ground-truth video of the same episode. ARC is the uncentred vector
correlation between expected and observed per-step instrument displacement in the prediction. Fitting `J`
on ground truth avoids requiring camera calibration, depth and axis conventions, and it makes the
measure transferable to counterfactual rollouts that have no ground truth. A cross-fitted (leave-one-chunk-out)
R² on ground truth acts as an identifiability gate: if the commanded motion does not explain observed
instrument motion even in real video, ARC is reported as unavailable. ARC computed on ground truth itself
gives a per-episode reference ceiling. Image-space and robot-space quantities are never mixed: `J` is the
explicit bridge, and ARC makes no claim about 3-D accuracy.

### 3.2 Counterfactual action sensitivity
For the same initial frame and seeds, predictions under the original and perturbed action sequences are
compared. Perturbations are defined in physical space and validated per embodiment (e.g. temporal reversal
is refused for chunk-relative poses; zero-motion requires normalisation statistics because the normalised
zero vector is the dataset-mean command, not zero motion). Three complementary measures separate
*meaningful responsiveness* from *instability*: separability (does the change exceed seed-to-seed
variability?), locality (is the change concentrated at the instruments?), and differential ARC (does the
instrument's *change* in motion match the *change* in command?).

### 3.3 Temporal reliability and failure localisation
Ten heuristic detectors produce candidate failure intervals with evidence and thresholds: discontinuities
(with autoregressive chunk-boundary attribution), fidelity drops, progressive divergence, tool
disappearance, trajectory jumps, motion inconsistent with commands, detail loss, motion freezes, and
failures that only appear under perturbation. They are explicitly *candidate indicators* for human review,
not hazards; precision/recall are only reported against independent labels.

### 3.4 Statistical treatment
The episode is the unit of analysis. Seeds are averaged within episode; intervals come from a
dataset-stratified episode-cluster BCa bootstrap; model comparisons are paired on shared episodes with
sign-flip tests and Holm correction; ICC quantifies seed vs episode variance; micro/macro means and per-dataset
rankings expose composition effects; run comparisons are refused when evaluation settings differ.

## 4. Implementation

Python package (`surgos`, NumPy/SciPy/OpenCV/scikit-image), FastAPI service, React/TypeScript interface.
Model outputs enter as *bundles*; runs are deterministic functions of bundles and a validated configuration
and write a provenance manifest (software versions, repository commit, configuration hashes, SHA-256 of
every input file). Real Cosmos inference is driven through the upstream `ActionVideo2WorldInference`
class with upstream chunking and seeding. See `ARCHITECTURE.md`.

## 5. Validation plan

1. **Implementation correctness (done).** Unit tests on controlled geometry and a synthetic benchmark with
   known actions, camera, masks and injected failures; exact parity with NVIDIA's metric code.
2. **Measurement validity on real outputs (pending).** On held-out Open-H episodes: ARC availability and
   GT ceilings per embodiment; ARC of predictions vs perturbed controls (e.g. actions from another episode
   should reduce ARC); convergent validity against blinded expert ratings of "does the instrument follow the
   command?"; test-retest across seeds (ICC).
3. **Detector validity (pending).** Independent, blinded failure annotations on a held-out split; thresholds
   tuned on a disjoint split; event-level P/R/F1 with intervals.
4. **Utility (pending).** Reviewer study (`REVIEWER_STUDY_PROTOCOL.md`) comparing time-to-failure discovery
   and recall with and without SurgOS assistance.

## 6. Limitations

* No result on real Cosmos predictions is reported; all quantitative results in this repository are from
  synthetic data built by the same author who designed the detectors (risk of optimistic bias).
* ARC requires instrument masks of adequate quality, a locally linear camera-robot relationship, and ground
  truth (or calibration) of the same episode; endoscope motion and large depth changes reduce identifiability.
* ARC covers translation only; rotation and gripper responses are not scored.
* Counterfactual inputs may be out of the training distribution (e.g. 2× motion); responses to them reveal
  model behaviour but not necessarily physical correctness.
* Heuristic detector thresholds are not tuned on real data.
* Image-space analysis cannot establish 3-D or robot-space correctness.
* Non-clinical research software; no claim of clinical validity or regulatory status.

## 7. Reproducibility

```bash
cd surgos && ./scripts/setup.sh          # venv + package + frontend build
.venv/bin/surgos demo                    # synthetic benchmark → run → baseline → report (CPU, ~1.5 min)
.venv/bin/python -m pytest               # 131 tests
.venv/bin/surgos serve                   # http://127.0.0.1:8765
```
Every run directory contains `manifest.json` (environment, hashes, seeds), `config.json` and all results.

## References (only those used directly)

* NVIDIA. Cosmos-H-Surgical-Simulator repository and `scripts/README_EVALUATION.md`, `scripts/README_ACTION_SPACE.md`.
* NVIDIA. Cosmos Predict2.5, arXiv:2511.00062 (as cited by the upstream README).
* Wang, Bovik, Sheikh, Simoncelli (2004). Image quality assessment: from error visibility to structural similarity. IEEE TIP.
* Zhou, Barnes, Lu, Yang, Li (2019). On the continuity of rotation representations in neural networks. CVPR (6-D rotation convention, as used upstream).
* Efron (1987). Better bootstrap confidence intervals. JASA (BCa).
* Sen (1968); Theil (1950), Theil-Sen slope estimator.
* Kuhn (1955). The Hungarian method for the assignment problem.
* Cohen (1960), κ; Krippendorff, α (Content Analysis, Sage).
* Holm (1979). A simple sequentially rejective multiple test procedure.
