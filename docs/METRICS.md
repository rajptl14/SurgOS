# SurgOS metric definitions

This document gives the exact definitions, assumptions and limitations of every quantity SurgOS
reports. Each metric is tagged by origin:

* **[upstream]**: defined by NVIDIA in `scripts/cosmos_h_surgical_simulator_quant_eval.py` /
  `scripts/README_EVALUATION.md`. SurgOS re-implements it and tests numerical parity against the
  unmodified upstream code (`tests/test_metrics.py`, `surgos baseline`).
* **[established]**: a standard metric from the literature (PSNR, SSIM).
* **[surgos]**: proposed in SurgOS. These have **not** been validated against expert judgement or
  clinical outcomes, and SurgOS does **not** claim they are novel in the scientific literature: no
  systematic literature review has been performed.

Notation: a stitched episode has frames `t = 0..T-1`; frame 0 is the conditioning frame; with
Cosmos autoregressive stitching (`inference_open_h.py`), `T = 1 + 12·C` for `C` chunks and chunk
boundaries fall between frames `12c` and `12c+1`. `G_t` and `P_t` are ground-truth and predicted
frames. Actions `a_k`, `k = 0..N-1`, `N = T-1`.

---

## 1. Visual fidelity

### FDS: Frame Decay Score [upstream]
Frames normalised to `[-1, 1]` (`x/127.5 − 1`).

```
L1_t = mean_{i,j,c} |P_t − G_t|,   t = 1..T−1
FDS  = (1/(T−1)) Σ_t L1_t
```
Also reported upstream: `std(L1_t)`, the least-squares slope of `L1_t`, and per-phase means over
generated-frame indices `[0,12)`, `[12,36)`, `[36,72)` ("early/mid/late"). Phases beyond the
available horizon are reported as unavailable (upstream: NaN).

### SSIM [established, upstream configuration]
`skimage.metrics.structural_similarity(P_t, G_t, data_range=2, channel_axis=2)` on the
`[-1, 1]`-normalised frames (7×7 uniform window, skimage defaults), averaged over `t = 1..T−1`.

### PSNR [established]
`PSNR_t = 10·log10(255² / MSE_t)` on uint8 frames; identical frames are capped at 100 dB.

### Horizon curves and progressive divergence [surgos]
* Per-frame L1 / SSIM / PSNR / GATC / TCD / drift curves are aggregated per model with a 95%
  episode-cluster percentile bootstrap band per frame (frames with < 3 contributing episodes have no band).
* Per episode, a Theil-Sen slope of `L1_t` with its rank-based 95% interval (SciPy `theilslopes`)
  describes progressive divergence. This is a descriptive statistic of one autocorrelated series,
  not a population-level test.
* Horizon crossing: first generated frame where `L1_t > τ` (default 0.3) for 3 consecutive frames.

---

## 2. Instrument consistency (require instrument masks)

### GATC: GT-Anchored Tool Consistency [upstream]
For each frame (conditioning frame excluded), GT tool mask `M_t` dilated by `r = 10` px:
`s_t = max_{Δt∈{−1,0,1}, |Δx|,|Δy|≤k} ZNCC(gray(G_t), shift(gray(P_{t+Δt}), Δx, Δy) | M̃_t)`,
presence penalty `p_t = min(1, E[|∇P_t| | M̃_t] / (E[|∇G_t| | M̃_t] + ε))`,
`GATC = median_t s_t·p_t` over frames with `|M̃_t| ≥ 50`. Default `k = 3`.
SurgOS computes shifted generated frames once per frame and reuses them across the temporal window;
results are identical to upstream (tested to 1e-9). SurgOS additionally exports `p_t` per frame,
used by the tool-disappearance detector when predicted masks are unavailable.

### TCD: Tool Centroid Distance [upstream]
Per frame, Hungarian matching of GT and predicted instance centroids; unmatched GT instances cost
`D_miss = ½·image diagonal`; `TCD_t = (Σ matched distances + misses·D_miss)/N_gt`; frames without GT
tools excluded; `TCD = median_t TCD_t` (pixels).

### Tracking, drift, presence, smoothness [surgos]
* **Coordinate frame**: image pixels on the evaluated grid, origin top-left, x right, y down. Never
  robot space.
* **Observations**: per-instance mask centroid (instances ≥ `min_area_px`, default 50).
* **Tracking**: if instance ids are temporally consistent (annotations, synthetic oracle) they are used
  directly; otherwise frame-to-frame Hungarian assignment with gating `max_jump_px·gap` (default 60 px)
  and re-acquisition after ≤ 3 missing frames. A genuine jump larger than the gate fragments the track;
  the trajectory-jump detector therefore also inspects track fragmentation.
* **Track matching**: one-to-one Hungarian matching of predicted to GT tracks on mean co-visible
  centroid distance, penalised by low co-visibility.
* **Drift** `d_t = ‖x^pred_t − x^gt_t‖` per matched pair; mean, median, final and least-squares slope.
* **Presence**: frame-level recall (`GT has ≥1 tool ∧ pred has ≥1`)/(`GT has ≥1`), precision, and
  per-frame count agreement.
* **Smoothness**: RMS jerk (third difference) of predicted vs GT tracks; ratio reported.
* **Uncertainty proxy** `σ_px`: max centroid displacement when the mask is eroded or dilated by 1 px.
  It is a boundary-sensitivity proxy, not a calibrated standard error, and is exactly 0 for centrally
  symmetric masks.

---

## 3. ARC: Action-Response Consistency [surgos]

**Question.** When the robot is commanded to move an instrument, does the predicted video show that
instrument moving accordingly?

**Inputs.** Physical actions (normalised actions are de-normalised with the dataset's
`stats_cosmos*.json`; without statistics ARC is unavailable), GT instrument masks, predicted
instrument masks, the embodiment layout.

**Commanded motion.** For arm `a` with a Cartesian channel, per-step commanded translation
`Δu_k ∈ R³`. Upstream `rel_xyz_rot6d` translations are cumulative relative to the chunk reference
pose, so `Δu_k = u_k − u_{k−1}` with `u_{−1} = 0` at each chunk start; `delta_xyz` (Moon) is already
per-step. Units and frame are those of the embodiment (e.g. CMR Versius: camera frame, motion-scaled to
instrument space; see `scripts/README_ACTION_SPACE.md`).

**Observed motion.** `Δx_k = x(k+1+ℓ) − x(k+ℓ)` for the instrument track associated with arm `a`
(pixels), with alignment lag `ℓ` (default 0: action `k` drives frame `k+1`). A transition is invalid
if the instrument is missing in either frame or its mask area changes by more than 40% (entering or
leaving the view, occlusion).

**Response map.** `Δx ≈ J_a Δu`, `J_a ∈ R^{2×3}`.
* *gt-fitted* (default): ridge least squares on the **ground-truth** video of the same episode,
  `J = (ΔXᵀΔU)(ΔUᵀΔU + λI)⁻¹`, `λ = 10⁻⁶·tr(ΔUᵀΔU)/3`, no intercept. This absorbs unknown intrinsics,
  depth, axis conventions and the centroid-vs-tip geometry, under a locally linear assumption
  (approximately constant depth and pose over the episode).
* *calibrated*: `J = diag(f_x, f_y)·A / Z` from a user-supplied pinhole model (`A` maps embodiment
  axes to image axes). Valid only for small motions at approximately constant depth; it models the
  tool tip, so it is biased when the centroid of a long instrument mask is tracked.

**Arm → track association.** Either supplied (`arm_track_map`) or the injective assignment of arms to
the 6 most persistent GT tracks that maximises total in-sample R².

**Identifiability gate** (on GT). ARC for arm `a` is reported only if
(i) ≥ 8 valid GT transitions, (ii) leave-one-chunk-out (cross-fitted) uncentred
`R² = 1 − Σ‖Δx − Ĵ Δu‖²/Σ‖Δx‖² ≥ 0.25`, and (iii) median expected motion ≥ 0.5 px.
Otherwise the arm is **unavailable** with the reason. Nothing is imputed.

**Scores** with expected motion `x̂_k = J Δu_k` over valid transitions `V`:
```
ARC   = Σ_V ⟨Δx_k, x̂_k⟩ / sqrt( Σ_V ‖Δx_k‖² · Σ_V ‖x̂_k‖² )            ∈ [−1, 1]
Gain  = Σ_V ⟨Δx_k, x̂_k⟩ / Σ_V ‖x̂_k‖²                                    (1 = correct scale)
Dir   = Σ_W ‖x̂_k‖ cos(Δx_k, x̂_k) / Σ_W ‖x̂_k‖,   W = {k : ‖x̂_k‖ ≥ 0.5 px}
NRE   = sqrt( Σ_V ‖Δx_k − x̂_k‖² / Σ_V ‖x̂_k‖² )
```
ARC is the uncentred vector correlation between expected and observed per-step motion: +1 when the
instrument moves along the commanded direction profile (any global scale), 0 when its motion is
unrelated to the command or absent, −1 when systematically reversed. It is invariant to a global
scale, which `Gain` reports separately. The sample-level ARC pools all available arms (energy
weighting).

**Reference ceiling.** ARC on the GT video using cross-fitted `J` (`ARC_gt`) reflects tracking noise and
model misspecification; a prediction cannot be expected to exceed it systematically.

**Outlier sensitivity.** ARC is energy-weighted, so a single large jump dominates it. `ARC_trimmed`
excludes transitions whose residual `‖Δx − x̂‖` has robust z > 5; it is reported alongside ARC,
never instead of it, and large jumps are flagged separately by the failure detectors.

**Temporal correspondence.** ARC is re-evaluated for lags `ℓ ∈ [−3, 3]` (same `J`); the arg-max for
the prediction and for GT are reported.

**Uncertainty.** Chunk-block bootstrap (500 replicates, transitions within a chunk resampled together)
of ARC per arm; motion SNR = median `‖x̂‖` / (√2 · median `σ_px`).

**Validation performed (implementation correctness only).** On controlled geometry
(`tests/test_arc.py`): faithful motion → ARC > 0.97 and gain ≈ 1; reversed → ARC < −0.95; static →
ARC ≈ 0; half motion → gain ≈ 0.5; 2-frame delay → best lag 2; calibrated vs fitted `J` agree within 2%;
normalised-with-statistics equals physical input.

**Limitations.** Image-space only; translation only (rotation and gripper channels are not scored);
assumes a locally linear, time-invariant camera-robot relation over the episode (endoscope motion,
e.g. CMR thumbstick-driven camera moves, violates it and lowers the GT R², making ARC unavailable
rather than wrong); depends on instrument segmentation quality and on arm↔instrument association;
requires GT video of the same episode to fit `J` (or a calibration).

---

## 4. Counterfactual action sensitivity [surgos]

Given predictions from the same initial frame under the original actions `A` (replicate seeds
`s ∈ S`) and under a perturbed sequence `A'`:

* `D(V, W) = mean_{t≥1} mean |V_t − W_t|` on `[−1,1]` (FDS scale).
* **Noise floor** `within = mean_{s≠s'} D(V^A_s, V^A_{s'})` (pooled with replicates of `A'` when available).
* **Effect** `between_cross = mean_{s≠s'} D(V^{A'}_s, V^A_{s'})` (cross-seed, so both terms contain the
  same sampling variability); `between_same_seed` is also reported.
* **Separability** `CS = between_cross / within`. `CS ≈ 1`: the change is indistinguishable from
  seed-to-seed variability. Requires ≥ 2 seeds; otherwise "indeterminate".
* **Locality** `LR = (Σ|ΔV| inside dilated instrument masks / Σ|ΔV|) / (mask area / image area)`. A
  model whose response to a motion command is concentrated at the instruments has `LR ≫ 1`; a model
  that re-renders the whole scene has a lower LR.
* **Differential ARC (cARC)**: ARC between the observed differential instrument motion
  `Δx(V^{A'}) − Δx(V^A)` (same seed, tracks matched GT→original→perturbed) and the expected
  differential `J(Δu' − Δu)` with `J` from the GT-fitted response model of the episode. This isolates
  action-induced change from content shared by both rollouts. Unavailable if `J` is not identifiable
  or the perturbation implies no instrument motion change.
* **Dose-response**: Spearman ρ between `|α − 1|` and divergence across `scale(α)` perturbations
  (descriptive, per episode).
* **Verdict** (heuristic, configurable thresholds): `insensitive` (CS ≤ 1.2), `weakly-sensitive`
  (1.2 < CS < 1.5), and for CS ≥ 1.5: `responsive-coherent` (cARC ≥ 0.5), `responsive-incoherent`
  (cARC ≤ 0.2), `responsive-partial`, `responsive-unlocalized` (no cARC and LR < 1.2),
  `responsive-unverified` (no cARC).

**Perturbations** (`surgos.counterfactual`) are applied in physical space and re-normalised:

| Kind | Definition | Validity |
|---|---|---|
| `scale(α)` | translation × α | Cartesian arms; needs statistics |
| `reverse_direction` | translation × −1 (mirrored motion) | Cartesian arms; needs statistics |
| `time_reverse` | reverse per-step order within chunks | **only** `delta_xyz`; refused for chunk-relative poses (would create a jump at each chunk start) |
| `zero_motion` | translation = 0, rot6d = identity, gripper held at chunk-start value | needs statistics (normalised 0 ≠ zero motion) |
| `axis_offset(v)` | add constant per-step velocity v | Cartesian arms; needs statistics |
| `swap_arms(a,b)` | exchange two arms' channel blocks | identical layouts only |
| `noise(σ)` | Gaussian in normalised (z) units on translation dims | always |
| `substitute` | actions from another episode | same shape/embodiment |

Padding dimensions are never modified.

---

## 5. Failure indicators [surgos, heuristic]

All detectors produce *candidate* indicators with frame intervals, a score (≥ 1 means threshold
reached; severity high ≥ 2), the evidence values and the thresholds used. Same-category detections
separated by ≤ 3 frames are consolidated into one event.

| Category | Rule (defaults) | Requires |
|---|---|---|
| discontinuity | robust z of `e_t − g_t` > 4, `e_t > 0.02`, `e_t > 2 g_t` (`e`,`g`: mean abs frame difference of pred / GT) | video (GT optional) |
| chunk_boundary_discontinuity | as above, at a chunk boundary transition | video |
| fidelity_drop | robust z of `ΔL1_t` > 4 and `ΔL1_t > 0.03` | GT |
| progressive_divergence | Theil-Sen slope CI > 0 and slope·horizon ≥ 0.08 | GT |
| tool_disappearance | GT instance count exceeds predicted count for ≥ 2 frames; or GATC presence `p_t < 0.4` for ≥ 2 frames | masks |
| trajectory_jump | predicted track speed robust z > 5 and > 8 px (not matched by GT speed), or track fragmentation with a > 24 px jump | masks |
| inconsistent_tool_motion | windowed (4 steps) ARC < −0.2 where expected motion ≥ 4 px and GT windowed ARC ≥ 0.3 | ARC |
| detail_loss | Laplacian-variance ratio (pred/GT) relative to its first-chunk median < 0.5 for ≥ 2 frames | video |
| motion_freeze | `e_t < 0.15·min(g_t, median e)` while `g_t > 0.001`, ≥ 3 frames | GT |
| perturbation_failure | GT-free detectors firing on a counterfactual prediction but not on the original | counterfactuals |

**Evaluation against independent labels** (`surgos.failures.evaluation`): event-level, greedy one-to-one
matching with ±2-frame tolerance. Each labelled event has one primary category (recall) and optional
acceptable secondary categories (precision). Sample-level systematic behaviours (e.g. a model that
drifts throughout) are scored as sensitivity/specificity and excluded from event-level scoring.

---

## 6. Statistics

* **Unit of analysis: episode.** Seeds of one episode are averaged before resampling; frames are
  never treated as independent observations.
* **Intervals:** BCa bootstrap (2000 replicates) of the mean of episode means, resampling episodes,
  stratified by dataset by default (preserves benchmark composition). Fewer than 3 episodes → no interval.
* **Paired model comparison:** units matched on (episode, seed), collapsed to episodes; difference
  `b − a`; BCa CI; exact sign-flip permutation test (n ≤ 16, else 20 000 Monte-Carlo permutations);
  Wilcoxon signed-rank; Cohen's `d_z`; Holm correction across metrics within each model pair.
* **Variance components:** one-way random-effects ICC(1) of episode vs seed variance.
* **Composition:** micro (pooled) vs macro (mean of per-dataset means) and per-dataset ranking
  agreement, to expose Simpson-type reversals.
* **Comparability:** comparisons are refused when metric configuration, synthetic status, resolution or
  preprocessing differ, or no episodes are shared; warnings for partial overlap, different horizons,
  seeds, dataset coverage or segmentation provenance.
* **Reviewer agreement:** Cohen's κ (pairwise), Krippendorff's α (nominal, handles missing ratings),
  human-verified precision per category with Wilson 95% intervals.

A note on upstream intervals: upstream `_ci95` is a normal approximation over all episode×seed rows.
On the synthetic benchmark the SurgOS stratified cluster bootstrap was **not** uniformly wider (width
ratios 0.68-1.01 in the demo run), because stratification by dataset removes between-dataset variance.
SurgOS therefore does not claim upstream intervals are overconfident in general; the two estimators
answer different questions, and treating seeds as independent remains unjustified when seed-to-seed
variance is small relative to episode variance (high ICC).
