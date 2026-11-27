# Baseline comparison: upstream NVIDIA evaluation workflow vs SurgOS

## 1. Protocol

**Baseline.** NVIDIA's evaluation workflow as shipped in `scripts/cosmos_h_surgical_simulator_quant_eval.py`:
per-episode FDS/SSIM (+ L1 slope, 3 chunk-phase L1), GATC and TCD (with tool masks), aggregated per
checkpoint with `aggregate_checkpoint_results` (`_ci95`: normal approximation over episode×seed rows),
reported as a log, JSON (per-frame curves stripped) and plots. SurgOS executes these functions
**unmodified** (AST-extracted from the upstream file; sha256 recorded) on exactly the same frames and masks.

**SurgOS.** The full SurgOS run on the same bundles: upstream-equivalent metrics plus PSNR, horizon curves,
tracking, ARC, counterfactual analysis, failure localisation, episode-cluster statistics.

**Measured** (`surgos baseline <run_dir>` → `results/baseline_comparison.json`):

| Question | Measurement |
|---|---|
| Do shared metrics agree? | per-sample absolute differences for FDS (mean, std, slope, 3 phases), SSIM, GATC (score, coverage, phases), TCD (score, coverage, phases); tolerances 1e-6 (FDS/SSIM), 1e-5 (GATC), 1e-4 px (TCD) |
| Additional failure categories | categories each workflow can localise in time; categories SurgOS actually detected |
| Detection accuracy vs independent labels | (a) event level, category-agnostic: SurgOS detections vs a baseline detector built from the only frame-level signal upstream computes (per-frame L1, robust-z of increments > 4 and Δ > 0.03); (b) sample level: SurgOS "any detection" vs upstream FDS ranking with **oracle k** (= number of truly positive samples; favours the baseline) |
| Time to find failures / review effort | **proxy**: frames an idealised reviewer inspects to find 50/80/100% of labelled events, baseline: episodes in descending FDS order, each scanned from frame 0; SurgOS: detection windows (±2 frames) in descending score, then a full scan of unseen frames. Reported twice: windows excluding categories declared systematic for the sample, and all windows |
| Research steps automated | fixed 18-item checklist (`AUTOMATION_CHECKLIST`) |
| Runtime overhead | CPU seconds per sample: upstream metric code vs SurgOS shared metrics vs full SurgOS pipeline (excludes decoding and model inference) |
| Interval estimation | upstream `_ci95` vs SurgOS stratified episode-cluster BCa on identical per-sample FDS values |

**Human review effort and reviewer agreement** require the reviewer study
(`REVIEWER_STUDY_PROTOCOL.md`); no human data has been collected yet.

## 2. Results on real data (NVIDIA Open-H, CMR Versius cholecystectomy)

Run `20261127-013419-open-h-cholecystectomy-real-data-5dbfe7`: one episode from each of 13 different recorded surgeries (`configs/openh_episodes.txt`; the
14th listed episode has no 7 consecutive valid chunks after NVIDIA's clutch filtering), 26 clips of 73 frames,
two classical reference predictors (hold last frame, optical-flow extrapolation).

| Measurement | Result |
|---|---|
| Shared-metric agreement with NVIDIA's code | 52/52 samples identical (max abs difference 0.0) |
| Failure categories localised in time | NVIDIA: 0. SurgOS: 3 fired on this data (fidelity drop, progressive divergence, motion freeze), 118 events |
| Runtime per clip (73 frames, 512x288, CPU) | NVIDIA metric code 1.7 s; SurgOS shared metrics 1.9 s; full SurgOS pipeline 2.2 s (x1.27) |
| Detection accuracy vs independent labels | not measurable: no independent failure labels exist for these clips |
| GATC / TCD / ARC / tracking | unavailable for both workflows (no public instrument segmentation model) |

**Decision reliability** (`surgos.baseline.decisions`; all subsets of k of the 13 surgeries; null = random
within-surgery swap of model labels; NVIDIA rules executed with NVIDIA's unmodified aggregation code).
Detection rate on the real data, false-alarm rate on the null:

| Metric | Rule | k=3 | k=6 | k=8 | k=10 | k=13 | False alarms (k=3..13) |
|---|---|---|---|---|---|---|---|
| FDS | NVIDIA rank by mean | 100% | 100% | 100% | 100% | 100% | 100% |
| FDS | NVIDIA `_ci95` non-overlap | 22% | 29% | 37% | 49% | 100% | 0.5-9% |
| FDS | SurgOS paired test | abstains | 100% | 100% | 100% | 100% | 3-6% |
| SSIM | NVIDIA `_ci95` / SurgOS | 15% / abstains | 24% / 100% | 44% / 100% | 77% / 100% | 100% / 100% | 0-3% / 3-5% |
| PSNR | NVIDIA `_ci95` / SurgOS | 13% / abstains | 21% / 100% | 31% / 100% | 48% / 100% | 100% / 100% | 0.5-3% / 4-6% |

Interpretation: NVIDIA's ranking always names a winner and so cannot distinguish a real difference from noise.
NVIDIA's intervals (which treat every clip as independent) detect this difference reliably only with all 13
surgeries; SurgOS's paired test detects it with 6, with false alarms near the nominal 5%. SurgOS's exact test
abstains below 6 surgeries by design. Wrong verdicts: 0% for every rule.

At real resolution SurgOS's full pipeline is slower than NVIDIA's metric code (it computes more); on the
small synthetic frames below, the GATC frame cache made it faster.

An earlier run used 8 consecutive segments of a single surgery; because those segments are not independent,
it was replaced by the 13-surgery design above (archived, not published).

## 3. Results on the SYNTHETIC benchmark (implementation verification only)

> These numbers come from `surgos demo` (run `20261126-202907-synthetic-validation-demo-3b805a`,
> 4 synthetic models × 12 episodes × 2 seeds, 37 frames at 192×108, macOS arm64 CPU). The benchmark,
> its failures and its labels were constructed by SurgOS, and the detector thresholds were chosen by
> the same author. They demonstrate that the comparison machinery works and how the workflows behave on
> known failures. **They are not evidence about real Cosmos predictions and must not be quoted as an
> improvement of SurgOS over NVIDIA's workflow.**

### 2.1 Shared-metric agreement
All 96/96 samples agree on every shared quantity; maximum absolute difference **0.0** for FDS, SSIM,
slope, phases, GATC and TCD. (SurgOS's GATC reuses shifted frames; the arithmetic is identical.)

### 2.2 Failure localisation
Upstream localises **0** failure categories in time (episode-level scalars and three chunk phases only).
SurgOS defines 10 heuristic categories; 9 fired at least once in this run.

### 2.3 Detection vs injected labels (event level, category-agnostic, ±2 frames)

| Synthetic model | SurgOS P / R / F1 | Upstream-L1 baseline P / R / F1 |
|---|---|---|
| faithful (11 events) | 1.00 / 0.82 / 0.90 | 1.00 / 0.18 / 0.31 |
| drifting (15) | 1.00 / 0.87 / 0.93 | 1.00 / 0.33 / 0.50 |
| action_blind (13) | 0.87 / 1.00 / 0.93 | 1.00 / 0.54 / 0.70 |
| mirrored (13) | 1.00 / 0.77 / 0.87 | 1.00 / 0.31 / 0.47 |

The single-signal baseline is perfectly precise but misses most events (it only sees error spikes);
the gain from SurgOS is recall, at some cost in precision for one model. Sample-level comparison is
**degenerate** for three models (every sample is positive because their systematic behaviour is
labelled), and for `faithful` SurgOS F1 = 1.00 vs 0.67 for the oracle-k FDS ranking (6 positive samples).

### 2.4 Review-effort proxy (simulated idealised reviewer; 888 frames per model)

Frames inspected to find a fraction of labelled events (relative change = SurgOS vs baseline):

| Model | 50% | 80% | 100% | 80%, all detection windows |
|---|---|---|---|---|
| faithful | 42 vs 163 (−74%) | 79 vs 285 (−72%) | 398 vs 396 (+1%) | 79 vs 285 (−72%) |
| drifting | 86 vs 467 (−82%) | 112 vs 622 (−82%) | 652 vs 768 (−15%) | 185 vs 622 (−70%) |
| action_blind | 48 vs 469 (−90%) | 82 vs 696 (−88%) | 118 vs 751 (−84%) | 539 vs 696 (−23%) |
| mirrored | 50 vs 382 (−87%) | 87 vs 580 (−85%) | 191 vs 727 (−74%) | 686 vs 580 (**+18%**) |

When a reviewer must also inspect windows of systematic behaviour (last column), the advantage
shrinks and becomes **negative** for `mirrored`. Finding *every* event offers little or no advantage
for `faithful` because missed events then require a full scan. This is a model of effort, not
measured human effort; it is the hypothesis the reviewer study must test.

### 2.5 Steps automated
Upstream automates 4 of the 18 checklist steps; SurgOS automates 18 (by construction of the checklist,
which lists SurgOS's features: read it as a feature inventory, not an outcome).

### 2.6 Runtime (CPU, per sample, excluding decoding and inference)
Upstream metric code 0.30 s; SurgOS shared metrics 0.22-0.23 s; full SurgOS pipeline 0.26-0.27 s
(ratio full/upstream ≈ 0.87). The full pipeline is faster than upstream's metric code because SurgOS
caches shifted frames in GATC. Counterfactual analysis added 1.9-2.8 s per model (4 episodes × 7
perturbations × 2 seeds). Peak RSS ≈ 250-260 MB. Real 512×288, 73-frame videos will be ~30× larger
per sample; this has not been measured.

### 2.7 Interval estimation
Width ratio (SurgOS stratified cluster BCa ÷ upstream `_ci95`): 0.68, 0.85, 1.01, 0.96. SurgOS
intervals were **not** systematically wider here. See METRICS.md §6.

## 4. What would constitute a stronger result

Re-run `surgos run` + `surgos baseline` on real Cosmos predictions (VALIDATION_STATUS.md checklist)
with failure labels produced **independently** of SurgOS (annotators blinded to detections, threshold
tuning on a disjoint split), and run the reviewer study. Report observed effect sizes with intervals,
including null or negative results; do not extrapolate from the synthetic figures above.
