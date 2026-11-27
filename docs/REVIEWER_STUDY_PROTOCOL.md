# Reviewer study protocol: does SurgOS reduce the effort to find simulation failures?

## Hypotheses (pre-specify before data collection)

* **H1 (effort):** median active review time per sample is lower with SurgOS assistance than in the
  baseline condition.
* **H2 (sensitivity):** reviewers find at least as many reference failure events with SurgOS assistance
  (non-inferiority margin pre-specified, e.g. −10 percentage points of recall).
* Secondary: precision of reviewer reports; inter-rater agreement; human-verified precision of SurgOS
  detectors per category.

## Conditions

* **baseline**: the upstream workflow: GT/prediction video side by side and the upstream episode-level
  metrics (FDS/SSIM/GATC/TCD). No SurgOS detections, timelines or ARC. In the UI: Failure Review →
  "blind (baseline condition)", where reviewers scan the episode and mark failures manually.
* **surgos**: Failure Review with SurgOS candidate detections, the timeline and evidence; reviewers
  confirm/reject detections and may add missed events manually.

## Materials

* **Held-out samples only.** Samples used to set or tune detector thresholds are excluded
  (`surgos study-create … --tuning-ids tuning.txt` refuses them).
* **Reference labels** produced independently (blinded annotators, ≥ 2 per sample, adjudicated), never
  derived from SurgOS detections.
* Real model outputs (synthetic samples may be used only for training reviewers on the interface).

## Design

* Within-reviewer, between-condition: each reviewer sees each sample once; half of their samples in each
  condition. Counterbalanced across reviewer pairs so every sample is reviewed equally often under both
  conditions (use an even number of reviewers). Randomised order with interleaved conditions.
* Generated with `surgos study-create <run_id> --reviewers r1 r2 r3 r4 --n-samples 40 --seed 1`; the
  balance report is stored with the study.
* Sample size: decide in advance (e.g. from a pilot's variance of log review time); report it.

## Procedure

1. Training on synthetic samples (not analysed).
2. Reviewers enter their reviewer ID and the study ID in Failure Review.
3. For each assigned sample in order: review under the assigned condition; mark failures (baseline) or
   confirm/reject/correct detections and add missed events (surgos); click "Finish sample" (baseline) or
   complete all detections of the sample (surgos). Active time counts only while the tab is visible.
4. No time limit; breaks allowed between samples.

## Outcomes and analysis (`surgos study-analyze <study_id>`)

* Per (reviewer, sample): active time, reported events, events matched to reference labels (±2 frames),
  recall and precision.
* Condition comparison paired by sample (each sample is reviewed under both conditions by different
  reviewers): mean difference with episode-cluster bootstrap CI, sign-flip test; report medians.
* Report observed effects with intervals. If the data show, e.g., a 30-50% reduction in time, report the
  computed value and its interval; if not, report the actual (possibly null or negative) result.
* Inter-rater agreement (Krippendorff's α) on detections reviewed by ≥ 2 reviewers.

## Threats to validity

Learning effects (mitigated by interleaving), reviewer expertise differences (within-reviewer design),
label quality (independent adjudicated labels), Hawthorne effects, synthetic-to-real gap, and the fact that
the SurgOS condition shows candidate locations that may anchor attention (measure recall of events *not*
flagged by SurgOS separately).
