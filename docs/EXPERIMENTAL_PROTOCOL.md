# Experimental protocol (real Cosmos-H-Surgical-Simulator outputs)

This protocol describes how to produce scientifically interpretable SurgOS results. Steps marked **GPU**
require a CUDA GPU and the upstream environment (`uv sync --extra=cu128`).

## 1. Pre-registration (before looking at results)

Record in the experiment config `description` and a dated note:
* primary questions and metrics (e.g. ARC of checkpoint A vs B on held-out CMR episodes);
* datasets, splits, episode selection rule, seeds (≥ 3 per episode), prediction horizon (chunks);
* perturbation set and magnitudes;
* detector thresholds (fixed from a disjoint tuning split, or SurgOS defaults);
* analysis plan: estimates with 95% episode-cluster intervals; paired comparisons on shared episodes;
  Holm correction across the pre-specified metric family.

## 2. Data

* Use only appropriately licensed public or lab-authorised data (Open-H is public); no patient-identifiable data.
* Download explicitly (SurgOS never downloads): checkpoint `model_ema_bf16.safetensors` and per-episode
  files with the `meta/` files listed in `docs/inference_surgical.md` of the upstream repo.
* Episode selection: held-out episodes (upstream `test` split = trailing 5% of samples, or an explicit
  list): never episodes used to tune SurgOS thresholds. Use `--data_split full` only with explicit IDs.
* Respect per-dataset `exclude_splits` (e.g. Stanford `fail`, `bad_frames`).

## 3. Generating predictions (GPU)

```bash
surgos cosmos-preflight --embodiment cmr_versius --ckpt CKPT --dataset DS     # no downloads; checks only
# counterfactual + baseline rollouts with recorded actions (writes a SurgOS bundle):
python -m surgos.adapters.cosmos --job configs/cosmos_counterfactual_job.example.json
# or upstream-only inference, then import:
surgos cosmos-command --embodiment cmr_versius --ckpt CKPT --dataset DS --episodes 0,1,2
surgos import-upstream-inference results/open_h_eval --embodiment cmr_versius --dataset cholecystectomy \
   --checkpoint-id iter12k --out bundles/ckpt12k --stats DS/meta/stats_cosmos-44D.json --actions-dir ACTIONS
```
Use identical seeds and episodes for every checkpoint to enable paired comparisons. Record GPU type,
driver, CUDA and upstream commit (the manifest records the repository commit automatically).

## 4. Segmentation

Use the CholecSeg8k-fine-tuned Medical-SAM3 exactly as upstream (`segmentation.mode: sam3`) or supply
annotated masks with provenance in the bundle (`segmentation_source`). The heuristic colour segmenter
is refused for non-synthetic bundles. Report segmentation provenance with every GATC/TCD/ARC result.

## 5. Running the evaluation

```bash
surgos run configs/cosmos_eval.example.yaml --workers 8
surgos baseline workspace/runs/<run_id>
surgos report workspace/runs/<run_id>
```
Check `manifest.json` for errors and `summary.json → per_model → metrics → unavailable_reasons`. Report
the fraction of samples for which each metric is unavailable and why.

## 6. Analysis rules

* Report estimates with 95% intervals and n episodes; never pool frames or seeds as independent units.
* Compare models only via paired comparisons on shared episodes with compatible signatures
  (`/api/compare` refuses otherwise); report Holm-adjusted p-values only as secondary information.
* Report ICC to show whether seed noise dominates.
* Report per-dataset/embodiment results and micro vs macro means; flag ranking reversals.
* For counterfactuals, report separability against the seed noise floor; do not interpret differential ARC
  where the identifiability gate failed.
* Failure detections are candidates: report human-verified precision (Failure Review) and, where independent
  labels exist, event-level P/R/F1 with the tolerance used.
* Report negative and null results.

## 7. Independent failure labels

Annotators label failures on held-out samples **without** SurgOS detections visible (Failure Review →
blind mode), using the category definitions in `METRICS.md §5`. At least two annotators per sample;
report Krippendorff's α before using labels as reference. Labels are stored per sample as
`labels.json` (`{"events": [{"category", "acceptable", "frame_start", "frame_end"}]}`) and referenced from
the bundle.
