# Prediction bundle format (`surgos.bundle/1`)

A bundle holds the predictions of **one model/checkpoint**. Any world model can be evaluated by writing
a bundle; no SurgOS code changes are required.

```
<bundle>/bundle.json
<bundle>/samples/<sample_id>/gt.{mp4,npy,npz}      ground-truth video, frame 0 = conditioning frame
<bundle>/samples/<sample_id>/pred.{mp4,npy,npz}    prediction, same resolution, frame 0 = conditioning frame
<bundle>/samples/<sample_id>/actions.npy           optional (N, 44) or native width; N = T − 1
<bundle>/samples/<sample_id>/masks_gt.npz          optional: labels (T,H,W) int instance ids (0 = background)
<bundle>/samples/<sample_id>/masks_pred.npz        optional
<bundle>/samples/<sample_id>/labels.json           optional independent failure labels
<bundle>/samples/<sample_id>/cf/<cf_id>/pred.*     optional counterfactual prediction (+ actions.npy, masks.npz)
```

## `bundle.json`

```json
{
  "schema": "surgos.bundle/1",
  "bundle_id": "cosmos-h@iter12k:cholecystectomy",
  "synthetic": false,
  "model": {"name": "cosmos-h-surgical-simulator", "checkpoint_id": "iter_000012000-v2", "adapter": "import:upstream-inference"},
  "provenance": {"imported_from": "..."},
  "samples": [{
    "sample_id": "cholecystectomy-ep00003-s0",
    "dataset": "cholecystectomy", "procedure": "cholecystectomy", "embodiment": "cmr_versius",
    "episode_id": "3", "seed": 0, "fps": 10,
    "gt_video": "samples/cholecystectomy-ep00003-s0/gt.mp4",
    "pred_video": "samples/cholecystectomy-ep00003-s0/pred.mp4",
    "actions": "samples/cholecystectomy-ep00003-s0/actions.npy",
    "action_space": "normalized",
    "stats": "/data/Open-H/.../meta/stats_cosmos-44D.json",
    "action_lag": 0,
    "masks_gt": null, "masks_pred": null, "segmentation_source": null,
    "labels": null,
    "calibration": null,
    "arm_track_map": null,
    "counterfactuals": [{"cf_id": "scale_2", "perturbation": {"kind": "scale", "alpha": 2.0},
                         "pred_video": "samples/.../cf/scale_2/pred.mp4", "actions": "samples/.../cf/scale_2/actions.npy",
                         "seed": 0, "generated_by": "cosmos"}]
  }]
}
```

Field notes:

* `synthetic` is mandatory and is shown on every result.
* `episode_id` + `dataset` define the resampling cluster; multiple seeds of one episode are separate samples.
* `action_space`: `normalized` (model-facing, mean-std z-scores; requires `stats` or `stats_inline` for any
  physical analysis) or `physical`.
* `stats`: path to an upstream `stats_cosmos*.json` (`{"action.<key>": {"mean": [...], "std": [...]}}`),
  or `stats_inline` with the same content.
* `action_lag`: alignment assumption (action k drives frame k + 1 + lag).
* `calibration` (optional, for ARC calibrated mode): `{"fx", "fy", "depth", "axes": [[...],[...]]}`.
* `arm_track_map` (optional): `{arm: instance_id}` when mask instance ids are temporally consistent.
* Paths are relative to the bundle directory (or absolute). Videos must not be resized relative to each other.
* Counterfactual `generated_by`: `cosmos` (real model), `synthetic-renderer`, or `import`; non-Cosmos origins are
  displayed as such.

Validate with `surgos validate-bundle <bundle>`.
