# SurgOS architecture

SurgOS lives in `surgos/` inside the NVIDIA Cosmos-H-Surgical-Simulator repository. It does not modify
any upstream file. It reads upstream source in two places, both read-only: the metric functions in
`scripts/cosmos_h_surgical_simulator_quant_eval.py` (executed unmodified for parity), and
`groot_configs.py` (parsed by a drift test). The GPU adapter imports upstream inference and dataset
classes inside the upstream environment.

```
                     ┌───────────────────── upstream (unchanged) ─────────────────────┐
                     │ inference_open_h.py  ActionVideo2WorldInference  LeRobot loaders │
                     │ quant_eval.py metric functions   groot_configs.EMBODIMENT_REGISTRY│
                     └──────────▲──────────────────────▲──────────────────────▲──────┘
            GPU adapter (imports)│        AST-extracted, │ executed       drift │ test (ast)
                                 │                       │                      │
 ┌───────────────┐   bundles   ┌─┴──────────────┐      ┌─┴──────────────┐   ┌────┴─────────┐
 │ importers     ├────────────►│ io.bundle      │      │ baseline.*     │   │ embodiments  │
 │ synthetic.*   │             │ io.video/actions│     └─────▲──────────┘   └──────────────┘
 │ adapters.cosmos│            └───────┬────────┘            │
 └───────────────┘                     │                     │ parity / comparison
                                       ▼                     │
                        ┌──────────────────────────────┐     │
                        │ experiment.runner             │─────┘
                        │  per sample: fidelity, GATC,  │
                        │  TCD, tracking, ARC, detectors│
                        │  per episode: counterfactual  │
                        │ experiment.aggregate (stats)  │
                        └───────┬──────────────────────┘
                                ▼ run directory (JSON/JSONL/CSV + manifest)
         ┌──────────────────────┼──────────────────────────┐
         ▼                      ▼                          ▼
   reports.html/figures    api.app (FastAPI) ◄──── frontend (React/TS)
                           review.store (SQLite: verdicts, sessions, studies)
```

## Package layout (`surgos/src/surgos`)

| Module | Responsibility |
|---|---|
| `embodiments.py` | 44-D layouts for every upstream embodiment + the synthetic one; drift-tested against upstream |
| `io/video.py` | decode (mp4/npy/npz/frame dirs) with sha256-keyed cache; H.264 writer; GT/pred alignment; side-by-side split |
| `io/actions.py` | `ActionSequence`, normalisation statistics (upstream `stats_cosmos*.json`), chunk-aware translation extraction, validation |
| `io/bundle.py` | prediction-bundle schema, loader/validator, importers for upstream inference & quant-eval videos |
| `io/cosmos_json.py` | import upstream quant-eval results JSON as a read-only run |
| `segmentation/` | `MaskSet` with provenance; file loader; Medical-SAM3 adapter; synthetic-only heuristic segmenter |
| `metrics/fidelity.py` | FDS, SSIM, PSNR, horizon/trend analysis |
| `metrics/tools.py` | GATC, TCD (upstream definitions, parity-tested) |
| `metrics/tracking.py` | observations, tracking, track matching, drift, presence, smoothness |
| `metrics/arc.py` | ARC: response map, identifiability gate, scores, lag, bootstrap |
| `counterfactual.py` | perturbation specs, validity, application, sensitivity analysis, verdicts, dose-response |
| `failures/` | heuristic detectors, consolidation, label-based evaluation |
| `stats/` | cluster bootstrap (BCa), paired comparison, Holm, ICC, composition, compatibility checks |
| `experiment/` | config schema (pydantic), runner, aggregation, provenance |
| `baseline/` | upstream metric extraction/execution; baseline-vs-SurgOS comparison |
| `review/` | SQLite store, agreement statistics, reviewer-study design and analysis |
| `reports/` | matplotlib figures (PNG+PDF), self-contained HTML report |
| `adapters/cosmos.py` | preflight, upstream command construction, GPU counterfactual runner |
| `synthetic/` | renderer, synthetic models, failure injection, benchmark builder |
| `api/app.py` | FastAPI backend (serves the built frontend too) |
| `cli.py` | `surgos` command-line interface |

## Data flow and contracts

1. **Bundle** (one model/checkpoint): `bundle.json` + videos (+ actions, masks, labels,
   counterfactuals). The `synthetic` flag is mandatory and propagates to every result and UI view.
2. **Run** = config × bundles → run directory:
   `manifest.json` (config/metric-config hashes, environment, sha256 of every input file, timings,
   status, per-model signatures), `config.json`, `results/samples.jsonl`, `results/details/<model>/<sample>.json`,
   `results/counterfactual.json`, `results/summary.json`, `results/results.csv`, optional
   `results/baseline_comparison.json`, `reports/report.html`, `reports/figures/*.{png,pdf}`.
3. **Workspace** (`--workspace`, default `./workspace`): `surgos.db`, `runs/`, `benchmarks/`, `.cache/`.

Per-sample evaluation is a pure function of (bundle, sample, config), so samples run in parallel
(`workers > 1`, process pool) and results are reproducible. Exact reproducibility of the scalars has been
tested (`tests/test_experiment.py::test_reproducible_scalars`).

## Extending SurgOS

* **New model**: produce a bundle (write videos + `bundle.json`, or use an importer). No code changes.
* **New embodiment**: add an `EmbodimentSpec` in `embodiments.py` mirroring its upstream registry
  entry; the drift test will fail until the layouts match.
* **New metric**: implement a pure function on (gt, pred, masks, actions) returning a dict with
  `available`/`reason`; call it from `experiment/runner.evaluate_sample`; add its scalar to
  `SCALAR_SPECS` with direction and origin.
* **New detector**: return `Detection` objects with evidence and params from a function in
  `failures/detectors.py`; add it to `run_detectors` and to `CATEGORIES`.
* **New segmentation model**: implement `segment(video) -> MaskSet` with an honest `source` and
  `validated` flag; wire it in `experiment/runner.resolve_masks`.
* **New world model with live inference**: implement an engine exposing
  `step_inference(img_array, action, guidance, seed, num_latent_conditional_frames)` and pass it as
  `engine_factory` to `CosmosCounterfactualRunner` (or write an analogous runner).

## Web application

FastAPI (`surgos serve`) exposes read-only result endpoints, frame/heatmap PNG rendering from the
bundles, review/annotation endpoints, job endpoints (demo, runs, baseline) and serves the built
React app. The frontend (Vite, React 19, TypeScript, no chart library) renders only values returned by
the API; unavailable measurements are displayed with their reasons.
