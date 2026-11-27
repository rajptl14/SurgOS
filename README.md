# SurgOS

**An open-source grading system for AI surgical simulators, built on NVIDIA Cosmos-H-Surgical-Simulator.**

![License](https://img.shields.io/badge/license-Apache--2.0-blue) ![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![Tests](https://img.shields.io/badge/tests-131%20passing-brightgreen) ![Data](https://img.shields.io/badge/evaluated%20on-real%20surgical%20data-green)

![SurgOS viewer on real cholecystectomy video](docs/images/viewer.png)

## What is this?

[NVIDIA Cosmos-H-Surgical-Simulator](https://github.com/NVIDIA-Medtech/Cosmos-H-Surgical-Simulator) is an AI
that predicts what a surgery video will look like next, given what the robot arms are about to do. NVIDIA
ships a script that grades those predictions with a few average scores.

**SurgOS is a better way to grade them.** It produces exactly the same scores as NVIDIA's script, and adds:

- **Trustworthy comparisons:** tells you whether one model version is really better than another, or
  whether the difference is just luck.
- **Failure detection:** marks the exact frames where a prediction breaks (freezes, sudden quality drops,
  drifting off) instead of one score per video.
- **Robot-action checks:** validates the 44-number robot commands and lines them up with the video.
- **A web interface:** watch real and predicted video side by side, jump to flagged problems, review them.
- **Reproducibility:** one command re-runs everything on real data and checks you get the same numbers.

SurgOS does not change, retrain or improve NVIDIA's AI. It is the test bench for it.

## Proof, on real surgical data

All results use **real surgery recordings** from NVIDIA's public Open-H dataset (robotic cholecystectomy,
CC BY 4.0), prepared with **NVIDIA's own data pipeline**: one segment from each of **13 different recorded
surgeries**, 26 clips, 1,898 real video frames with the recorded robot commands
([episode list](configs/openh_episodes.txt)).

**1. Same scores as NVIDIA, exactly.** SurgOS and NVIDIA's own code were run side by side on every clip:
52 / 52 identical, difference 0.0.

**2. Finds real differences with half the data, without false alarms.** Each grading method was asked
"is model B better than model A?" on every possible subset of the surgeries, and again on shuffled data
where there is no real difference (FDS score shown; SSIM and PSNR give the same picture):

| Grading method | Finds the real difference with 6 surgeries | ...with all 13 | Wrongly declares a winner when there is none |
|---|:-:|:-:|:-:|
| NVIDIA: rank by average score (what its report prints) | 100% | 100% | **100%** |
| NVIDIA: confidence intervals | **29%** | 100% | 1-9% |
| **SurgOS: paired comparison** | **100%** | 100% | **3-6%** |

NVIDIA's ranking always names a winner, so a lucky result looks the same as a real one. NVIDIA's confidence
intervals need all 13 surgeries to reliably see a difference that SurgOS finds with 6, while SurgOS keeps
false alarms near the standard 5%. NVIDIA's code was run unmodified for this comparison.

**3. Shows where predictions break.** NVIDIA reports one score per clip. SurgOS scores every frame and flagged
118 specific failure moments, for example a "frozen video" warning on 18 of the 26 clips of the predictor that
just repeats the last frame, and a "drifting off" warning on all 26 clips of the motion-extrapolation predictor.

The two predictors evaluated here are simple classical baselines (repeat the last frame; continue the current
motion), used because running NVIDIA's AI requires an NVIDIA GPU. The simpler one wins clearly (FDS 0.186 vs
0.242, paired difference -0.067 [-0.096, -0.046] across 13 surgeries). Cosmos predictions plug into exactly
the same evaluation, see [Evaluate Cosmos](#evaluate-cosmos-needs-an-nvidia-gpu).

## Quick start

Works on a normal laptop (CPU only). Needs Python 3.10+ (plus Python 3.12 for NVIDIA's data loader), Node 18+,
and about 3 GB of disk space.

```bash
git clone https://github.com/rajptl14/surgos.git
cd surgos
./scripts/setup.sh              # install SurgOS and build the web interface
./scripts/run_openh_eval.sh     # download real surgery data from NVIDIA (~0.8 GB) and evaluate it
.venv/bin/surgos reproduce      # check your numbers match the published ones
.venv/bin/surgos serve          # open http://127.0.0.1:8765
```

`run_openh_eval.sh` downloads one episode from each of 14 surgeries in NVIDIA's public dataset, runs NVIDIA's
own data loader on your CPU (through a small documented compatibility shim, no NVIDIA code is modified),
evaluates, and writes an HTML report. It takes about 10 minutes.

## The interface

| Research overview | Action analysis (the real robot commands) |
|---|---|
| ![Overview](docs/images/overview.png) | ![Action analysis](docs/images/actions.png) |
| **Benchmark explorer** | **Failure review** |
| ![Benchmark](docs/images/benchmark.png) | ![Review](docs/images/review.png) |

## NVIDIA's grading vs SurgOS

| | NVIDIA script | SurgOS |
|---|:-:|:-:|
| Quality scores (FDS, SSIM, GATC, TCD) | ✓ | ✓ identical |
| Tells you if a difference between models is real | | ✓ |
| Frame-by-frame scores with uncertainty | 3 rough chunks | ✓ every frame |
| Flags and names failures (10 types) | | ✓ |
| Checks robot commands against the video | | ✓ |
| Tests whether instruments move as commanded* | | ✓ |
| Tests how predictions change when commands change* | | ✓ |
| Web interface and expert review of flagged problems | | ✓ |
| Records exact data, settings and versions for every run | partial | ✓ |
| Speed per clip (real video, CPU) | **1.7 s** | 2.2 s |

\* Needs instrument outlines (NVIDIA's segmentation model is not public) or a GPU-generated Cosmos run. On the
public data these are shown as "unavailable" rather than guessed.

## Evaluate Cosmos (needs an NVIDIA GPU)

```bash
surgos cosmos-preflight --repo /path/to/Cosmos-H-Surgical-Simulator --embodiment cmr_versius \
    --ckpt model_ema_bf16.safetensors --dataset data/open-h/Surgical/cmr_surgical/cholecystectomy
python -m surgos.adapters.cosmos --job configs/cosmos_counterfactual_job.example.json
surgos run configs/cosmos_eval.example.yaml
```

Results from NVIDIA's own scripts can also be imported (`surgos import-upstream-inference`,
`surgos import-upstream-json`). Any other video world model works through the simple folder format in
[docs/BUNDLE_FORMAT.md](docs/BUNDLE_FORMAT.md).

## What is and isn't proven

| | |
|---|---|
| Same scores as NVIDIA on real video | ✅ proven (52/52 identical) |
| More reliable model comparisons on real data | ✅ measured (table above; 13 surgeries, 2 baseline predictors) |
| Results reproducible by anyone | ✅ `surgos reproduce`; full pipeline re-run from scratch gives identical numbers |
| All metric code correct | ✅ 131 automated tests, including tests against known answers |
| Grading NVIDIA's actual AI | ⏳ needs an NVIDIA GPU; the adapter is ready |
| Instrument-based metrics on public data | ⏳ needs instrument outlines (NVIDIA's model is not public) |
| Saves human reviewers time | ⏳ not yet measured; study protocol in [docs](docs/REVIEWER_STUDY_PROTOCOL.md) |

## Documentation

- [How every metric is calculated](docs/METRICS.md)
- [Methods (research write-up)](docs/METHODS.md)
- [Full comparison with NVIDIA's workflow](docs/BASELINE_COMPARISON.md)
- [What is validated, and what still needs a GPU](docs/VALIDATION_STATUS.md)
- [How the code is organised](docs/ARCHITECTURE.md)
- [Running publishable experiments](docs/EXPERIMENTAL_PROTOCOL.md)
- [What is NVIDIA's work and what is SurgOS's](docs/ATTRIBUTION.md)

## Development

```bash
.venv/bin/python -m pytest      # 131 tests
.venv/bin/surgos selftest        # checks metric maths against data with known answers
cd frontend && npm run dev       # UI with live reload (API: surgos serve)
```

## Credits and license

Apache-2.0. Built on [NVIDIA Cosmos-H-Surgical-Simulator](https://github.com/NVIDIA-Medtech/Cosmos-H-Surgical-Simulator)
(Apache-2.0). FDS, GATC and TCD are NVIDIA's metrics; two NVIDIA files are included unmodified to prove SurgOS
matches them (see [NOTICE](NOTICE)). Surgical data: NVIDIA Open-H, CC BY 4.0, downloaded by the script and not
included here. Research software, not a medical device.
