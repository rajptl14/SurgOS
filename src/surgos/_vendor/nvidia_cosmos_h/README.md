# Vendored NVIDIA Cosmos-H-Surgical-Simulator files

Byte-identical copies of two files from
[NVIDIA-Medtech/Cosmos-H-Surgical-Simulator](https://github.com/NVIDIA-Medtech/Cosmos-H-Surgical-Simulator)
at commit `b87686732c9e88ef1ddb117add3d6e067e8b8b60`, licensed under Apache-2.0 (`LICENSE`).
Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. They are stored with a `.upstream` suffix so
they are never imported. SHA-256 checksums are in `UPSTREAM.json` and verified by the test suite.

* `quant_eval.py.upstream`: `scripts/cosmos_h_surgical_simulator_quant_eval.py`. SurgOS executes its
  pure-NumPy metric functions (FDS, GATC, TCD, `_ci95`, aggregation) unmodified, to prove numerical
  parity and to build the baseline arm of the comparison.
* `groot_configs.py.upstream`: `cosmos_predict2/_src/predict2/action/datasets/gr00t_dreams/groot_configs.py`.
  Parsed (never executed) to check that SurgOS's 44-D action layouts match NVIDIA's registry.

When SurgOS runs inside a checkout of the upstream repository, it prefers the live upstream files
and reports which copy was used.
