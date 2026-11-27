# Contributing to SurgOS

1. `./scripts/setup.sh` (Python venv, package, UI build).
2. Before opening a pull request:
   ```bash
   .venv/bin/ruff check src tests && .venv/bin/ruff format --check src tests
   .venv/bin/python -m pytest
   .venv/bin/surgos reproduce          # must still pass; if a change legitimately alters results,
                                       # regenerate src/surgos/reproduce reference and explain why
   (cd frontend && npm run typecheck && npm run build)
   ```
3. Scientific standards for contributions:
   * New metrics: document equation, assumptions and limitations in `docs/METRICS.md`; tag the origin
     (`upstream` / `established` / `surgos`); return `available: false` with a reason instead of imputing.
   * Never present synthetic results as model results; keep the `synthetic` flag flowing to outputs.
   * Statistical summaries must treat the episode as the unit of analysis.
   * Do not modify files in `src/surgos/_vendor/` (byte-identical NVIDIA copies, checksum-tested).
4. New embodiments must mirror NVIDIA's `EMBODIMENT_REGISTRY`; the drift test enforces it.
