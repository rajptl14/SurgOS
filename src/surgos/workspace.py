"""Workspace layout shared by the CLI and the API server.

<workspace>/surgos.db        run registry + reviewer annotations (SQLite)
<workspace>/runs/            run directories
<workspace>/benchmarks/      generated synthetic benchmarks
<workspace>/imports/         bundles imported from upstream outputs
<workspace>/.cache/          decoded-video cache
"""

from __future__ import annotations

import os
from pathlib import Path

from surgos.review.store import Store


class Workspace:
    def __init__(self, root: str | Path | None = None):
        self.root = Path(root or os.environ.get("SURGOS_WORKSPACE", "workspace")).resolve()
        for d in ("runs", "benchmarks", "imports", ".cache"):
            (self.root / d).mkdir(parents=True, exist_ok=True)
        self.store = Store(self.root / "surgos.db")

    @property
    def runs_dir(self) -> Path:
        return self.root / "runs"

    @property
    def cache_dir(self) -> Path:
        return self.root / ".cache"

    def sync(self) -> int:
        """Register run directories present on disk but missing from the registry."""
        known = {r["run_id"] for r in self.store.runs()}
        n = 0
        for d in sorted(self.runs_dir.iterdir()):
            if (d / "manifest.json").exists() and d.name not in known:
                try:
                    self.store.register_run(d)
                    n += 1
                except Exception:
                    pass
        return n
