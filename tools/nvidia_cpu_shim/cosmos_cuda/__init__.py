"""Placeholder for NVIDIA's CUDA extra (see ../README.md). Provides only the version string."""

import re
from pathlib import Path

_about = Path(__import__("os").environ.get("SURGOS_UPSTREAM_REPO", ".")) / "cosmos_predict2" / "__about__.py"
__version__ = re.search(r'__version__\s*=\s*["\']([^"\']+)', _about.read_text()).group(1)
