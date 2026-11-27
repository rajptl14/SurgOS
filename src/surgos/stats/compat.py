"""Comparability checks between evaluation runs.

Direct comparison of two runs is only meaningful if they evaluated the same episodes, under the
same horizon, resolution, preprocessing, metric configuration and segmentation provenance.
:func:`check_compatibility` reports blocking issues (comparison refused unless forced, and then
labelled as such) and warnings (comparison allowed, caveat displayed).
"""

from __future__ import annotations


def _signature(run: dict) -> dict:
    return run.get("signature", {})


def check_compatibility(run_a: dict, run_b: dict, min_overlap: float = 0.8) -> dict:
    sa, sb = _signature(run_a), _signature(run_b)
    blocking, warnings = [], []
    if bool(run_a.get("synthetic")) != bool(run_b.get("synthetic")):
        blocking.append("one run is SYNTHETIC and the other is not")
    if sa.get("metric_config_hash") != sb.get("metric_config_hash"):
        blocking.append("metric configurations differ (thresholds/parameters); scores are not on the same scale")
    ea = set(sa.get("episode_keys", []))
    eb = set(sb.get("episode_keys", []))
    shared = ea & eb
    union = ea | eb
    overlap = len(shared) / len(union) if union else 0.0
    if not shared:
        blocking.append("no shared episodes: paired comparison impossible, unpaired comparison confounded by dataset composition")
    elif overlap < min_overlap:
        warnings.append(f"only {len(shared)}/{len(union)} episodes shared ({overlap:.0%}); compare on the shared subset only")
    for key, label in (("resolutions", "frame resolution"), ("preprocessing", "preprocessing")):
        if sa.get(key) != sb.get(key):
            blocking.append(f"{label} differs: {sa.get(key)} vs {sb.get(key)}")
    if sa.get("horizons") != sb.get("horizons"):
        warnings.append(
            f"prediction horizons differ ({sa.get('horizons')} vs {sb.get('horizons')}); horizon-aggregated scores restricted to the common horizon"
        )
    if sa.get("segmentation_sources") != sb.get("segmentation_sources"):
        warnings.append(
            f"segmentation provenance differs ({sa.get('segmentation_sources')} vs {sb.get('segmentation_sources')}); "
            "GATC/TCD/ARC/tracking comparisons may reflect segmentation, not model, differences"
        )
    if sa.get("seeds") != sb.get("seeds"):
        warnings.append(f"seed sets differ ({sa.get('seeds')} vs {sb.get('seeds')}); seeds are averaged within episode")
    da, db = set(sa.get("datasets", [])), set(sb.get("datasets", []))
    if da != db:
        warnings.append(f"dataset coverage differs: only-A {sorted(da - db)}, only-B {sorted(db - da)}")
    return {
        "compatible": not blocking,
        "blocking": blocking,
        "warnings": warnings,
        "shared_episodes": sorted(shared),
        "episode_overlap": overlap,
    }
