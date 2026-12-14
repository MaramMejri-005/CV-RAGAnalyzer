"""Global score: weighted average (must-have x2, nice-to-have x1)."""

WEIGHT = {"must": 2, "nice": 1}
POINTS = {"covered": 1.0, "partial": 0.5, "missing": 0.0}


def global_score(results: list[dict]) -> int:
    """Return the compatibility score on a 0-100 scale."""
    total = sum(WEIGHT.get(r["type"], 1) for r in results)
    if not total:
        return 0
    got = sum(WEIGHT.get(r["type"], 1) * POINTS[r["verdict"]] for r in results)
    return round(100 * got / total)
