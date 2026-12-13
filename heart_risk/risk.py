"""Prototype-only probability bands; they are not clinical thresholds."""

import math
from collections.abc import Mapping


def risk_level(probability: float, thresholds: Mapping[str, float]) -> str:
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("Risk probability must be between 0 and 1")
    if not {"moderate", "high"} <= thresholds.keys():
        raise ValueError("Risk thresholds must include moderate and high boundaries")
    moderate = thresholds["moderate"]
    high = thresholds["high"]
    if not 0 <= moderate <= high <= 1:
        raise ValueError("Risk thresholds must satisfy 0 <= moderate <= high <= 1")
    if probability >= high:
        return "High"
    if probability >= moderate:
        return "Moderate"
    return "Low"
