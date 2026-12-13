"""Prototype-only probability bands; they are not clinical thresholds."""


def risk_level(probability: float) -> str:
    if not 0 <= probability <= 1:
        raise ValueError("Risk probability must be between 0 and 1")
    if probability < 0.10:
        return "Low"
    if probability < 0.20:
        return "Moderate"
    return "High"
