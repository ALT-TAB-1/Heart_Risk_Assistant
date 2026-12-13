import pytest

from heart_risk.risk import risk_level


THRESHOLDS = {"moderate": 0.08, "high": 0.14}


@pytest.mark.parametrize(
    ("probability", "expected"),
    [
        (0.0, "Low"),
        (0.0799, "Low"),
        (0.08, "Moderate"),
        (0.1399, "Moderate"),
        (0.14, "High"),
        (1.0, "High"),
    ],
)
def test_prototype_score_bands(probability, expected):
    assert risk_level(probability, THRESHOLDS) == expected


@pytest.mark.parametrize("probability", [-0.01, 1.01])
def test_score_bands_reject_invalid_probabilities(probability):
    with pytest.raises(ValueError):
        risk_level(probability, THRESHOLDS)


def test_score_bands_reject_unordered_thresholds():
    with pytest.raises(ValueError, match="thresholds"):
        risk_level(0.5, {"moderate": 0.2, "high": 0.1})
