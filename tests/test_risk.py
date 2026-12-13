import pytest

from heart_risk.risk import risk_level


@pytest.mark.parametrize(
    ("probability", "expected"),
    [(0.0, "Low"), (0.0999, "Low"), (0.10, "Moderate"), (0.1999, "Moderate"), (0.20, "High"), (1.0, "High")],
)
def test_prototype_score_bands(probability, expected):
    assert risk_level(probability) == expected


@pytest.mark.parametrize("probability", [-0.01, 1.01])
def test_score_bands_reject_invalid_probabilities(probability):
    with pytest.raises(ValueError):
        risk_level(probability)
