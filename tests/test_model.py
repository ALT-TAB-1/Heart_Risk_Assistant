import numpy as np
import pandas as pd
import pytest

from heart_risk.model import FEATURES, make_calibrated_model, predict_probability, validate_features


def sample_features():
    return {
        "age": 52,
        "male": 1,
        "currentSmoker": 0,
        "cigsPerDay": 0,
        "BPMeds": 0,
        "prevalentHyp": 0,
        "diabetes": 0,
        "totChol": 210,
        "sysBP": 122,
        "diaBP": 78,
        "BMI": 25.5,
        "heartRate": 72,
        "glucose": 88,
    }


def test_validate_features_accepts_missing_and_rejects_impossible_values():
    values = sample_features()
    values["glucose"] = None
    assert validate_features(values)["glucose"] is None

    values["age"] = 150
    with pytest.raises(ValueError, match="age"):
        validate_features(values)

    values["age"] = 52
    values["male"] = 2
    with pytest.raises(ValueError, match="male"):
        validate_features(values)


def test_calibrated_model_predicts_a_probability_for_patient_inputs():
    rng = np.random.default_rng(42)
    frame = pd.DataFrame(rng.normal(size=(120, len(FEATURES))), columns=FEATURES)
    frame["age"] = rng.integers(30, 80, size=len(frame))
    y = (frame["age"] + frame["sysBP"] * 0.2 > 65).astype(int)
    model = make_calibrated_model().fit(frame, y)

    probability = predict_probability(model, sample_features())
    assert 0.0 <= probability <= 1.0
