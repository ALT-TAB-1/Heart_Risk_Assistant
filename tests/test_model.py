import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from heart_risk.model import (
    FEATURES,
    make_calibrated_model,
    predict_probability,
    threshold_for_recall,
    validate_features,
)
from heart_risk.workflow import load_model_bundle


ROOT = Path(__file__).resolve().parents[1]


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


def test_recall_threshold_is_highest_cutoff_meeting_target():
    labels = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.2, 0.3, 0.4])

    threshold = threshold_for_recall(labels, probabilities, 0.5)

    assert threshold == 0.4
    assert np.mean(probabilities[labels == 1] >= threshold) >= 0.5


def test_nested_cross_validation_meets_minimum_recall_target():
    metrics = json.loads((ROOT / "ml" / "framingham_metrics.json").read_text(encoding="utf-8"))
    target = metrics["threshold_selection"]["minimum_recall_target"]

    assert target == 0.70
    assert metrics["cv"]["pooled"]["recall"] >= target
    assert metrics["cv"]["recall"] >= target
    assert min(fold["recall"] for fold in metrics["cv"]["folds"]) >= target

    bundle = load_model_bundle()
    assert bundle["risk_thresholds"] == metrics["threshold_selection"]["final_risk_band_thresholds"]
