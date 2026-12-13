"""Framingham-style risk estimation and input validation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = (
    "age",
    "male",
    "currentSmoker",
    "cigsPerDay",
    "BPMeds",
    "prevalentHyp",
    "diabetes",
    "totChol",
    "sysBP",
    "diaBP",
    "BMI",
    "heartRate",
    "glucose",
)

FEATURE_LABELS = {
    "age": "Age",
    "male": "Sex (male)",
    "currentSmoker": "Current smoker",
    "cigsPerDay": "Cigarettes per day",
    "BPMeds": "Blood pressure medication",
    "prevalentHyp": "Reported hypertension",
    "diabetes": "Diabetes",
    "totChol": "Total cholesterol",
    "sysBP": "Systolic blood pressure",
    "diaBP": "Diastolic blood pressure",
    "BMI": "BMI",
    "heartRate": "Heart rate",
    "glucose": "Glucose",
}

RANGES = {
    "age": (18, 100),
    "male": (0, 1),
    "currentSmoker": (0, 1),
    "cigsPerDay": (0, 100),
    "BPMeds": (0, 1),
    "prevalentHyp": (0, 1),
    "diabetes": (0, 1),
    "totChol": (80, 600),
    "sysBP": (70, 260),
    "diaBP": (40, 160),
    "BMI": (10, 80),
    "heartRate": (30, 250),
    "glucose": (30, 600),
}

BINARY_FEATURES = {"male", "currentSmoker", "BPMeds", "prevalentHyp", "diabetes"}
RISK_BAND_RECALL_TARGETS = {"moderate": 0.90, "high": 0.80}


def threshold_for_recall(
    y_true: Any, probabilities: Any, target_recall: float
) -> float:
    """Choose the highest probability threshold that meets a recall target."""
    truth = np.asarray(y_true)
    scores = np.asarray(probabilities, dtype=float)
    if truth.ndim != 1 or scores.ndim != 1 or truth.shape != scores.shape:
        raise ValueError("Labels and probabilities must be same-length one-dimensional arrays")
    if len(truth) == 0 or set(np.unique(truth)) != {0, 1}:
        raise ValueError("Threshold selection requires both binary classes")
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Probabilities must be finite values between 0 and 1")
    if not 0 < target_recall <= 1:
        raise ValueError("Target recall must be greater than 0 and at most 1")

    _, recalls, thresholds = precision_recall_curve(truth, scores)
    eligible = np.flatnonzero(recalls[:-1] >= target_recall)
    if not len(eligible):
        raise ValueError(f"No probability threshold meets recall target {target_recall:.3f}")
    return float(np.max(thresholds[eligible]))


def risk_band_thresholds(y_true: Any, probabilities: Any) -> dict[str, float]:
    """Derive ordered Low/Moderate/High boundaries from calibrated OOF scores."""
    thresholds = {
        band: threshold_for_recall(y_true, probabilities, target)
        for band, target in RISK_BAND_RECALL_TARGETS.items()
    }
    if thresholds["moderate"] > thresholds["high"]:
        raise ValueError("Derived risk band thresholds are not ordered")
    return thresholds


def validate_features(values: dict[str, Any]) -> dict[str, float | None]:
    """Validate model inputs while preserving missing values for imputation."""
    missing = set(FEATURES) - values.keys()
    extra = values.keys() - set(FEATURES)
    if missing or extra:
        raise ValueError(f"Expected model fields; missing={sorted(missing)}, extra={sorted(extra)}")

    validated: dict[str, float | None] = {}
    for field in FEATURES:
        value = values[field]
        if value is None or value == "":
            validated[field] = None
            continue
        if isinstance(value, bool):
            number = float(value)
        else:
            try:
                number = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{field} must be a number or null") from exc
        low, high = RANGES[field]
        if not np.isfinite(number) or not low <= number <= high:
            raise ValueError(f"{field} must be between {low} and {high}")
        if field in BINARY_FEATURES and number not in (0, 1):
            raise ValueError(f"{field} must be 0 or 1")
        validated[field] = number

    if all(value is None for value in validated.values()):
        raise ValueError("At least one model input is required")
    return validated


def make_model() -> Pipeline:
    """Create the class-weighted logistic model used by the Framingham workflow."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=3000,
                    random_state=42,
                ),
            ),
        ]
    )


def make_calibrated_model() -> CalibratedClassifierCV:
    return CalibratedClassifierCV(estimator=make_model(), method="sigmoid", cv=5)


def predict_probability(model: Any, values: dict[str, Any]) -> float:
    cleaned = validate_features(values)
    row = pd.DataFrame([[cleaned[field] for field in FEATURES]], columns=FEATURES)
    return float(model.predict_proba(row)[0, 1])


def feature_contributions(model: Pipeline, values: dict[str, Any]) -> pd.Series:
    """Return coefficient-weighted standardized inputs, not causal explanations."""
    cleaned = validate_features(values)
    row = pd.DataFrame([[cleaned[field] for field in FEATURES]], columns=FEATURES)
    imputer = model.named_steps["imputer"]
    imputed = imputer.transform(row)
    scaled = model.named_steps["scaler"].transform(imputed)
    coefficients = model.named_steps["classifier"].coef_[0]
    contribution_values = scaled[0] * coefficients
    labels = list(imputer.get_feature_names_out(FEATURES))
    return pd.Series(contribution_values, index=labels).sort_values()
