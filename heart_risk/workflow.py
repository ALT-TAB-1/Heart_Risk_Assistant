"""Map user-confirmed report values into the trained model and score them."""

from __future__ import annotations

from typing import Any

import joblib
from pathlib import Path

from heart_risk.model import FEATURE_LABELS, FEATURES, feature_contributions, predict_probability, validate_features
from heart_risk.risk import risk_level


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "ml" / "framingham_model.joblib"


def load_model_bundle(path: str | Path = MODEL_PATH) -> dict[str, Any]:
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or not {
        "model",
        "explainer",
        "features",
        "risk_thresholds",
    } <= bundle.keys():
        raise ValueError(f"{path} does not contain a valid Framingham model bundle")
    if bundle["features"] != list(FEATURES):
        raise ValueError(f"{path} uses an unexpected model feature schema")
    thresholds = bundle["risk_thresholds"]
    if (
        not isinstance(thresholds, dict)
        or not {"moderate", "high"} <= thresholds.keys()
        or not 0 <= thresholds["moderate"] <= thresholds["high"] <= 1
    ):
        raise ValueError(f"{path} does not contain valid risk band thresholds")
    return bundle


def extraction_to_features(
    values: dict[str, Any], profile: dict[str, Any]
) -> dict[str, Any]:
    age = values.get("age")
    if age is None:
        age = profile.get("age")
    sex = values.get("sex")
    if sex is None:
        sex = profile.get("sex")
    male = 1 if sex == "male" else 0 if sex == "female" else None
    smoker = values.get("smoker")
    cigarettes = values.get("cigarettes_per_day")
    bp_meds = values.get("bp_meds")
    hypertension = values.get("reported_hypertension")
    diabetes = values.get("diabetes")
    return {
        "age": age,
        "male": male,
        "currentSmoker": int(smoker) if smoker is not None else None,
        "cigsPerDay": cigarettes,
        "BPMeds": int(bp_meds) if bp_meds is not None else None,
        "prevalentHyp": int(hypertension) if hypertension is not None else None,
        "diabetes": int(diabetes) if diabetes is not None else None,
        "totChol": values.get("total_cholesterol"),
        "sysBP": values.get("systolic_bp"),
        "diaBP": values.get("diastolic_bp"),
        "BMI": values.get("bmi"),
        "heartRate": values.get("heart_rate"),
        "glucose": values.get("fasting_glucose"),
    }


def assess(values: dict[str, Any], bundle: dict[str, Any]) -> dict[str, Any]:
    cleaned = validate_features(values)
    probability = predict_probability(bundle["model"], cleaned)
    contributions = feature_contributions(bundle["explainer"], cleaned)
    positive = contributions[contributions > 0].sort_values(ascending=False)
    negative = contributions[contributions < 0].sort_values()
    up = [FEATURE_LABELS.get(name, name) for name in positive.index[:3] if not name.startswith("missingindicator_")]
    down = [FEATURE_LABELS.get(name, name) for name in negative.index[:3] if not name.startswith("missingindicator_")]
    contributions.index = [
        FEATURE_LABELS.get(name, name.replace("missingindicator_", "Missing: "))
        for name in contributions.index
    ]
    return {
        "p": probability,
        "level": risk_level(probability, bundle["risk_thresholds"]),
        "s": contributions,
        "up": up,
        "down": down,
        "inputs": cleaned,
    }
