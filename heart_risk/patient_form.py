"""Validation and conversions for patient-entered assessment values."""

from __future__ import annotations

import math
from typing import Any

from heart_risk.model import FEATURE_LABELS, validate_features

CHOLESTEROL_MGDL_PER_MMOLL = 38.67
GLUCOSE_MGDL_PER_MMOLL = 18.018
SEX_OPTIONS = {"female", "male", "other", "prefer_not_to_say"}
YES_NO_OPTIONS = {"Yes", "No", "Not sure"}
UNLIKELY_ENTRY_RANGES = {
    "sysBP": (85, 220),
    "diaBP": (45, 130),
    "totChol": (100, 400),
    "glucose": (50, 350),
    "BMI": (14, 60),
    "heartRate": (40, 180),
}


def convert_to_mg_dl(
    value: float | None, analyte: str, unit: str
) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not math.isfinite(float(value)):
        raise ValueError(f"{analyte} must be a finite number")
    if unit == "mg/dL":
        return float(value)
    if unit != "mmol/L":
        raise ValueError("Choose mg/dL or mmol/L")
    factors = {
        "cholesterol": CHOLESTEROL_MGDL_PER_MMOLL,
        "glucose": GLUCOSE_MGDL_PER_MMOLL,
    }
    if analyte not in factors:
        raise ValueError("Unit conversion is supported only for cholesterol and glucose")
    return float(value) * factors[analyte]


def calculate_bmi(height_cm: float | None, weight_kg: float | None) -> float | None:
    if height_cm is not None and (
        not math.isfinite(float(height_cm)) or not 100 <= height_cm <= 250
    ):
        raise ValueError("Height must be between 100 and 250 cm")
    if weight_kg is not None and (
        not math.isfinite(float(weight_kg)) or not 20 <= weight_kg <= 300
    ):
        raise ValueError("Weight must be between 20 and 300 kg")
    if height_cm is None or weight_kg is None:
        return None
    return float(weight_kg) / (float(height_cm) / 100) ** 2


def required_fields_valid(age: Any, sex: Any, systolic_bp: Any) -> bool:
    try:
        age_value = float(age)
        systolic_value = float(systolic_bp)
    except (TypeError, ValueError):
        return False
    return (
        math.isfinite(age_value)
        and age_value.is_integer()
        and 18 <= age_value <= 100
        and sex in SEX_OPTIONS
        and math.isfinite(systolic_value)
        and 70 <= systolic_value <= 260
    )


def build_manual_features(
    *,
    age: Any,
    sex: Any,
    smoker: str,
    cigarettes_per_day: Any,
    bp_meds: str,
    hypertension: str,
    diabetes: str,
    systolic_bp: Any,
    diastolic_bp: Any,
    total_cholesterol: float | None,
    fasting_glucose: float | None,
    height_cm: float | None,
    weight_kg: float | None,
    heart_rate: float | None,
    reported_bmi: float | None = None,
) -> tuple[dict[str, float | None], list[str]]:
    if not required_fields_valid(age, sex, systolic_bp):
        raise ValueError("Enter a valid age, sex, and systolic blood pressure to continue")
    for label, answer in (
        ("Current smoker", smoker),
        ("Blood pressure medication", bp_meds),
        ("High blood pressure", hypertension),
        ("Diabetes", diabetes),
    ):
        if answer not in YES_NO_OPTIONS:
            raise ValueError(f"Choose Yes, No, or Not sure for {label.lower()}")

    if smoker == "Yes":
        try:
            cigarettes = float(cigarettes_per_day)
        except (TypeError, ValueError) as exc:
            raise ValueError("Enter cigarettes per day when you answer Yes to smoking") from exc
        if not math.isfinite(cigarettes) or not 1 <= cigarettes <= 100:
            raise ValueError("Cigarettes per day must be between 1 and 100")
    elif smoker == "No":
        cigarettes = 0.0
    else:
        cigarettes = None

    computed_bmi = calculate_bmi(height_cm, weight_kg)
    bmi = computed_bmi if computed_bmi is not None else reported_bmi
    features: dict[str, Any] = {
        "age": age,
        "male": 1 if sex == "male" else 0 if sex == "female" else None,
        "currentSmoker": {"Yes": 1, "No": 0, "Not sure": None}[smoker],
        "cigsPerDay": cigarettes,
        "BPMeds": {"Yes": 1, "No": 0, "Not sure": None}[bp_meds],
        "prevalentHyp": {"Yes": 1, "No": 0, "Not sure": None}[hypertension],
        "diabetes": {"Yes": 1, "No": 0, "Not sure": None}[diabetes],
        "totChol": total_cholesterol,
        "sysBP": systolic_bp,
        "diaBP": diastolic_bp,
        "BMI": bmi,
        "heartRate": heart_rate,
        "glucose": fasting_glucose,
    }
    cleaned = validate_features(features)
    warnings = []
    for field, (low, high) in UNLIKELY_ENTRY_RANGES.items():
        value = cleaned[field]
        if value is not None and not low <= value <= high:
            warnings.append(
                f"{FEATURE_LABELS[field]} is outside this form's usual entry range; "
                "double-check the value and units. This is an input check, not medical advice."
            )
    return cleaned, warnings
