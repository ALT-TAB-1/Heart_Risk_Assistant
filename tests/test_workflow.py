from heart_risk.model import FEATURES
from heart_risk.workflow import assess, extraction_to_features, load_model_bundle


def test_extraction_values_map_to_patient_provided_model_fields():
    values = {
        "age": None,
        "sex": None,
        "systolic_bp": 125,
        "diastolic_bp": 80,
        "total_cholesterol": 200,
        "hdl": None,
        "ldl": None,
        "fasting_glucose": 95,
        "smoker": False,
        "reported_hypertension": False,
        "cigarettes_per_day": 0,
        "bmi": 24,
        "heart_rate": 70,
        "bp_meds": False,
        "diabetes": False,
    }
    mapped = extraction_to_features(values, {"age": 50, "sex": "female"})
    assert set(mapped) == set(FEATURES)
    assert mapped["age"] == 50
    assert mapped["male"] == 0
    assert mapped["currentSmoker"] == 0
    assert mapped["prevalentHyp"] == 0
    assert mapped["sysBP"] == 125


def test_trained_calibrated_model_and_explanation_are_loadable():
    bundle = load_model_bundle()
    result = assess(
        {
            "age": 50,
            "male": 0,
            "currentSmoker": 0,
            "cigsPerDay": 0,
            "BPMeds": 0,
            "prevalentHyp": 0,
            "diabetes": 0,
            "totChol": 200,
            "sysBP": 120,
            "diaBP": 80,
            "BMI": 25,
            "heartRate": 70,
            "glucose": 90,
        },
        bundle,
    )
    assert 0 <= result["p"] <= 1
    assert result["level"] in {"Low", "Moderate", "High"}
    assert len(result["s"]) >= len(FEATURES)
