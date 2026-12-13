import pytest

from heart_risk.patient_form import (
    build_manual_features,
    calculate_bmi,
    convert_to_mg_dl,
    required_fields_valid,
)


def test_required_fields_gate_calculation_without_defaulting_systolic_pressure():
    assert not required_fields_valid(45, "female", None)
    assert not required_fields_valid(17, "female", 120)
    assert not required_fields_valid(45, "Choose one", 120)
    assert required_fields_valid(45, "female", 120)


def test_unit_conversion_and_bmi_calculation():
    assert convert_to_mg_dl(5.2, "cholesterol", "mmol/L") == pytest.approx(201.084)
    assert convert_to_mg_dl(5.0, "glucose", "mmol/L") == pytest.approx(90.09)
    assert convert_to_mg_dl(190, "cholesterol", "mg/dL") == 190.0
    assert calculate_bmi(170, 70) == pytest.approx(24.2214532872)
    assert calculate_bmi(170, None) is None


def test_manual_inputs_preserve_missing_values_and_validate_ranges():
    values, warnings = build_manual_features(
        age=45,
        sex="female",
        smoker="No",
        cigarettes_per_day=None,
        bp_meds="Not sure",
        hypertension="No",
        diabetes="Not sure",
        systolic_bp=230,
        diastolic_bp=None,
        total_cholesterol=None,
        fasting_glucose=None,
        height_cm=170,
        weight_kg=70,
        heart_rate=None,
    )
    assert values["sysBP"] == 230
    assert values["diaBP"] is None
    assert values["totChol"] is None
    assert values["BMI"] == pytest.approx(24.2214532872)
    assert values["currentSmoker"] == 0
    assert any("double-check" in warning for warning in warnings)

    with pytest.raises(ValueError, match="valid age, sex, and systolic"):
        build_manual_features(
            age=45,
            sex="female",
            smoker="No",
            cigarettes_per_day=None,
            bp_meds="No",
            hypertension="No",
            diabetes="No",
            systolic_bp=261,
            diastolic_bp=None,
            total_cholesterol=None,
            fasting_glucose=None,
            height_cm=None,
            weight_kg=None,
            heart_rate=None,
        )


def test_current_smoker_requires_a_cigarettes_per_day_value():
    with pytest.raises(ValueError, match="cigarettes per day"):
        build_manual_features(
            age=45,
            sex="female",
            smoker="Yes",
            cigarettes_per_day=None,
            bp_meds="No",
            hypertension="No",
            diabetes="No",
            systolic_bp=120,
            diastolic_bp=None,
            total_cholesterol=None,
            fasting_glucose=None,
            height_cm=None,
            weight_kg=None,
            heart_rate=None,
        )
