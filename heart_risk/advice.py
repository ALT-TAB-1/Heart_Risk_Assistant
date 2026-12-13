"""Deterministic lifestyle guidance selected from confirmed patient inputs."""

from __future__ import annotations

from typing import Any

DISCLAIMER = "Educational prototype only; not a diagnosis. Please ask your doctor."


def advice_for(values: dict[str, Any]) -> dict[str, list[str] | str]:
    foods = ["Favor vegetables, fruit, pulses, whole grains, nuts, and fish."]
    activity = [
        "The knowledge base describes about 150 minutes of moderate activity weekly "
        "and two strength sessions for adults; start gently and ask a doctor if you have symptoms."
    ]
    lifestyle = []
    matched_rules = []

    systolic = values.get("sysBP", values.get("systolic_bp"))
    diastolic = values.get("diaBP", values.get("diastolic_bp"))
    systolic_flag = isinstance(systolic, (int, float)) and not isinstance(systolic, bool) and systolic >= 130
    diastolic_flag = isinstance(diastolic, (int, float)) and not isinstance(diastolic, bool) and diastolic >= 80
    if systolic_flag or diastolic_flag:
        foods.append("Because this reading meets the prototype's BP reference rule, cut back on salt and processed food.")
        lifestyle.append("Discuss repeated high readings with a doctor; this prototype cannot diagnose hypertension.")
        matched_rules.append("bp_reference_130_80")

    glucose = values.get("glucose", values.get("fasting_glucose"))
    if isinstance(glucose, (int, float)) and not isinstance(glucose, bool) and glucose > 120:
        foods.append("Choose water instead of sugary drinks and favor minimally processed foods.")
        lifestyle.append("Ask a doctor whether follow-up blood-sugar testing is appropriate.")
        matched_rules.append("glucose_reference_over_120")

    smoker = values.get("currentSmoker", values.get("smoker"))
    cigarettes = values.get("cigsPerDay", values.get("cigarettes_per_day"))
    if smoker is True or smoker == 1 or (
        isinstance(cigarettes, (int, float)) and not isinstance(cigarettes, bool) and cigarettes > 0
    ):
        lifestyle.append("If you smoke, ask a healthcare professional about a quit plan and support.")
        matched_rules.append("smoking")

    foods.append("Limit sugary drinks, deep-fried food, and processed meat.")
    if not lifestyle:
        lifestyle.append("Keep routine check-ups and discuss these values with a healthcare professional.")
    return {
        "foods": foods,
        "activity": activity,
        "lifestyle": lifestyle,
        "matched_rules": matched_rules,
        "disclaimer": DISCLAIMER,
    }
