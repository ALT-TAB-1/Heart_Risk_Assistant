"""Streamlit login portal and role-gated dashboards."""

from __future__ import annotations

import io
import json
import math
import sqlite3
import wave
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from streamlit_geolocation import streamlit_geolocation

from heart_risk.advice import advice_for
from heart_risk.auth import (
    authenticate,
    current_user,
    register_hospital,
    register_patient,
    require_role,
)
from heart_risk.db import initialize_db
from heart_risk.documents import delete_upload, get_upload, store_upload
from heart_risk.extraction import FIELD_SPEC, ExtractionResult, extract_image, extract_pdf
from heart_risk.ollama_client import OllamaClient, OllamaError
from heart_risk.model import FEATURE_LABELS, FEATURES, RANGES
from heart_risk.patient_form import (
    build_manual_features,
    calculate_bmi,
    convert_to_mg_dl,
    required_fields_valid,
)
from heart_risk.reports import generate_hospital_report
from heart_risk.risk import risk_level
from heart_risk.services import (
    admin_overview,
    approve_hospital,
    consent_history_for_patient,
    create_hospital_correction_request,
    create_emergency_alert,
    hospital_alerts,
    hospital_correction_requests,
    hospital_patients,
    hospital_profile,
    hospital_summary,
    join_hospital,
    lookup_hospital_code,
    patient_documents,
    patient_history,
    patient_profile,
    pending_hospitals,
    respond_to_alert,
    save_assessment,
    save_hospital_assessment,
    update_patient_demographics,
    withdraw_consent,
    verify_hospital_record,
)
from heart_risk.workflow import assess, extraction_to_features, load_model_bundle
from ml.legacy.kb import answer

MAX_UPLOAD_BYTES = 15 * 1024 * 1024
PROJECT_ROOT = Path(__file__).resolve().parent.parent
METRICS_PATH = PROJECT_ROOT / "ml" / "framingham_metrics.json"
EXTRACTION_LABELS = {
    "age": "Age (years)",
    "sex": "Sex",
    "systolic_bp": "Systolic blood pressure (mmHg)",
    "diastolic_bp": "Diastolic blood pressure (mmHg)",
    "total_cholesterol": "Total cholesterol (mg/dL)",
    "hdl": "HDL (mg/dL)",
    "ldl": "LDL (mg/dL)",
    "fasting_glucose": "Fasting glucose (mg/dL)",
    "smoker": "Current smoker",
    "reported_hypertension": "Reported hypertension",
    "cigarettes_per_day": "Cigarettes per day",
    "bmi": "BMI (kg/m2)",
    "heart_rate": "Heart rate (bpm)",
    "bp_meds": "Blood pressure medication",
    "diabetes": "Diabetes",
}


@st.cache_resource
def _load_model() -> dict[str, Any]:
    return load_model_bundle()


@st.cache_data(ttl=20)
def _ollama_is_available(host: str, model: str) -> bool:
    return OllamaClient(host=host, model=model).available()


@st.cache_data
def _alarm_wav() -> bytes:
    sample_rate = 22050
    duration = 0.6
    frames = bytearray()
    for index in range(int(sample_rate * duration)):
        sample = int(8000 * math.sin(2 * math.pi * 880 * index / sample_rate))
        frames.extend(sample.to_bytes(2, byteorder="little", signed=True))
    output = io.BytesIO()
    with wave.open(output, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(sample_rate)
        audio.writeframes(bytes(frames))
    return output.getvalue()


def _banner() -> None:
    st.markdown(
        """<div style="background:#fff3cd;color:#513b00;padding:10px 16px;
        border-radius:8px;margin:0 0 16px;font-weight:600">
        Educational prototype, not a medical device. In an emergency call 112.
        </div>""",
        unsafe_allow_html=True,
    )


def render_app() -> None:
    st.set_page_config(page_title="Heart Risk Assistant", page_icon="🫀", layout="wide")
    initialize_db()
    _banner()
    st.title("Heart Risk Assistant")
    try:
        model_bundle = _load_model()
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"The Framingham model could not be loaded: {exc}")
        st.stop()

    client = OllamaClient()
    if not _ollama_is_available(client.host, client.model):
        st.info("AI assistant offline. Local extraction fallbacks and the rule-based assistant remain available.")

    session_user = st.session_state.get("auth_user")
    user = current_user(session_user["id"]) if session_user else None
    if session_user and user is None:
        st.session_state.pop("auth_user", None)
        st.session_state.pop("chat_history", None)
    if user is None:
        _render_portal()
        return

    st.sidebar.markdown(f"Signed in as **{user['name']}**")
    st.sidebar.caption(f"Role: {user['role'].title()}")
    if st.sidebar.button("Log out", width="stretch"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()

    if user["role"] == "patient":
        _render_patient_dashboard(require_role(user, "patient"), model_bundle)
    elif user["role"] == "hospital":
        _render_hospital_dashboard(require_role(user, "hospital"), model_bundle)
    elif user["role"] == "admin":
        _render_admin_dashboard(require_role(user, "admin"))
    else:
        st.error("This account has an unsupported role.")


def _render_portal() -> None:
    login_tab, signup_tab = st.tabs(["Log in", "Create account"])
    with login_tab:
        with st.form("login_form"):
            email = st.text_input("Email", key="login_email")
            password = st.text_input("Password", type="password", key="login_password")
            submitted = st.form_submit_button("Log in", type="primary")
        if submitted:
            user = authenticate(email, password)
            if user is None:
                st.error("Invalid email or password.")
            else:
                st.session_state["auth_user"] = user
                st.rerun()

    with signup_tab:
        role = st.selectbox("Account type", ["Patient", "Hospital staff"], key="signup_role")
        coordinates: tuple[float | None, float | None] = (None, None)
        if role == "Hospital staff" and st.checkbox("Optionally share browser location", key="hospital_share_location"):
            location = streamlit_geolocation()
            coordinates = (location.get("latitude"), location.get("longitude")) if location else (None, None)
            if coordinates[0] is None:
                st.caption("Location not shared. You can still register using the address.")
        with st.form("signup_form"):
            name = st.text_input("Full name")
            email = st.text_input("Official email" if role == "Hospital staff" else "Email")
            password = st.text_input("Password (12-128 characters)", type="password")
            password_confirmation = st.text_input("Confirm password", type="password")
            if role == "Patient":
                address = st.text_area("Address")
                age = st.number_input("Age", min_value=18, max_value=100, value=35, step=1)
                sex_label = st.selectbox("Sex", ["Female", "Male", "Other", "Prefer not to say"])
                phone = st.text_input("Phone")
                emergency_name = st.text_input("Emergency contact name")
                emergency_phone = st.text_input("Emergency contact phone")
            else:
                hospital_name = st.text_input("Hospital name")
                address = st.text_area("Hospital address")
                registration_number = st.text_input("Hospital registration number")
                phone = st.text_input("Hospital phone")
            submitted = st.form_submit_button("Create account")
        if submitted:
            if password != password_confirmation:
                st.error("Passwords do not match.")
            else:
                try:
                    if role == "Patient":
                        sex = {
                            "Female": "female",
                            "Male": "male",
                            "Other": "other",
                            "Prefer not to say": "prefer_not_to_say",
                        }[sex_label]
                        register_patient(
                            name=name,
                            email=email,
                            password=password,
                            address=address,
                            age=int(age),
                            sex=sex,
                            phone=phone,
                            emergency_contact_name=emergency_name,
                            emergency_contact_phone=emergency_phone,
                        )
                        st.success("Patient account created. Log in to continue.")
                    else:
                        register_hospital(
                            name=name,
                            email=email,
                            password=password,
                            hospital_name=hospital_name,
                            address=address,
                            registration_number=registration_number,
                            phone=phone,
                            latitude=coordinates[0],
                            longitude=coordinates[1],
                        )
                        st.success("Hospital application submitted. Admin approval is required before access.")
                except (ValueError, sqlite3.IntegrityError) as exc:
                    st.error(str(exc))


def _render_patient_dashboard(user: dict[str, Any], bundle: dict[str, Any]) -> None:
    profile = patient_profile(user)
    _prime_manual_form_from_extraction(profile)
    history = patient_history(user, user["id"])
    if history:
        latest = history[-1]
        latest_probability = float(latest["risk_probability"])
        latest_level = risk_level(latest_probability, bundle["risk_thresholds"])
        if latest_level == "High":
            st.error("Please consult a doctor soon. This is a prototype model-score band, not a clinical classification.")

    measure_tab, chat_tab, privacy_tab, model_tab = st.tabs(
        ["Assessment", "Advice and chat", "Consent and files", "Model details"]
    )
    with measure_tab:
        st.subheader("Your risk estimate")
        if history:
            _render_saved_assessment(history[-1], bundle)
        else:
            st.info("Enter values or upload a report to create your first assessment.")

        manual_tab, upload_tab = st.tabs(["Enter values", "Upload PDF report"])
        with manual_tab:
            _render_manual_assessment(user, profile, bundle)
        with upload_tab:
            _render_patient_upload()

        _render_risk_history(history)
        st.subheader("I need help")
        st.warning("This button sends a local alert to your joined, consenting hospital. It is not an emergency service. Call 112 in an emergency.")
        share_location = st.checkbox("Optionally share my current browser location with the hospital", key="patient_share_location")
        latitude = longitude = None
        if share_location:
            location = streamlit_geolocation()
            if location:
                latitude, longitude = location.get("latitude"), location.get("longitude")
            if latitude is None:
                st.caption("Location unavailable or permission denied. You can still send the alert.")
        if st.button("I need help", type="primary", key="patient_help"):
            try:
                alert_id = create_emergency_alert(user, latitude, longitude)
                st.success(f"Alert sent to your hospital. Reference: {alert_id[:8]}")
            except (PermissionError, ValueError) as exc:
                st.error(str(exc))

    with chat_tab:
        current = _current_context(history, bundle["risk_thresholds"])
        confirmed = _latest_values(history)
        _render_chat(current, confirmed)
        if confirmed:
            guidance = advice_for(confirmed)
            st.subheader("Rule-based advice")
            st.markdown("**Foods**")
            for item in guidance["foods"]:
                st.write(f"- {item}")
            st.markdown("**Activity**")
            for item in guidance["activity"]:
                st.write(f"- {item}")
            st.markdown("**Lifestyle**")
            for item in guidance["lifestyle"]:
                st.write(f"- {item}")
            st.caption(guidance["disclaimer"])

    with privacy_tab:
        _render_consent_and_files(user, profile)

    with model_tab:
        _render_model_details()


def _render_manual_assessment(
    user: dict[str, Any], profile: dict[str, Any], bundle: dict[str, Any]
) -> None:
    linked = bool(profile["consent_active"] and profile["hospital_record_id"])
    extraction = st.session_state.get("patient_extraction")
    if extraction:
        st.info("Values extracted from your PDF are filled below. Review or correct every editable value before calculating.")
        if st.button("Discard extracted values", key="discard_patient_extraction"):
            for key in (
                "patient_extraction",
                "patient_upload_data",
                "patient_upload_name",
            ):
                st.session_state.pop(key, None)
            st.rerun()
        for field, messages in extraction.field_flags.items():
            st.warning(f"{EXTRACTION_LABELS[field]}: {'; '.join(messages)}")
        confidence_fields = [
            f"{EXTRACTION_LABELS[field]} {score:.0%}"
            for field, score in extraction.confidence.items()
            if score is not None and field not in extraction.field_flags
        ]
        if confidence_fields:
            st.caption("Extraction confidence: " + "; ".join(confidence_fields))

    left, right = st.columns([1.3, 1]) if extraction else (st.container(), None)
    with left:
        st.subheader("About you")
        source = f" (From {profile['hospital_name']})" if linked else ""
        name = st.text_input(
            f"Name{source}",
            value=profile["hospital_full_name"] if linked else profile["name"],
            disabled=linked,
            key="manual_name",
        )
        age_default = profile["hospital_age"] if linked else profile["age"]
        age = st.number_input(
            f"Age in years{source}",
            min_value=18,
            max_value=100,
            value=int(age_default) if age_default is not None else None,
            placeholder="e.g. 45",
            disabled=linked,
            key="manual_age",
        )
        sex_value = profile["hospital_sex"] if linked else profile["sex"]
        sex_options = ["Choose one", "female", "male", "other", "prefer_not_to_say"]
        sex_default = sex_value if sex_value in sex_options else "Choose one"
        sex = st.selectbox(
            f"Sex{source}",
            sex_options,
            index=sex_options.index(sex_default),
            format_func=lambda value: value.replace("_", " ").title(),
            disabled=linked,
            key="manual_sex",
        )
        phone = st.text_input(
            f"Phone{source}",
            value=profile["hospital_phone"] if linked else profile["phone"],
            disabled=linked,
            key="manual_phone",
        )
        st.caption("Use the profile information you want associated with this estimate.")
        if linked:
            _render_correction_request(user)

        st.subheader("Lifestyle")
        smoker = st.selectbox(
            "Do you currently smoke?",
            ["Not sure", "No", "Yes"],
            help="Choose Yes only if you smoke now.",
            key="manual_smoker",
        )
        st.caption("This asks about current smoking, not smoking earlier in life.")
        if smoker == "Yes":
            cigarettes = st.number_input(
                "About how many cigarettes do you smoke per day?",
                min_value=1,
                max_value=100,
                value=None,
                placeholder="e.g. 5",
                key="manual_cigs",
            )
            st.caption("Enter a whole-number daily average. This appears only when you answer Yes.")
        else:
            cigarettes = None

        st.subheader("Medical history")
        bp_meds = st.selectbox(
            "Do you currently take medicine for high blood pressure?",
            ["Not sure", "No", "Yes"],
            key="manual_bp_meds",
        )
        st.caption("Choose Not sure if you do not know the medicine's purpose.")
        hypertension = st.selectbox(
            "Has a doctor ever told you that you have high blood pressure?",
            ["Not sure", "No", "Yes"],
            key="manual_hyp",
        )
        st.caption("Use what a health professional has told you; do not infer from one reading.")
        diabetes = st.selectbox(
            "Has a doctor ever told you that you have diabetes?",
            ["Not sure", "No", "Yes"],
            key="manual_diabetes",
        )
        st.caption("Choose Not sure if you have not been told either way.")

        st.subheader("Recent measurements")
        systolic = st.number_input(
            "Systolic blood pressure (mmHg) — required",
            min_value=int(RANGES["sysBP"][0]),
            max_value=int(RANGES["sysBP"][1]),
            value=None,
            placeholder="e.g. 120",
            key="manual_sbp",
        )
        st.caption("Enter the top number from a recent blood-pressure reading.")
        diastolic = _optional_measurement(
            "Diastolic blood pressure (mmHg)",
            "manual_dbp",
            int(RANGES["diaBP"][0]),
            int(RANGES["diaBP"][1]),
            "e.g. 80",
            "Enter the bottom number from the same reading.",
        )
        cholesterol_unit = _lab_unit_selectbox("cholesterol", "manual_chol_unit")
        cholesterol = _optional_lab_measurement(
            "Total cholesterol",
            "manual_chol",
            "cholesterol",
            cholesterol_unit,
            80,
            600,
            "e.g. 190" if cholesterol_unit == "mg/dL" else "e.g. 5.2",
        )
        st.caption("Use the total cholesterol result shown on your report.")
        glucose_unit = _lab_unit_selectbox("glucose", "manual_glucose_unit")
        glucose = _optional_lab_measurement(
            "Fasting glucose",
            "manual_glucose",
            "glucose",
            glucose_unit,
            30,
            600,
            "e.g. 90" if glucose_unit == "mg/dL" else "e.g. 5.0",
        )
        st.caption("Use a fasting glucose result only if your report identifies it as fasting.")
        height_cm = _optional_measurement(
            "Height (cm)",
            "manual_height",
            100.0,
            250.0,
            "e.g. 170",
            "Enter height in centimetres; it is used with weight to calculate BMI.",
            step=0.1,
        )
        weight_kg = _optional_measurement(
            "Weight (kg)",
            "manual_weight",
            20.0,
            300.0,
            "e.g. 70",
            "Enter weight in kilograms; it is used with height to calculate BMI.",
            step=0.1,
        )
        calculated_bmi = calculate_bmi(height_cm, weight_kg)
        reported_bmi = None
        if extraction and extraction.values.get("bmi") is not None:
            reported_bmi = _optional_measurement(
                "BMI reported in uploaded PDF (kg/m2)",
                "manual_reported_bmi",
                float(RANGES["BMI"][0]),
                float(RANGES["BMI"][1]),
                "e.g. 24.5",
                "Used only when height and weight are not both provided.",
                step=0.1,
            )
        if calculated_bmi is not None:
            st.metric("Calculated BMI", f"{calculated_bmi:.1f} kg/m2")
            if reported_bmi is not None and abs(calculated_bmi - reported_bmi) > 1:
                st.warning("The calculated BMI differs from the PDF value. Check height, weight, and the report.")
        elif reported_bmi is not None:
            st.metric("BMI from uploaded report", f"{reported_bmi:.1f} kg/m2")
        else:
            st.caption("BMI is calculated when both height and weight are available.")
        heart_rate = _optional_measurement(
            "Heart rate (beats per minute)",
            "manual_hr",
            int(RANGES["heartRate"][0]),
            int(RANGES["heartRate"][1]),
            "e.g. 72",
            "Enter a recent resting heart-rate measurement if available.",
        )

        features = None
        warnings: list[str] = []
        try:
            features, warnings = build_manual_features(
                age=age,
                sex=sex,
                smoker=smoker,
                cigarettes_per_day=cigarettes,
                bp_meds=bp_meds,
                hypertension=hypertension,
                diabetes=diabetes,
                systolic_bp=systolic,
                diastolic_bp=diastolic,
                total_cholesterol=convert_to_mg_dl(
                    cholesterol, "cholesterol", cholesterol_unit
                ),
                fasting_glucose=convert_to_mg_dl(glucose, "glucose", glucose_unit),
                height_cm=height_cm,
                weight_kg=weight_kg,
                heart_rate=heart_rate,
                reported_bmi=reported_bmi,
            )
        except ValueError as exc:
            form_error = str(exc)
        else:
            form_error = None
            for warning in warnings:
                st.warning(warning)

        valid = required_fields_valid(age, sex, systolic)
        if form_error and valid:
            st.error(form_error)
        submitted = st.button(
            "Calculate and save estimate",
            type="primary",
            disabled=not valid,
            key="calculate_manual_assessment",
        )

    if right is not None:
        with right:
            _render_manual_source_preview()

    if submitted and valid:
        if form_error or features is None:
            st.error(form_error or "Check the entered values and try again.")
            return
        try:
            if not linked:
                update_patient_demographics(
                    user, name=name, age=int(age), sex=sex, phone=phone
                )
            result = assess(features, bundle)
            save_assessment(user, result["inputs"], result["p"], result["up"])
            if extraction:
                store_upload(
                    user,
                    st.session_state["patient_upload_name"],
                    st.session_state["patient_upload_data"],
                    patient_id=user["id"],
                )
                for key in (
                    "patient_extraction",
                    "patient_upload_data",
                    "patient_upload_name",
                ):
                    st.session_state.pop(key, None)
            st.success("Confirmed estimate saved to your private history.")
            st.rerun()
        except (OSError, PermissionError, ValueError, sqlite3.Error) as exc:
            st.error(str(exc))


def _prime_manual_form_from_extraction(profile: dict[str, Any]) -> None:
    if not st.session_state.pop("patient_extraction_pending", False):
        return
    result: ExtractionResult = st.session_state["patient_extraction"]
    values = result.values
    if not (profile["consent_active"] and profile["hospital_record_id"]):
        if values.get("age") is not None:
            st.session_state["manual_age"] = int(values["age"])
        if values.get("sex") is not None:
            st.session_state["manual_sex"] = str(values["sex"])
    mappings = {
        "manual_smoker": {True: "Yes", False: "No", None: "Not sure"},
        "manual_bp_meds": {True: "Yes", False: "No", None: "Not sure"},
        "manual_hyp": {True: "Yes", False: "No", None: "Not sure"},
        "manual_diabetes": {True: "Yes", False: "No", None: "Not sure"},
    }
    for key, mapping in mappings.items():
        field = {
            "manual_smoker": "smoker",
            "manual_bp_meds": "bp_meds",
            "manual_hyp": "reported_hypertension",
            "manual_diabetes": "diabetes",
        }[key]
        st.session_state[key] = mapping[values.get(field)]
    numeric_fields = {
        "manual_cigs": "cigarettes_per_day",
        "manual_sbp": "systolic_bp",
        "manual_dbp": "diastolic_bp",
        "manual_chol": "total_cholesterol",
        "manual_glucose": "fasting_glucose",
        "manual_hr": "heart_rate",
        "manual_reported_bmi": "bmi",
    }
    for key, field in numeric_fields.items():
        value = values.get(field)
        st.session_state[key] = float(value) if value is not None else None
    st.session_state["manual_height"] = None
    st.session_state["manual_weight"] = None
    for key in (
        "manual_dbp_not_have",
        "manual_chol_not_have",
        "manual_glucose_not_have",
        "manual_height_not_have",
        "manual_weight_not_have",
        "manual_reported_bmi_not_have",
        "manual_hr_not_have",
    ):
        st.session_state[key] = False
    st.session_state["manual_chol_unit"] = "mg/dL"
    st.session_state["manual_chol_unit_previous"] = "mg/dL"
    st.session_state["manual_glucose_unit"] = "mg/dL"
    st.session_state["manual_glucose_unit_previous"] = "mg/dL"


def _lab_unit_changed(
    analyte: str, value_key: str, unit_key: str, previous_unit_key: str
) -> None:
    old_unit = st.session_state.get(previous_unit_key, "mg/dL")
    new_unit = st.session_state[unit_key]
    value = st.session_state.get(value_key)
    if value is not None and old_unit != new_unit:
        value_mg_dl = convert_to_mg_dl(value, analyte, old_unit)
        factor = 38.67 if analyte == "cholesterol" else 18.018
        st.session_state[value_key] = (
            value_mg_dl if new_unit == "mg/dL" else value_mg_dl / factor
        )
    st.session_state[previous_unit_key] = new_unit


def _lab_unit_selectbox(analyte: str, key: str) -> str:
    previous_key = f"{key}_previous"
    st.session_state.setdefault(previous_key, st.session_state.get(key, "mg/dL"))
    value_key = "manual_chol" if analyte == "cholesterol" else "manual_glucose"
    return st.selectbox(
        f"{analyte.title()} unit",
        ["mg/dL", "mmol/L"],
        key=key,
        on_change=_lab_unit_changed,
        args=(analyte, value_key, key, previous_key),
    )


def _optional_measurement(
    label: str,
    key: str,
    minimum: int | float,
    maximum: int | float,
    placeholder: str,
    help_text: str,
    *,
    step: int | float = 1,
) -> float | None:
    missing = st.checkbox("I don't have this", key=f"{key}_not_have")
    value = st.number_input(
        label,
        min_value=minimum,
        max_value=maximum,
        value=None,
        placeholder=placeholder,
        step=step,
        disabled=missing,
        key=key,
    )
    st.caption(help_text)
    return None if missing else value


def _optional_lab_measurement(
    label: str,
    key: str,
    analyte: str,
    unit: str,
    minimum_mg_dl: int,
    maximum_mg_dl: int,
    placeholder: str,
) -> float | None:
    missing = st.checkbox("I don't have this", key=f"{key}_not_have")
    factor = 38.67 if analyte == "cholesterol" else 18.018
    minimum = minimum_mg_dl if unit == "mg/dL" else minimum_mg_dl / factor
    maximum = maximum_mg_dl if unit == "mg/dL" else maximum_mg_dl / factor
    value = st.number_input(
        f"{label} ({unit})",
        min_value=float(minimum),
        max_value=float(maximum),
        value=None,
        placeholder=placeholder,
        step=0.1,
        disabled=missing,
        key=key,
    )
    return None if missing else value


def _render_manual_source_preview() -> None:
    st.markdown("**Original uploaded PDF page**")
    original = st.session_state.get("patient_upload_data")
    if not original:
        return
    try:
        import pdfplumber

        with pdfplumber.open(io.BytesIO(original)) as pdf:
            if pdf.pages:
                image = pdf.pages[0].to_image(resolution=150).original
                st.image(image, width="stretch")
    except (OSError, RuntimeError, ValueError) as exc:
        st.error(f"Could not render the original PDF page: {exc}")


def _render_correction_request(user: dict[str, Any]) -> None:
    with st.expander("Report a mistake in the hospital profile"):
        details = st.text_area(
            "What should the hospital check?",
            max_chars=1000,
            key="hospital_correction_details",
        )
        if st.button("Send correction request", key="send_hospital_correction"):
            try:
                create_hospital_correction_request(user, details)
                st.success("Correction request sent to the hospital for review.")
                st.rerun()
            except (PermissionError, ValueError, sqlite3.Error) as exc:
                st.error(str(exc))


def _render_patient_upload() -> None:
    uploaded = st.file_uploader("Select a PDF report", type=["pdf"], key="patient_pdf_upload")
    if uploaded is None:
        return
    if uploaded.size > MAX_UPLOAD_BYTES:
        st.error("This upload exceeds the 15 MB limit.")
        return
    upload_data = uploaded.getvalue()
    if (
        st.session_state.get("patient_extraction")
        and st.session_state.get("patient_upload_data") != upload_data
    ):
        for key in ("patient_extraction", "patient_upload_data", "patient_upload_name"):
            st.session_state.pop(key, None)
    if st.button("Extract values", key="extract_patient_pdf"):
        with st.spinner("Reading PDF pages one at a time..."):
            try:
                result = extract_pdf(upload_data)
                st.session_state["patient_extraction"] = result
                st.session_state["patient_upload_data"] = upload_data
                st.session_state["patient_upload_name"] = uploaded.name
                st.session_state["patient_extraction_pending"] = True
                st.rerun()
            except (OllamaError, OSError, RuntimeError, ValueError) as exc:
                st.error(str(exc))


def _render_saved_assessment(record: dict[str, Any], bundle: dict[str, Any]) -> None:
    probability = float(record["risk_probability"])
    thresholds = bundle["risk_thresholds"]
    level = risk_level(probability, thresholds)
    color = {"Low": "#2e9e6b", "Moderate": "#e0a21b", "High": "#d6455a"}[level]
    st.markdown(
        f'<div style="background:{color};color:white;padding:18px;border-radius:14px">'
        f'<div style="font-size:18px">Estimated 10-year probability</div>'
        f'<div style="font-size:42px;font-weight:700">{probability * 100:.1f}%</div>'
        f'<div>Prototype score band: {level}</div></div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Data-derived calibrated score bands (not clinical thresholds): "
        f"Low <{thresholds['moderate']:.1%}; "
        f"Moderate {thresholds['moderate']:.1%}-<{thresholds['high']:.1%}; "
        f"High >={thresholds['high']:.1%}."
    )
    if level == "High":
        st.warning("Please consult a doctor soon.")
    try:
        values = json.loads(record["values_json"])
        prediction = assess(values, bundle)
        col1, col2 = st.columns([1, 1.5])
        with col1:
            st.markdown("**Model-associated factors raising estimate**")
            st.write(", ".join(prediction["up"]) or "None listed")
            st.markdown("**Factors lowering estimate**")
            st.write(", ".join(prediction["down"]) or "None listed")
        with col2:
            st.subheader("What drives this model estimate")
            st.bar_chart(prediction["s"].rename("Standardized model contribution"), horizontal=True)
        missing = [field for field, value in values.items() if value is None]
        used = len(values) - len(missing)
        st.info(f"Inputs used: {used} of {len(FEATURES)} model inputs.")
        if missing:
            missing_labels = [FEATURE_LABELS.get(field, field) for field in missing]
            st.warning(
                "Missing inputs to add for a more complete estimate: "
                + ", ".join(missing_labels)
            )
            st.caption(
                "No form defaults were inserted. The existing model imputes training-set "
                "medians for missing optional inputs; the app cannot quantify a per-field "
                "reliability gain."
            )
        else:
            st.caption("All model input fields were provided. This prototype is not clinically validated.")
        st.caption("These are model associations, not proof or a causal explanation.")
        _render_what_if(prediction, bundle)
    except (KeyError, TypeError, ValueError) as exc:
        st.warning(f"Could not rebuild the explanation chart for this record: {exc}")


def _render_what_if(prediction: dict[str, Any], bundle: dict[str, Any]) -> None:
    with st.expander("What-if simulator"):
        values = prediction["inputs"]
        c1, c2, c3 = st.columns(3)
        sys_bp = c1.slider("Systolic BP", 70, 260, int(values["sysBP"] or 120), key="whatif_sysbp")
        cholesterol = c2.slider("Total cholesterol", 80, 600, int(values["totChol"] or 200), key="whatif_chol")
        heart_rate = c3.slider("Heart rate", 30, 250, int(values["heartRate"] or 70), key="whatif_hr")
        updated = dict(values, sysBP=sys_bp, totChol=cholesterol, heartRate=heart_rate)
        try:
            new_result = assess(updated, bundle)
            st.metric("Model output with these values", f"{new_result['p'] * 100:.1f}%", f"{(new_result['p'] - prediction['p']) * 100:+.1f} points")
            st.caption("Statistical association, not proof that changing a number prevents disease.")
        except ValueError as exc:
            st.error(str(exc))


def _latest_values(history: list[dict[str, Any]]) -> dict[str, Any] | None:
    return json.loads(history[-1]["values_json"]) if history else None


def _current_context(
    history: list[dict[str, Any]], thresholds: dict[str, float]
) -> dict[str, Any] | None:
    if not history:
        return None
    last = history[-1]
    return {
        "p": float(last["risk_probability"]),
        "level": risk_level(float(last["risk_probability"]), thresholds),
        "up": json.loads(last["factors_json"]),
        "down": [],
    }


def _render_chat(context: dict[str, Any] | None, confirmed: dict[str, Any] | None) -> None:
    st.caption("Answers use confirmed values and the local guideline notes. No diagnosis or medicine changes.")
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []
    for message in st.session_state["chat_history"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    question = st.chat_input("Ask about confirmed values, the estimate, or guideline notes")
    if question:
        st.session_state["chat_history"].append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        response, source = answer(
            question,
            st.session_state["chat_history"],
            context,
            confirmed_values=confirmed,
        )
        st.session_state["chat_history"].append({"role": "assistant", "content": response})
        with st.chat_message("assistant"):
            st.markdown(response)
            st.caption(f"Source: {source}")


def _render_risk_history(history: list[dict[str, Any]]) -> None:
    st.subheader("Risk history over time")
    if not history:
        st.info("Your completed assessments will appear here.")
        return
    frame = pd.DataFrame(
        [
            {"Date": pd.to_datetime(row["created_at"]), "Estimated probability (%)": row["risk_probability"] * 100}
            for row in history
        ]
    )
    st.line_chart(frame.set_index("Date"))


def _render_consent_and_files(user: dict[str, Any], profile: dict[str, Any]) -> None:
    st.subheader("Hospital sharing consent")
    if profile["consent_active"]:
        st.info(f"Joined hospital: {profile['hospital_name']}. Sharing is currently enabled.")
        st.write("Shared profile fields: name, sex, age, and phone.")
        st.write("The hospital can also see your risk results.")
        st.caption(
            "This consent does not share your underlying assessment inputs or patient-uploaded reports."
        )
        if st.button("Withdraw consent", key="withdraw_consent"):
            withdraw_consent(user)
            st.success("Consent withdrawn. The hospital can no longer view your record.")
            _clear_pending_hospital_link()
            st.rerun()
    else:
        if profile["joined_hospital_id"]:
            st.warning("Your previous hospital link is inactive. Verify the hospital record and review the new consent scope to reconnect.")
        _render_hospital_link_flow(user)

    consents = consent_history_for_patient(user)
    if consents:
        st.caption("Consent history")
        st.dataframe(pd.DataFrame(consents), width="stretch", hide_index=True)

    st.subheader("Private report files")
    documents = patient_documents(user)
    if not documents:
        st.caption("No reports have been attached.")
    for document in documents:
        with st.container(border=True):
            st.write(f"{document['content_type']} | {document['file_size']} bytes | {document['created_at']}")
            content, _ = get_upload(user, document["id"])
            content_type = document["content_type"]
            suffix = {"application/pdf": "pdf", "image/jpeg": "jpg", "image/png": "png"}[content_type]
            left, right = st.columns(2)
            left.download_button(
                "Download",
                content,
                file_name=f"{document['id']}.{suffix}",
                mime=content_type,
                key=f"download_{document['id']}",
            )
            if right.button("Delete this file", key=f"delete_{document['id']}"):
                try:
                    delete_upload(user, document["id"])
                    st.success("File deleted.")
                    st.rerun()
                except (FileNotFoundError, PermissionError, OSError) as exc:
                    st.error(str(exc))


def _render_hospital_link_flow(user: dict[str, Any]) -> None:
    hospital = st.session_state.get("pending_hospital_lookup")
    verified_record = st.session_state.get("pending_hospital_prefill")
    if hospital is None:
        st.session_state.pop("hospital_link_consent", None)
        code = st.text_input("Hospital code", key="hospital_join_code")
        if st.button("Continue with hospital code", key="lookup_hospital_code"):
            try:
                hospital = lookup_hospital_code(user, code)
                st.session_state["pending_hospital_lookup"] = {
                    **hospital,
                    "code": code.strip().upper(),
                }
                st.rerun()
            except (PermissionError, ValueError) as exc:
                st.error(str(exc))
        return

    st.write(f"Hospital: **{hospital['hospital_name']}**")
    if verified_record is None:
        st.caption("Verify your hospital record with the ID and date of birth already on file.")
        patient_id = st.text_input("Hospital patient ID", key="hospital_patient_id")
        birth_date = st.text_input(
            "Date of birth (YYYY-MM-DD)",
            placeholder="e.g. 1981-01-01",
            key="hospital_patient_dob",
        )
        if st.button("Verify hospital record", key="verify_hospital_record"):
            st.session_state.pop("pending_hospital_prefill", None)
            try:
                st.session_state["pending_hospital_prefill"] = verify_hospital_record(
                    user, hospital["code"], patient_id, birth_date
                )
                st.rerun()
            except (PermissionError, ValueError) as exc:
                st.error(str(exc))
    else:
        st.subheader("Review fields and consent")
        st.write(f"Name: {verified_record['name']}")
        st.write(f"Sex: {verified_record['sex'].replace('_', ' ').title()}")
        st.write(f"Age: {verified_record['age']}")
        st.write(f"Phone: {verified_record['phone']}")
        st.markdown(
            "If you consent, this hospital can access **name, sex, age, phone, and risk results**. "
            "It will not get your underlying assessment inputs or patient-uploaded reports through this link."
        )
        consent = st.checkbox(
            "I agree to share exactly those profile fields and my risk results with this hospital.",
            key="hospital_link_consent",
        )
        if st.button("Consent and join hospital", disabled=not consent, key="confirm_hospital_link"):
            try:
                join_hospital(
                    user,
                    hospital["code"],
                    True,
                    hospital_patient_id=verified_record["hospital_patient_id"],
                    date_of_birth=verified_record["date_of_birth"],
                )
                _clear_pending_hospital_link()
                st.success("Hospital joined with your consent.")
                st.rerun()
            except (PermissionError, ValueError, sqlite3.Error) as exc:
                st.error(str(exc))

    if st.button("Cancel hospital link", key="cancel_hospital_link"):
        _clear_pending_hospital_link()
        st.rerun()


def _clear_pending_hospital_link() -> None:
    for key in ("pending_hospital_lookup", "pending_hospital_prefill"):
        st.session_state.pop(key, None)


def _render_hospital_dashboard(user: dict[str, Any], bundle: dict[str, Any]) -> None:
    profile = hospital_profile(user)
    if profile["status"] != "approved":
        st.warning("Hospital registration is pending Admin approval.")
        st.write(f"Hospital: {profile['hospital_name']}")
        st.write(f"Status: {profile['status'].title()}")
        return
    st.subheader(profile["hospital_name"])
    st.caption(f"Hospital code: {profile['hospital_code']}")
    summary = hospital_summary(user, risk_thresholds=bundle["risk_thresholds"])
    cards = st.columns(5)
    cards[0].metric("Patients", summary["total"])
    cards[1].metric("Low score band", summary["low"])
    cards[2].metric("Moderate score band", summary["moderate"])
    cards[3].metric("High score band", summary["high"])
    cards[4].metric("Not updated >30 days", summary["not_updated_30_days"])
    st.caption("Score bands are non-clinical prototype labels. Only joined patients with current consent are listed.")

    _render_live_alerts(user)
    correction_requests = hospital_correction_requests(user)
    st.subheader("Patient profile correction requests")
    if correction_requests:
        for request in correction_requests:
            with st.container(border=True):
                st.write(f"**{request['patient_name']}**")
                st.caption(request["created_at"])
                st.write(request["details"])
    else:
        st.caption("No pending correction requests.")

    patients = hospital_patients(user)
    st.subheader("Consenting patients")
    search = st.text_input("Search patient name")
    risk_filter = st.selectbox("Filter by score band", ["All", "Low", "Moderate", "High", "No assessment"])
    filtered = []
    for patient in patients:
        level = (
            risk_level(patient["risk_probability"], bundle["risk_thresholds"])
            if patient["risk_probability"] is not None
            else "No assessment"
        )
        if search.lower() in patient["name"].lower() and (risk_filter == "All" or level == risk_filter):
            filtered.append((patient, level))
    table_data = [
        {
            "Name": patient["name"],
            "Age": patient["age"],
            "Prototype score band": level,
            "Last assessment": patient["last_assessment"] or "Not updated",
        }
        for patient, level in filtered
    ]
    st.dataframe(pd.DataFrame(table_data), width="stretch", hide_index=True)
    if not filtered:
        st.info("No patients match the current search/filter.")
        return
    selection = st.selectbox(
        "Open patient record",
        [patient["id"] for patient, _ in filtered],
        format_func=lambda record_id: next(patient["name"] for patient, _ in filtered if patient["id"] == record_id),
    )
    patient = next(patient for patient, _ in filtered if patient["id"] == selection)
    _render_hospital_patient_record(user, patient, bundle)


def _render_hospital_patient_record(
    user: dict[str, Any], patient: dict[str, Any], bundle: dict[str, Any]
) -> None:
    st.subheader(f"Patient details: {patient['name']}")
    st.write(f"Age: {patient['age']} | Sex: {patient['sex']} | Phone: {patient['phone']}")
    history = patient_history(user, patient["id"])
    _render_risk_history(history)
    for document in patient_documents(user, patient["id"]):
        content, content_type = get_upload(user, document["id"])
        st.download_button(
            f"Download attached {content_type}",
            content,
            file_name=f"{document['id']}.{'pdf' if content_type == 'application/pdf' else 'jpg' if content_type == 'image/jpeg' else 'png'}",
            mime=content_type,
            key=f"hospital_download_{document['id']}",
        )

    st.markdown("#### Upload an image report")
    uploaded = st.file_uploader(
        "Select JPG or PNG",
        type=["jpg", "jpeg", "png"],
        key=f"hospital_image_{patient['id']}",
    )
    if uploaded is None:
        return
    if uploaded.size > MAX_UPLOAD_BYTES:
        st.error("This upload exceeds the 15 MB limit.")
        return
    if st.button("Extract values", key=f"extract_hospital_{patient['id']}"):
        try:
            result = extract_image(uploaded.getvalue())
            st.session_state[f"hospital_extraction_{patient['id']}"] = result
            st.session_state[f"hospital_upload_data_{patient['id']}"] = uploaded.getvalue()
            st.session_state[f"hospital_upload_name_{patient['id']}"] = uploaded.name
        except (OllamaError, OSError, RuntimeError, ValueError) as exc:
            st.error(str(exc))
    result = st.session_state.get(f"hospital_extraction_{patient['id']}")
    if result:
        _render_hospital_confirmation(result, uploaded, patient, user, bundle)


def _render_hospital_confirmation(
    result: ExtractionResult,
    uploaded: Any,
    patient: dict[str, Any],
    hospital: dict[str, Any],
    bundle: dict[str, Any],
) -> None:
    st.subheader("Confirm or correct extracted values")
    st.caption(f"Extraction method: {result.source}. All values require clinician review.")
    left, right = st.columns([1.25, 1])
    confirmed: dict[str, Any] = {}
    with left:
        with st.form(f"hospital_confirm_{patient['id']}"):
            for field, spec in FIELD_SPEC.items():
                initial = result.values[field]
                if initial is None and field == "age":
                    initial = patient["age"]
                if initial is None and field == "sex":
                    initial = patient["sex"]
                if result.field_flags.get(field):
                    st.warning(f"{EXTRACTION_LABELS[field]}: {'; '.join(result.field_flags[field])}")
                if spec["kind"] == "number":
                    low, high = spec["range"]
                    confirmed[field] = st.number_input(
                        EXTRACTION_LABELS[field],
                        float(low),
                        float(high),
                        float(initial) if initial is not None else None,
                        step=0.1 if field == "bmi" else 1.0,
                        key=f"hospital_{patient['id']}_{field}",
                    )
                elif spec["kind"] == "boolean":
                    options = [None, False, True]
                    confirmed[field] = st.selectbox(
                        EXTRACTION_LABELS[field],
                        options,
                        index=options.index(initial) if initial in options else 0,
                        format_func=lambda value: "Not provided" if value is None else "Yes" if value else "No",
                        key=f"hospital_{patient['id']}_{field}",
                    )
                else:
                    options = [None, "female", "male", "other", "prefer_not_to_say"]
                    confirmed[field] = st.selectbox(
                        EXTRACTION_LABELS[field],
                        options,
                        index=options.index(initial) if initial in options else 0,
                        format_func=lambda value: "Not provided" if value is None else value.replace("_", " ").title(),
                        key=f"hospital_{patient['id']}_{field}",
                    )
            submitted = st.form_submit_button("Confirm values, calculate, and generate PDF", type="primary")
    with right:
        st.image(uploaded.getvalue(), width="stretch")

    if submitted:
        features = extraction_to_features(confirmed, patient)
        try:
            result_data = assess(features, bundle)
            save_hospital_assessment(
                hospital,
                patient["id"],
                result_data["inputs"],
                result_data["p"],
                result_data["up"],
            )
            image_data = st.session_state[f"hospital_upload_data_{patient['id']}"]
            original_name = st.session_state[f"hospital_upload_name_{patient['id']}"]
            store_upload(hospital, original_name, image_data, patient["id"])
            advice = advice_for(result_data["inputs"])
            follow_up = advice["foods"] + advice["activity"] + advice["lifestyle"]
            report = generate_hospital_report(
                patient=patient,
                values=result_data["inputs"],
                probability=result_data["p"],
                factors=result_data["up"],
                follow_up=follow_up,
            )
            report_id = store_upload(
                hospital,
                "hospital_report.pdf",
                report,
                patient["id"],
            )
            st.session_state[f"hospital_report_{patient['id']}"] = (report_id, report)
            st.success("Assessment saved and PDF report generated.")
            st.rerun()
        except (OSError, PermissionError, ValueError, sqlite3.Error) as exc:
            st.error(str(exc))
    report_data = st.session_state.get(f"hospital_report_{patient['id']}")
    if report_data:
        st.download_button(
            "Download hospital report",
            report_data[1],
            file_name=f"heart_risk_report_{patient['id'][:8]}.pdf",
            mime="application/pdf",
        )


@st.fragment(run_every="10s")
def _render_live_alerts(hospital: dict[str, Any]) -> None:
    st.subheader("Live emergency alerts")
    alerts = hospital_alerts(hospital)
    new_alerts = [alert for alert in alerts if alert["status"] == "new"]
    if not alerts:
        st.caption("No active alerts.")
        return
    if new_alerts:
        st.audio(_alarm_wav(), format="audio/wav", autoplay=True)
    for alert in alerts:
        with st.container(border=True):
            st.warning(f"{alert['status'].upper()}: {alert['patient_name']} needs help.")
            st.write(f"Patient phone: {alert['phone']}")
            st.write(f"Emergency contact: {alert['emergency_contact_name']} - {alert['emergency_contact_phone']}")
            st.write(f"Received: {alert['created_at']}")
            if alert["latitude"] is not None and alert["longitude"] is not None:
                url = f"https://maps.google.com/?q={alert['latitude']},{alert['longitude']}"
                st.link_button("Open shared location", url)
            if alert["status"] == "new" and st.button("Accept / Responding", key=f"respond_{alert['id']}"):
                try:
                    respond_to_alert(hospital, alert["id"])
                    st.success("Alert accepted. Status set to Responding.")
                    st.rerun()
                except (PermissionError, ValueError) as exc:
                    st.error(str(exc))


def _render_admin_dashboard(user: dict[str, Any]) -> None:
    st.subheader("Admin dashboard")
    counts = admin_overview(user)
    columns = st.columns(4)
    columns[0].metric("Patients (count only)", counts["patients"])
    columns[1].metric("Pending hospitals", counts["pending_hospitals"])
    columns[2].metric("Approved hospitals", counts["approved_hospitals"])
    columns[3].metric("Rejected hospitals", counts["rejected_hospitals"])
    st.caption("Admin accounts do not have access to patient health records.")
    if st.session_state.get("last_approved_code"):
        st.success(f"New hospital code: {st.session_state.pop('last_approved_code')}")
    st.subheader("Hospital applications")
    for hospital in pending_hospitals(user):
        with st.container(border=True):
            st.write(f"**{hospital['hospital_name']}**")
            st.write(f"Registration: {hospital['registration_number']}")
            st.write(f"Address: {hospital['address']}")
            st.write(f"Phone: {hospital['phone']}")
            left, right = st.columns(2)
            if left.button("Approve", key=f"approve_{hospital['user_id']}"):
                try:
                    st.session_state["last_approved_code"] = approve_hospital(user, hospital["user_id"])
                    st.rerun()
                except (PermissionError, ValueError, sqlite3.Error) as exc:
                    st.error(str(exc))
            if right.button("Reject", key=f"reject_{hospital['user_id']}"):
                from heart_risk.services import reject_hospital

                try:
                    reject_hospital(user, hospital["user_id"])
                    st.success("Hospital application rejected.")
                    st.rerun()
                except (PermissionError, ValueError, sqlite3.Error) as exc:
                    st.error(str(exc))


def _render_model_details() -> None:
    st.subheader("Model performance")
    try:
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        st.info("Model metrics file not found.")
        return
    cv = metrics["cv"]
    left, middle, right = st.columns(3)
    left.metric("CV recall", f"{cv['recall']:.3f}")
    middle.metric("ROC-AUC", f"{cv['roc_auc']:.3f}")
    right.metric("Precision", f"{cv['precision']:.3f}")
    st.write(f"Training rows: {metrics['n']}; positive cases: {metrics['positive_cases']}.")
    thresholds = metrics["threshold_selection"]["final_risk_band_thresholds"]
    st.write(
        "Data-derived calibrated score bands: "
        f"Low <{thresholds['moderate']:.1%}; "
        f"Moderate {thresholds['moderate']:.1%}-<{thresholds['high']:.1%}; "
        f"High >={thresholds['high']:.1%}."
    )
    st.caption(
        "The High cutoff is selected for an 80% recall target; nested cross-validation "
        "must maintain at least 70% pooled recall. These bands are not clinical thresholds."
    )
    st.caption("The current local training CSV's upstream source and license were not provided; these metrics are not clinical validation.")
