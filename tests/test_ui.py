from pathlib import Path
import secrets
from datetime import date

from streamlit.testing.v1 import AppTest

from heart_risk.auth import (
    authenticate,
    create_seed_admin,
    register_hospital,
    register_patient,
)
from heart_risk.services import (
    approve_hospital,
    create_emergency_alert,
    join_hospital,
    patient_history,
    register_hospital_patient_record,
)


def register_demo_patient(db_path, email, name, password):
    return register_patient(
        name=name,
        email=email,
        password=password,
        address="Synthetic test address",
        age=45,
        sex="female",
        phone="0000000000",
        emergency_contact_name="Synthetic contact",
        emergency_contact_phone="0000000001",
        db_path=str(db_path),
    )


def link_demo_patient(hospital, code, patient, patient_id, db_path, name):
    hospital_patient_id = patient_id.upper()
    birth_date = f"{date.today().year - 45}-01-01"
    register_hospital_patient_record(
        hospital,
        hospital_patient_id=hospital_patient_id,
        full_name=name,
        sex="female",
        date_of_birth=birth_date,
        phone="0000000000",
        db_path=str(db_path),
    )
    join_hospital(
        patient,
        code,
        True,
        str(db_path),
        hospital_patient_id=hospital_patient_id,
        date_of_birth=birth_date,
    )


def login(db_path, monkeypatch, email, password):
    monkeypatch.setenv("HEART_RISK_DB", str(db_path))
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:1")
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run(timeout=60)
    app.text_input(key="login_email").set_value(email)
    app.text_input(key="login_password").set_value(password)
    app.button[0].click().run(timeout=60)
    assert not app.exception, [str(error.value) for error in app.exception]
    return app


def test_admin_login_opens_counts_only_dashboard(tmp_path, monkeypatch):
    db_path = tmp_path / "admin.sqlite3"
    password = secrets.token_urlsafe(16)
    create_seed_admin(
        name="Synthetic Admin",
        email="admin@example.test",
        password=password,
        db_path=str(db_path),
    )
    register_demo_patient(db_path, "patient@example.test", "Synthetic Patient", password)

    app = login(db_path, monkeypatch, "admin@example.test", password)
    assert any(item.value == "Admin dashboard" for item in app.subheader)
    assert not any("Synthetic Patient" in item.value for item in app.markdown)


def test_patient_login_and_manual_assessment_ui(tmp_path, monkeypatch):
    db_path = tmp_path / "patient.sqlite3"
    password = secrets.token_urlsafe(16)
    patient_id = register_demo_patient(db_path, "patient@example.test", "Synthetic Patient", password)

    app = login(db_path, monkeypatch, "patient@example.test", password)
    assert any(item.value == "Your risk estimate" for item in app.subheader)
    assert app.number_input(key="manual_age").disabled is False
    assert app.number_input(key="manual_sbp").value is None
    assert all(item.key != "manual_cigs" for item in app.number_input)
    assert app.selectbox(key="manual_smoker").value == "Not sure"
    submit = next(item for item in app.button if item.label == "Calculate and save estimate")
    assert submit.disabled

    app.selectbox(key="manual_smoker").set_value("Yes")
    app.run(timeout=60)
    assert app.number_input(key="manual_cigs")
    app.selectbox(key="manual_smoker").set_value("No")
    app.number_input(key="manual_sbp").set_value(120)
    app.run(timeout=60)
    assert all(item.key != "manual_cigs" for item in app.number_input)
    submit = next(item for item in app.button if item.label == "Calculate and save estimate")
    assert not submit.disabled
    submit.click().run(timeout=60)
    assert not app.exception, [str(error.value) for error in app.exception]

    patient = authenticate("patient@example.test", password, str(db_path))
    assert len(patient_history(patient, patient_id, str(db_path))) == 1


def test_hospital_dashboard_lists_only_consented_patients(tmp_path, monkeypatch):
    db_path = tmp_path / "hospital.sqlite3"
    password = secrets.token_urlsafe(16)
    create_seed_admin(
        name="Synthetic Admin",
        email="admin@example.test",
        password=password,
        db_path=str(db_path),
    )
    hospital_id = register_hospital(
        name="Synthetic Staff",
        email="hospital@example.test",
        password=password,
        hospital_name="Synthetic Hospital",
        address="Synthetic hospital address",
        registration_number="UI-HOSP-1",
        phone="0000000002",
        db_path=str(db_path),
    )
    joined_id = register_demo_patient(db_path, "joined@example.test", "Consent Patient", password)
    register_demo_patient(db_path, "private@example.test", "Private Patient", password)
    admin = authenticate("admin@example.test", password, str(db_path))
    code = approve_hospital(admin, hospital_id, str(db_path))
    joined = authenticate("joined@example.test", password, str(db_path))
    hospital = authenticate("hospital@example.test", password, str(db_path))
    link_demo_patient(
        hospital,
        code,
        joined,
        joined_id,
        db_path,
        "Consent Patient",
    )
    create_emergency_alert(joined, db_path=str(db_path))

    app = login(db_path, monkeypatch, "hospital@example.test", password)
    assert not app.exception, [str(error.value) for error in app.exception]
    rendered = "\n".join(
        [item.value for item in app.markdown]
        + [str(item.value) for item in app.dataframe]
    )
    assert "Consent Patient" in rendered
    assert "Private Patient" not in rendered
    assert any("needs help" in item.value for item in app.warning)


def test_linked_patient_demographic_fields_are_read_only(tmp_path, monkeypatch):
    db_path = tmp_path / "linked-patient.sqlite3"
    password = secrets.token_urlsafe(16)
    create_seed_admin(
        name="Synthetic Admin",
        email="admin@example.test",
        password=password,
        db_path=str(db_path),
    )
    hospital_id = register_hospital(
        name="Synthetic Staff",
        email="hospital@example.test",
        password=password,
        hospital_name="Linked Hospital",
        address="Synthetic hospital address",
        registration_number="UI-HOSP-LINKED",
        phone="0000000002",
        db_path=str(db_path),
    )
    patient_id = register_demo_patient(
        db_path, "linked@example.test", "Linked Patient", password
    )
    admin = authenticate("admin@example.test", password, str(db_path))
    code = approve_hospital(admin, hospital_id, str(db_path))
    hospital = authenticate("hospital@example.test", password, str(db_path))
    patient = authenticate("linked@example.test", password, str(db_path))
    link_demo_patient(
        hospital,
        code,
        patient,
        patient_id,
        db_path,
        "Linked Patient",
    )

    app = login(db_path, monkeypatch, "linked@example.test", password)
    assert app.text_input(key="manual_name").disabled
    assert app.selectbox(key="manual_sex").disabled
    assert app.number_input(key="manual_age").disabled
    assert app.text_input(key="manual_phone").disabled
    assert "From Linked Hospital" in app.text_input(key="manual_name").label
    assert any(
        "Report a mistake" in expander.label for expander in app.expander
    )
