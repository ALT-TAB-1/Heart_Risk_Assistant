import io
import secrets
from datetime import date

import pdfplumber
import pytest
from PIL import Image

from heart_risk import documents
from heart_risk.auth import (
    authenticate,
    create_seed_admin,
    register_hospital,
    register_patient,
)
from heart_risk.documents import delete_upload, get_upload, store_upload
from heart_risk.reports import DISCLAIMER, generate_hospital_report
from heart_risk.services import (
    approve_hospital,
    join_hospital,
    register_hospital_patient_record,
    withdraw_consent,
)


def create_upload_png():
    output = io.BytesIO()
    Image.new("RGB", (4, 4), "white").save(output, format="PNG")
    return output.getvalue()


def setup_users(db_path):
    admin_password = secrets.token_urlsafe(16)
    hospital_password = secrets.token_urlsafe(16)
    patient_password = secrets.token_urlsafe(16)
    create_seed_admin(
        name="Demo Admin",
        email="admin@example.test",
        password=admin_password,
        db_path=str(db_path),
    )
    hospital_id = register_hospital(
        name="Demo Staff",
        email="hospital@example.test",
        password=hospital_password,
        hospital_name="Demo Hospital",
        address="Demo hospital address",
        registration_number="DEMO-HOSP-1",
        phone="0000000002",
        db_path=str(db_path),
    )
    patient_id = register_patient(
        name="Demo Patient",
        email="patient@example.test",
        password=patient_password,
        address="Demo patient address",
        age=45,
        sex="female",
        phone="0000000000",
        emergency_contact_name="Demo Contact",
        emergency_contact_phone="0000000001",
        db_path=str(db_path),
    )
    admin = authenticate("admin@example.test", admin_password, str(db_path))
    hospital = authenticate("hospital@example.test", hospital_password, str(db_path))
    patient = authenticate("patient@example.test", patient_password, str(db_path))
    code = approve_hospital(admin, hospital_id, str(db_path))
    hospital_patient_id = patient_id.upper()
    birth_date = f"{date.today().year - 45}-01-01"
    register_hospital_patient_record(
        hospital,
        hospital_patient_id=hospital_patient_id,
        full_name="Demo Patient",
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
    return hospital, patient, patient_id


def test_upload_access_requires_owner_or_current_hospital_consent(tmp_path, monkeypatch):
    db_path = tmp_path / "documents.sqlite3"
    monkeypatch.setattr(documents, "UPLOAD_ROOT", tmp_path / "private")
    hospital, patient, _ = setup_users(db_path)
    upload_id = store_upload(patient, "test.png", create_upload_png(), db_path=str(db_path))
    with pytest.raises(PermissionError):
        get_upload(hospital, upload_id, str(db_path))
    hospital_upload = store_upload(
        hospital, "hospital.png", create_upload_png(), patient["id"], str(db_path)
    )
    content, content_type = get_upload(hospital, hospital_upload, str(db_path))
    assert content == create_upload_png() and content_type == "image/png"

    withdraw_consent(patient, str(db_path))
    with pytest.raises(PermissionError):
        get_upload(hospital, hospital_upload, str(db_path))
    assert get_upload(patient, upload_id, str(db_path))[0] == content

    delete_upload(patient, upload_id, str(db_path))
    with pytest.raises(FileNotFoundError):
        get_upload(patient, upload_id, str(db_path))


def test_upload_rejects_bad_file_signatures_and_nonconsented_hospital(tmp_path, monkeypatch):
    db_path = tmp_path / "documents.sqlite3"
    monkeypatch.setattr(documents, "UPLOAD_ROOT", tmp_path / "private")
    hospital, patient, _ = setup_users(db_path)
    with pytest.raises(ValueError, match="valid PDF"):
        store_upload(patient, "fake.pdf", b"not a pdf", db_path=str(db_path))

    withdraw_consent(patient, str(db_path))
    with pytest.raises(PermissionError, match="consent"):
        store_upload(hospital, "test.png", create_upload_png(), patient["id"], str(db_path))


def test_generated_report_contains_confirmed_data_and_disclaimer():
    report = generate_hospital_report(
        patient={"id": "test-record", "name": "Demo Patient", "age": 45},
        values={"Systolic BP": "120 mmHg", "Total cholesterol": "190 mg/dL"},
        probability=0.18,
        factors=["age", "blood pressure"],
        follow_up=["Discuss the estimate with a healthcare professional."],
    )
    with pdfplumber.open(io.BytesIO(report)) as pdf:
        text = "\n".join(page.extract_text() or "" for page in pdf.pages)
    text = " ".join(text.split())
    assert "Demo Patient" in text
    assert "18.0%" in text
    assert "190 mg/dL" in text
    assert DISCLAIMER in text
