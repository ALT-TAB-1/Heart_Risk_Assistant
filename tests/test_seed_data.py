import secrets

from heart_risk.auth import authenticate
from heart_risk.db import connect
from heart_risk.services import admin_overview, hospital_patients, patient_profile
from seed_data import seed_demo_data


def test_seed_script_creates_only_synthetic_demo_accounts_idempotently(tmp_path, monkeypatch):
    db_path = tmp_path / "seed.sqlite3"
    monkeypatch.setenv("HEART_RISK_DB", str(db_path))
    monkeypatch.setenv("SEED_ADMIN_EMAIL", "admin@example.test")
    monkeypatch.setenv("SEED_HOSPITAL_EMAIL", "hospital@example.test")
    monkeypatch.setenv("SEED_PATIENT_EMAIL", "patient@example.test")
    monkeypatch.setenv("SEED_PRIVATE_PATIENT_EMAIL", "patient.private@example.test")
    passwords = {
        "SEED_ADMIN_PASSWORD": secrets.token_urlsafe(16),
        "SEED_HOSPITAL_PASSWORD": secrets.token_urlsafe(16),
        "SEED_PATIENT_PASSWORD": secrets.token_urlsafe(16),
        "SEED_PRIVATE_PATIENT_PASSWORD": secrets.token_urlsafe(16),
    }
    for key, value in passwords.items():
        monkeypatch.setenv(key, value)

    seeded = seed_demo_data()
    repeated = seed_demo_data()
    assert seeded == repeated
    with connect(db_path) as connection:
        counts = {
            "users": connection.execute("SELECT COUNT(*) FROM users").fetchone()[0],
            "patients": connection.execute("SELECT COUNT(*) FROM patients").fetchone()[0],
            "hospitals": connection.execute("SELECT COUNT(*) FROM hospitals").fetchone()[0],
            "hospital_patients": connection.execute(
                "SELECT COUNT(*) FROM hospital_patients"
            ).fetchone()[0],
        }
    assert counts == {
        "users": 4,
        "patients": 2,
        "hospitals": 1,
        "hospital_patients": 1,
    }
    admin = authenticate(
        "admin@example.test", passwords["SEED_ADMIN_PASSWORD"], str(db_path)
    )
    assert admin_overview(admin, str(db_path))["patients"] == 2
    hospital = authenticate("hospital@example.test", passwords["SEED_HOSPITAL_PASSWORD"], str(db_path))
    assert len(hospital_patients(hospital, str(db_path))) == 1
    linked_patient = authenticate("patient@example.test", passwords["SEED_PATIENT_PASSWORD"], str(db_path))
    private_patient = authenticate(
        "patient.private@example.test",
        passwords["SEED_PRIVATE_PATIENT_PASSWORD"],
        str(db_path),
    )
    assert patient_profile(linked_patient, str(db_path))["consent_active"]
    assert not patient_profile(private_patient, str(db_path))["consent_active"]
