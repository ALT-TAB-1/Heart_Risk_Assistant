import secrets

import pytest

from heart_risk.auth import (
    authenticate,
    create_seed_admin,
    register_hospital,
    register_patient,
)
from heart_risk.db import connect
from heart_risk.services import (
    admin_overview,
    approve_hospital,
    create_emergency_alert,
    hospital_alerts,
    hospital_patients,
    hospital_summary,
    join_hospital,
    patient_history,
    pending_hospitals,
    respond_to_alert,
    save_assessment,
    save_hospital_assessment,
    withdraw_consent,
)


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
    return (
        authenticate("admin@example.test", admin_password, str(db_path)),
        authenticate("hospital@example.test", hospital_password, str(db_path)),
        authenticate("patient@example.test", patient_password, str(db_path)),
        hospital_id,
        patient_id,
    )


def test_consent_controls_hospital_visibility_and_is_withdrawable(tmp_path):
    db_path = tmp_path / "services.sqlite3"
    admin, hospital, patient, hospital_id, patient_id = setup_users(db_path)

    assert pending_hospitals(admin, str(db_path))[0]["user_id"] == hospital_id
    with pytest.raises(PermissionError):
        hospital_patients(hospital, str(db_path))
    code = approve_hospital(admin, hospital_id, str(db_path))
    with pytest.raises(ValueError, match="Explicit consent"):
        join_hospital(patient, code, False, str(db_path))
    join_hospital(patient, code, True, str(db_path))
    save_assessment(patient, {"age": 45}, 0.2, ["age"], str(db_path))

    assert [row["id"] for row in hospital_patients(hospital, str(db_path))] == [patient_id]
    assert len(patient_history(hospital, patient_id, str(db_path))) == 1
    assert hospital_summary(
        hospital,
        str(db_path),
        risk_thresholds={"moderate": 0.08, "high": 0.14},
    ) == {
        "total": 1,
        "low": 0,
        "moderate": 0,
        "high": 1,
        "not_updated_30_days": 0,
    }
    with pytest.raises(PermissionError):
        patient_history(hospital, "some-other-patient", str(db_path))

    withdraw_consent(patient, str(db_path))
    assert hospital_patients(hospital, str(db_path)) == []
    with pytest.raises(PermissionError, match="consent"):
        patient_history(hospital, patient_id, str(db_path))
    with connect(db_path) as connection:
        actions = [
            row["action"]
            for row in connection.execute(
                "SELECT action FROM access_logs WHERE actor_id = ?",
                (hospital["id"],),
            )
        ]
    assert "read_patient_history" in actions


def test_emergency_alert_is_hospital_scoped_and_can_be_accepted(tmp_path):
    db_path = tmp_path / "services.sqlite3"
    admin, hospital, patient, hospital_id, patient_id = setup_users(db_path)
    code = approve_hospital(admin, hospital_id, str(db_path))
    with pytest.raises(PermissionError):
        create_emergency_alert(patient, db_path=str(db_path))
    join_hospital(patient, code, True, str(db_path))

    alert_id = create_emergency_alert(patient, 17.4, 78.5, str(db_path))
    alerts = hospital_alerts(hospital, str(db_path))
    assert len(alerts) == 1
    assert alerts[0]["id"] == alert_id
    assert alerts[0]["patient_id"] == patient_id
    respond_to_alert(hospital, alert_id, str(db_path))
    assert hospital_alerts(hospital, str(db_path))[0]["status"] == "responding"
    with pytest.raises(ValueError, match="already accepted"):
        respond_to_alert(hospital, alert_id, str(db_path))

    assert admin_overview(admin, str(db_path)) == {
        "patients": 1,
        "pending_hospitals": 0,
        "approved_hospitals": 1,
        "rejected_hospitals": 0,
    }


def test_hospital_assessment_requires_and_uses_current_consent(tmp_path):
    db_path = tmp_path / "services.sqlite3"
    admin, hospital, patient, hospital_id, patient_id = setup_users(db_path)
    code = approve_hospital(admin, hospital_id, str(db_path))
    with pytest.raises(PermissionError, match="consent"):
        save_hospital_assessment(hospital, patient_id, {"age": 45}, 0.15, [], str(db_path))

    join_hospital(patient, code, True, str(db_path))
    save_hospital_assessment(hospital, patient_id, {"age": 45}, 0.15, [], str(db_path))
    assert len(patient_history(patient, patient_id, str(db_path))) == 1
