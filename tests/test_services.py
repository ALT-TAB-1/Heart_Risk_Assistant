import secrets
from datetime import date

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
    consent_history_for_patient,
    create_emergency_alert,
    create_hospital_correction_request,
    hospital_alerts,
    hospital_correction_requests,
    hospital_patients,
    hospital_summary,
    join_hospital,
    lookup_hospital_code,
    patient_history,
    pending_hospitals,
    register_hospital_patient_record,
    respond_to_alert,
    save_assessment,
    save_hospital_assessment,
    verify_hospital_record,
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


def add_hospital_record(hospital, hospital_id, patient_id, db_path, name="Demo Patient"):
    birth_date = f"{date.today().year - 45}-01-01"
    register_hospital_patient_record(
        hospital,
        hospital_patient_id=patient_id.upper(),
        full_name=name,
        sex="female",
        date_of_birth=birth_date,
        phone="0000000000",
        db_path=str(db_path),
    )
    return patient_id.upper(), birth_date


def link_patient(patient, code, hospital_record, db_path):
    hospital_patient_id, birth_date = hospital_record
    join_hospital(
        patient,
        code,
        True,
        str(db_path),
        hospital_patient_id=hospital_patient_id,
        date_of_birth=birth_date,
    )


def test_consent_controls_hospital_visibility_and_is_withdrawable(tmp_path):
    db_path = tmp_path / "services.sqlite3"
    admin, hospital, patient, hospital_id, patient_id = setup_users(db_path)

    assert pending_hospitals(admin, str(db_path))[0]["user_id"] == hospital_id
    with pytest.raises(PermissionError):
        hospital_patients(hospital, str(db_path))
    code = approve_hospital(admin, hospital_id, str(db_path))
    hospital_record = add_hospital_record(hospital, hospital_id, patient_id, db_path)
    with pytest.raises(ValueError, match="Explicit consent"):
        join_hospital(
            patient,
            code,
            False,
            str(db_path),
            hospital_patient_id=hospital_record[0],
            date_of_birth=hospital_record[1],
        )
    link_patient(patient, code, hospital_record, db_path)
    save_assessment(patient, {"age": 45}, 0.2, ["age"], str(db_path))

    assert [row["id"] for row in hospital_patients(hospital, str(db_path))] == [patient_id]
    shared_history = patient_history(hospital, patient_id, str(db_path))
    assert len(shared_history) == 1
    assert "values_json" not in shared_history[0]
    assert "factors_json" not in shared_history[0]
    assert "values_json" in patient_history(patient, patient_id, str(db_path))[0]
    request_id = create_hospital_correction_request(
        patient, "Please check the spelling of my name.", str(db_path)
    )
    assert hospital_correction_requests(hospital, str(db_path))[0]["id"] == request_id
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
    assert hospital_correction_requests(hospital, str(db_path)) == []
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
    with connect(db_path) as connection:
        patient_actions = [
            row["action"]
            for row in connection.execute(
                "SELECT action FROM access_logs WHERE actor_id = ?", (patient["id"],)
            )
        ]
    assert "hospital_prefill_record_fetched" in patient_actions
    assert "request_hospital_record_correction" in patient_actions
    assert "withdraw_consent" in patient_actions
    history = consent_history_for_patient(patient, str(db_path))
    assert history[0]["consent_given"] == 0
    assert history[0]["shared_fields"] == []
    assert history[1]["shared_fields"] == [
        "name",
        "sex",
        "age",
        "phone",
        "risk_results",
    ]


def test_hospital_record_verification_returns_no_data_on_wrong_id_or_dob(tmp_path):
    db_path = tmp_path / "verification.sqlite3"
    admin, hospital, patient, hospital_id, patient_id = setup_users(db_path)
    code = approve_hospital(admin, hospital_id, str(db_path))
    record = add_hospital_record(hospital, hospital_id, patient_id, db_path)
    assert lookup_hospital_code(patient, code, str(db_path))["hospital_name"] == "Demo Hospital"

    with pytest.raises(ValueError, match="could not verify"):
        verify_hospital_record(patient, code, "WRONG-ID", record[1], str(db_path))
    wrong_date = f"{date.today().year - 44}-01-01"
    with pytest.raises(ValueError, match="could not verify"):
        verify_hospital_record(patient, code, record[0], wrong_date, str(db_path))

    verified = verify_hospital_record(patient, code, record[0], record[1], str(db_path))
    assert verified["name"] == "Demo Patient"
    assert verified["age"] == 45
    with connect(db_path) as connection:
        actions = [
            row["action"]
            for row in connection.execute(
                "SELECT action FROM access_logs WHERE actor_id = ?", (patient["id"],)
            )
        ]
    assert actions.count("hospital_prefill_verification_failed") == 2
    assert actions.count("hospital_prefill_record_fetched") == 1


def test_emergency_alert_is_hospital_scoped_and_can_be_accepted(tmp_path):
    db_path = tmp_path / "services.sqlite3"
    admin, hospital, patient, hospital_id, patient_id = setup_users(db_path)
    code = approve_hospital(admin, hospital_id, str(db_path))
    with pytest.raises(PermissionError):
        create_emergency_alert(patient, db_path=str(db_path))
    link_patient(patient, code, add_hospital_record(hospital, hospital_id, patient_id, db_path), db_path)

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

    link_patient(patient, code, add_hospital_record(hospital, hospital_id, patient_id, db_path), db_path)
    save_hospital_assessment(hospital, patient_id, {"age": 45}, 0.15, [], str(db_path))
    assert len(patient_history(patient, patient_id, str(db_path))) == 1
