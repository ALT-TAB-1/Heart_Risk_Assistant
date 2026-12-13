"""Role-checked patient, hospital, consent, assessment, and alert operations."""

from __future__ import annotations

import json
import secrets
import sqlite3
import uuid
from datetime import date, datetime, timezone
from typing import Any

from heart_risk.db import connect, initialize_db
from heart_risk.risk import risk_level

SHARED_FIELDS = ("name", "sex", "age", "phone", "risk_results")
_SHARED_FIELDS_JSON = json.dumps(SHARED_FIELDS)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _actor(user: dict[str, Any] | None, roles: set[str], db_path: str | None) -> sqlite3.Row:
    if not user or not isinstance(user.get("id"), str):
        raise PermissionError("Authentication is required")
    with connect(db_path) as connection:
        actor = connection.execute(
            "SELECT id, role, is_active FROM users WHERE id = ?", (user["id"],)
        ).fetchone()
    if actor is None or not actor["is_active"] or actor["role"] not in roles:
        raise PermissionError("You do not have permission to perform this action")
    return actor


def _approved_hospital(user: dict[str, Any] | None, db_path: str | None) -> sqlite3.Row:
    actor = _actor(user, {"hospital"}, db_path)
    with connect(db_path) as connection:
        hospital = connection.execute(
            "SELECT * FROM hospitals WHERE user_id = ? AND status = 'approved'",
            (actor["id"],),
        ).fetchone()
    if hospital is None:
        raise PermissionError("Hospital registration is pending admin approval")
    return hospital


def _log(connection: sqlite3.Connection, actor_id: str, action: str, subject_id: str | None) -> None:
    connection.execute(
        "INSERT INTO access_logs (actor_id, action, subject_id, created_at) VALUES (?, ?, ?, ?)",
        (actor_id, action, subject_id, _now()),
    )


def _has_consent(
    connection: sqlite3.Connection,
    patient_id: str,
    hospital_id: str,
    required_fields: tuple[str, ...] = SHARED_FIELDS,
) -> bool:
    patient = connection.execute(
        "SELECT joined_hospital_id FROM patients WHERE user_id = ?", (patient_id,)
    ).fetchone()
    if patient is None or patient["joined_hospital_id"] != hospital_id:
        return False
    latest = connection.execute(
        """SELECT consent_given, shared_fields_json FROM consent_history
           WHERE patient_id = ? AND hospital_id = ?
           ORDER BY id DESC LIMIT 1""",
        (patient_id, hospital_id),
    ).fetchone()
    if latest is None or not latest["consent_given"]:
        return False
    return set(required_fields) <= set(json.loads(latest["shared_fields_json"]))


def _age_from_date_of_birth(date_of_birth: str) -> int:
    birth_date = date.fromisoformat(date_of_birth)
    today = date.today()
    return today.year - birth_date.year - (
        (today.month, today.day) < (birth_date.month, birth_date.day)
    )


def lookup_hospital_code(
    patient: dict[str, Any] | None,
    hospital_code: str,
    db_path: str | None = None,
) -> dict[str, str]:
    actor = _actor(patient, {"patient"}, db_path)
    with connect(db_path) as connection:
        hospital = connection.execute(
            """SELECT user_id, hospital_name FROM hospitals
               WHERE hospital_code = ? AND status = 'approved'""",
            (hospital_code.strip().upper(),),
        ).fetchone()
        _log(
            connection,
            actor["id"],
            "hospital_code_lookup_succeeded" if hospital else "hospital_code_lookup_failed",
            hospital["user_id"] if hospital else None,
        )
    if hospital is None:
        raise ValueError("Hospital code is invalid or not approved")
    return {"hospital_id": hospital["user_id"], "hospital_name": hospital["hospital_name"]}


def verify_hospital_record(
    patient: dict[str, Any] | None,
    hospital_code: str,
    hospital_patient_id: str,
    date_of_birth: str,
    db_path: str | None = None,
) -> dict[str, Any]:
    actor = _actor(patient, {"patient"}, db_path)
    try:
        supplied_birth_date = date.fromisoformat(date_of_birth).isoformat()
    except (TypeError, ValueError):
        supplied_birth_date = ""

    verification_error = False
    with connect(db_path) as connection:
        hospital = connection.execute(
            """SELECT user_id, hospital_name FROM hospitals
               WHERE hospital_code = ? AND status = 'approved'""",
            (hospital_code.strip().upper(),),
        ).fetchone()
        record = None
        if hospital and hospital_patient_id.strip():
            record = connection.execute(
                """SELECT id, hospital_id, hospital_patient_id, full_name, sex,
                          date_of_birth, phone
                   FROM hospital_patients
                   WHERE hospital_id = ? AND hospital_patient_id = ?""",
                (hospital["user_id"], hospital_patient_id.strip().upper()),
            ).fetchone()
        valid = (
            record is not None
            and bool(supplied_birth_date)
            and record["date_of_birth"] == supplied_birth_date
        )
        if valid:
            age = _age_from_date_of_birth(record["date_of_birth"])
            valid = 18 <= age <= 100
        _log(
            connection,
            actor["id"],
            "hospital_prefill_record_fetched" if valid else "hospital_prefill_verification_failed",
            hospital["user_id"] if hospital else None,
        )
        verification_error = not valid
        if valid:
            result = {
                "record_id": record["id"],
                "hospital_id": record["hospital_id"],
                "hospital_name": hospital["hospital_name"],
                "hospital_patient_id": record["hospital_patient_id"],
                "name": record["full_name"],
                "sex": record["sex"],
                "age": age,
                "date_of_birth": record["date_of_birth"],
                "phone": record["phone"],
            }
    if verification_error:
        raise ValueError("We could not verify that hospital record. Check the ID and date of birth.")
    return result


def register_hospital_patient_record(
    hospital_user: dict[str, Any] | None,
    *,
    hospital_patient_id: str,
    full_name: str,
    sex: str,
    date_of_birth: str,
    phone: str,
    db_path: str | None = None,
) -> str:
    hospital = _approved_hospital(hospital_user, db_path)
    if not hospital_patient_id.strip() or not full_name.strip() or not phone.strip():
        raise ValueError("Hospital patient ID, full name, and phone are required")
    if sex not in {"female", "male", "other", "prefer_not_to_say"}:
        raise ValueError("Choose a valid sex option")
    try:
        normalized_birth_date = date.fromisoformat(date_of_birth).isoformat()
        age = _age_from_date_of_birth(normalized_birth_date)
    except (TypeError, ValueError) as exc:
        raise ValueError("Date of birth must use YYYY-MM-DD") from exc
    if not 18 <= age <= 100:
        raise ValueError("Hospital prefill is available only for adults aged 18 to 100")

    record_id = uuid.uuid4().hex
    with connect(db_path) as connection:
        connection.execute(
            """INSERT INTO hospital_patients
               (id, hospital_id, hospital_patient_id, full_name, sex, date_of_birth, phone)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                record_id,
                hospital["user_id"],
                hospital_patient_id.strip().upper(),
                full_name.strip(),
                sex,
                normalized_birth_date,
                phone.strip(),
            ),
        )
        _log(connection, hospital["user_id"], "create_hospital_patient_record", record_id)
    return record_id


def approve_hospital(
    admin: dict[str, Any] | None, hospital_user_id: str, db_path: str | None = None
) -> str:
    actor = _actor(admin, {"admin"}, db_path)
    initialize_db(db_path)
    with connect(db_path) as connection:
        row = connection.execute(
            "SELECT status FROM hospitals WHERE user_id = ?", (hospital_user_id,)
        ).fetchone()
        if row is None or row["status"] != "pending":
            raise ValueError("Only a pending hospital can be approved")
        code = f"HR-{secrets.token_hex(4).upper()}"
        connection.execute(
            """UPDATE hospitals SET status = 'approved', hospital_code = ?
               WHERE user_id = ? AND status = 'pending'""",
            (code, hospital_user_id),
        )
        _log(connection, actor["id"], "approve_hospital", hospital_user_id)
    return code


def reject_hospital(
    admin: dict[str, Any] | None, hospital_user_id: str, db_path: str | None = None
) -> None:
    actor = _actor(admin, {"admin"}, db_path)
    with connect(db_path) as connection:
        result = connection.execute(
            """UPDATE hospitals SET status = 'rejected', hospital_code = NULL
               WHERE user_id = ? AND status = 'pending'""",
            (hospital_user_id,),
        )
        if result.rowcount != 1:
            raise ValueError("Only a pending hospital can be rejected")
        _log(connection, actor["id"], "reject_hospital", hospital_user_id)


def join_hospital(
    patient: dict[str, Any] | None,
    hospital_code: str,
    consent_given: bool,
    db_path: str | None = None,
    *,
    hospital_patient_id: str | None = None,
    date_of_birth: str | None = None,
) -> None:
    actor = _actor(patient, {"patient"}, db_path)
    if consent_given is not True:
        raise ValueError("Explicit consent to the listed fields is required to join a hospital")
    if not hospital_patient_id or not date_of_birth:
        raise ValueError("Verify the hospital patient ID and date of birth before joining")
    try:
        supplied_birth_date = date.fromisoformat(date_of_birth).isoformat()
    except ValueError as exc:
        raise ValueError("Date of birth must use YYYY-MM-DD") from exc
    verification_error = False
    with connect(db_path) as connection:
        hospital = connection.execute(
            """SELECT user_id, hospital_name FROM hospitals
               WHERE hospital_code = ? AND status = 'approved'""",
            (hospital_code.strip().upper(),),
        ).fetchone()
        record = None
        if hospital:
            record = connection.execute(
                """SELECT id, hospital_id, hospital_patient_id, full_name, sex,
                          date_of_birth, phone
                   FROM hospital_patients
                   WHERE hospital_id = ? AND hospital_patient_id = ?""",
                (hospital["user_id"], hospital_patient_id.strip().upper()),
            ).fetchone()
        if record is None or record["date_of_birth"] != supplied_birth_date:
            _log(
                connection,
                actor["id"],
                "hospital_prefill_verification_failed",
                hospital["user_id"] if hospital else None,
            )
            verification_error = True
        else:
            age = _age_from_date_of_birth(record["date_of_birth"])
            if not 18 <= age <= 100:
                _log(
                    connection,
                    actor["id"],
                    "hospital_prefill_verification_failed",
                    hospital["user_id"],
                )
                verification_error = True
        if not verification_error:
            existing = connection.execute(
                """SELECT joined_hospital_id FROM patients WHERE user_id = ?""",
                (actor["id"],),
            ).fetchone()
            if existing is None:
                raise ValueError("Patient profile was not found")
            old_hospital = existing["joined_hospital_id"]
            if old_hospital and old_hospital != hospital["user_id"]:
                connection.execute(
                    """INSERT INTO consent_history
                       (patient_id, hospital_id, consent_given, shared_fields_json, changed_at)
                       VALUES (?, ?, 0, '[]', ?)""",
                    (actor["id"], old_hospital, _now()),
                )
                _log(connection, actor["id"], "withdraw_consent", old_hospital)
            connection.execute(
                """UPDATE users SET name = ? WHERE id = ?""",
                (record["full_name"], actor["id"]),
            )
            connection.execute(
                """UPDATE patients
                   SET age = ?, sex = ?, phone = ?, joined_hospital_id = ?,
                       hospital_record_id = ?
                   WHERE user_id = ?""",
                (age, record["sex"], record["phone"], hospital["user_id"], record["id"], actor["id"]),
            )
            connection.execute(
                """INSERT INTO consent_history
                   (patient_id, hospital_id, consent_given, shared_fields_json, changed_at)
                   VALUES (?, ?, 1, ?, ?)""",
                (actor["id"], hospital["user_id"], _SHARED_FIELDS_JSON, _now()),
            )
            _log(connection, actor["id"], "hospital_prefill_record_fetched", hospital["user_id"])
            _log(connection, actor["id"], "join_hospital_with_consent", hospital["user_id"])
    if verification_error:
        raise ValueError("We could not verify that hospital record. Check the ID and date of birth.")


def withdraw_consent(patient: dict[str, Any] | None, db_path: str | None = None) -> None:
    actor = _actor(patient, {"patient"}, db_path)
    with connect(db_path) as connection:
        profile = connection.execute(
            "SELECT joined_hospital_id FROM patients WHERE user_id = ?", (actor["id"],)
        ).fetchone()
        if profile is None or profile["joined_hospital_id"] is None:
            return
        hospital_id = profile["joined_hospital_id"]
        connection.execute(
            """INSERT INTO consent_history
               (patient_id, hospital_id, consent_given, shared_fields_json, changed_at)
               VALUES (?, ?, 0, '[]', ?)""",
            (actor["id"], hospital_id, _now()),
        )
        connection.execute(
            """UPDATE patients
               SET joined_hospital_id = NULL, hospital_record_id = NULL
               WHERE user_id = ?""",
            (actor["id"],),
        )
        _log(connection, actor["id"], "withdraw_consent", hospital_id)


def hospital_patients(
    hospital_user: dict[str, Any] | None, db_path: str | None = None
) -> list[dict[str, Any]]:
    hospital = _approved_hospital(hospital_user, db_path)
    with connect(db_path) as connection:
        rows = connection.execute(
            """SELECT u.id, u.name, p.age, p.sex, p.phone, p.created_at,
                      (SELECT a.risk_probability FROM assessments a
                       WHERE a.patient_id = p.user_id
                       ORDER BY a.created_at DESC LIMIT 1) AS risk_probability,
                      (SELECT a.created_at FROM assessments a
                       WHERE a.patient_id = p.user_id
                       ORDER BY a.created_at DESC LIMIT 1) AS last_assessment
               FROM patients p JOIN users u ON u.id = p.user_id
               WHERE p.joined_hospital_id = ?
               ORDER BY u.name""",
            (hospital["user_id"],),
        ).fetchall()
        _log(connection, hospital["user_id"], "list_consented_patients", None)
        return [dict(row) for row in rows if _has_consent(connection, row["id"], hospital["user_id"])]


def hospital_summary(
    hospital_user: dict[str, Any] | None,
    db_path: str | None = None,
    *,
    risk_thresholds: dict[str, float],
) -> dict[str, int]:
    patients = hospital_patients(hospital_user, db_path)
    now = datetime.now(timezone.utc)
    summary = {"total": len(patients), "low": 0, "moderate": 0, "high": 0, "not_updated_30_days": 0}
    for patient in patients:
        probability = patient["risk_probability"]
        if probability is not None:
            summary[risk_level(probability, risk_thresholds).lower()] += 1
        last_updated = patient["last_assessment"]
        if not last_updated:
            summary["not_updated_30_days"] += 1
        else:
            updated = datetime.fromisoformat(last_updated)
            if (now - updated).days > 30:
                summary["not_updated_30_days"] += 1
    return summary


def patient_profile(
    patient: dict[str, Any] | None, db_path: str | None = None
) -> dict[str, Any]:
    actor = _actor(patient, {"patient"}, db_path)
    with connect(db_path) as connection:
        row = connection.execute(
            """SELECT u.id, u.name, u.email, p.address, p.age, p.sex, p.phone,
                      p.emergency_contact_name, p.emergency_contact_phone,
                      p.joined_hospital_id, p.hospital_record_id,
                      h.hospital_name, h.hospital_code,
                      hp.full_name AS hospital_full_name,
                      hp.sex AS hospital_sex,
                      hp.date_of_birth AS hospital_date_of_birth,
                      hp.phone AS hospital_phone
               FROM users u JOIN patients p ON p.user_id = u.id
               LEFT JOIN hospitals h ON h.user_id = p.joined_hospital_id
               LEFT JOIN hospital_patients hp ON hp.id = p.hospital_record_id
               WHERE u.id = ?""",
            (actor["id"],),
        ).fetchone()
        if row is None:
            raise ValueError("Patient profile was not found")
        result = dict(row)
        result["consent_active"] = bool(
            result["joined_hospital_id"]
            and _has_consent(
                connection, actor["id"], result["joined_hospital_id"]
            )
        )
        result["hospital_age"] = (
            _age_from_date_of_birth(result["hospital_date_of_birth"])
            if result["consent_active"] and result["hospital_date_of_birth"]
            else None
        )
        _log(connection, actor["id"], "read_own_profile", actor["id"])
    return result


def update_patient_demographics(
    patient: dict[str, Any] | None,
    *,
    name: str,
    age: int,
    sex: str,
    phone: str,
    db_path: str | None = None,
) -> None:
    actor = _actor(patient, {"patient"}, db_path)
    if not name.strip() or len(name.strip()) > 120 or not phone.strip():
        raise ValueError("Name and phone are required")
    if isinstance(age, bool) or not isinstance(age, int) or not 18 <= age <= 100:
        raise ValueError("Age must be between 18 and 100")
    if sex not in {"female", "male", "other", "prefer_not_to_say"}:
        raise ValueError("Choose a valid sex option")

    with connect(db_path) as connection:
        profile = connection.execute(
            "SELECT joined_hospital_id FROM patients WHERE user_id = ?",
            (actor["id"],),
        ).fetchone()
        if profile is None:
            raise ValueError("Patient profile was not found")
        hospital_id = profile["joined_hospital_id"]
        if hospital_id and _has_consent(connection, actor["id"], hospital_id):
            raise PermissionError("Hospital-prefilled profile fields cannot be edited directly")
        if hospital_id:
            connection.execute(
                """INSERT INTO consent_history
                   (patient_id, hospital_id, consent_given, shared_fields_json, changed_at)
                   VALUES (?, ?, 0, '[]', ?)""",
                (actor["id"], hospital_id, _now()),
            )
            connection.execute(
                """UPDATE patients
                   SET joined_hospital_id = NULL, hospital_record_id = NULL
                   WHERE user_id = ?""",
                (actor["id"],),
            )
            _log(connection, actor["id"], "withdraw_consent", hospital_id)
        connection.execute("UPDATE users SET name = ? WHERE id = ?", (name.strip(), actor["id"]))
        connection.execute(
            "UPDATE patients SET age = ?, sex = ?, phone = ? WHERE user_id = ?",
            (age, sex, phone.strip(), actor["id"]),
        )
        _log(connection, actor["id"], "update_own_demographics", actor["id"])


def hospital_profile(
    hospital_user: dict[str, Any] | None, db_path: str | None = None
) -> dict[str, Any]:
    actor = _actor(hospital_user, {"hospital"}, db_path)
    with connect(db_path) as connection:
        row = connection.execute(
            """SELECT u.id, u.name, u.email, h.hospital_name, h.address,
                      h.registration_number, h.phone, h.latitude, h.longitude,
                      h.status, h.hospital_code
               FROM users u JOIN hospitals h ON h.user_id = u.id
               WHERE u.id = ?""",
            (actor["id"],),
        ).fetchone()
    if row is None:
        raise ValueError("Hospital profile was not found")
    return dict(row)


def consent_history_for_patient(
    patient: dict[str, Any] | None, db_path: str | None = None
) -> list[dict[str, Any]]:
    actor = _actor(patient, {"patient"}, db_path)
    with connect(db_path) as connection:
        rows = connection.execute(
            """SELECT h.hospital_name, c.consent_given, c.shared_fields_json,
                      c.changed_at
               FROM consent_history c
               JOIN hospitals h ON h.user_id = c.hospital_id
               WHERE c.patient_id = ? ORDER BY c.id DESC""",
            (actor["id"],),
        ).fetchall()
        history = []
        for row in rows:
            entry = dict(row)
            entry["shared_fields"] = json.loads(entry.pop("shared_fields_json"))
            history.append(entry)
        return history


def create_hospital_correction_request(
    patient: dict[str, Any] | None,
    details: str,
    db_path: str | None = None,
) -> str:
    actor = _actor(patient, {"patient"}, db_path)
    message = details.strip()
    if not 3 <= len(message) <= 1000:
        raise ValueError("Describe the correction in 3 to 1000 characters")
    request_id = uuid.uuid4().hex
    with connect(db_path) as connection:
        profile = connection.execute(
            """SELECT joined_hospital_id FROM patients WHERE user_id = ?""",
            (actor["id"],),
        ).fetchone()
        hospital_id = profile["joined_hospital_id"] if profile else None
        if not hospital_id or not _has_consent(connection, actor["id"], hospital_id):
            raise PermissionError("Current hospital consent is required to send a correction request")
        connection.execute(
            """INSERT INTO correction_requests
               (id, patient_id, hospital_id, details, created_at)
               VALUES (?, ?, ?, ?, ?)""",
            (request_id, actor["id"], hospital_id, message, _now()),
        )
        _log(connection, actor["id"], "request_hospital_record_correction", actor["id"])
    return request_id


def hospital_correction_requests(
    hospital_user: dict[str, Any] | None, db_path: str | None = None
) -> list[dict[str, Any]]:
    hospital = _approved_hospital(hospital_user, db_path)
    with connect(db_path) as connection:
        rows = connection.execute(
            """SELECT cr.id, cr.patient_id, u.name AS patient_name,
                      cr.details, cr.created_at
               FROM correction_requests cr
               JOIN users u ON u.id = cr.patient_id
               WHERE cr.hospital_id = ? AND cr.status = 'pending'
               ORDER BY cr.created_at""",
            (hospital["user_id"],),
        ).fetchall()
        requests = [
            dict(row)
            for row in rows
            if _has_consent(connection, row["patient_id"], hospital["user_id"])
        ]
        _log(connection, hospital["user_id"], "read_correction_requests", None)
        return requests


def patient_history(
    actor_user: dict[str, Any] | None,
    patient_id: str,
    db_path: str | None = None,
) -> list[dict[str, Any]]:
    actor = _actor(actor_user, {"patient", "hospital"}, db_path)
    with connect(db_path) as connection:
        if actor["role"] == "patient" and actor["id"] != patient_id:
            raise PermissionError("Patients may only view their own records")
        if actor["role"] == "hospital":
            if not _has_consent(connection, patient_id, actor["id"]):
                raise PermissionError("Current patient consent is required")
            approval = connection.execute(
                "SELECT 1 FROM hospitals WHERE user_id = ? AND status = 'approved'",
                (actor["id"],),
            ).fetchone()
            if approval is None:
                raise PermissionError("Hospital registration is pending admin approval")
        if actor["role"] == "hospital":
            rows = connection.execute(
                """SELECT id, risk_probability, created_at
                   FROM assessments WHERE patient_id = ? ORDER BY created_at""",
                (patient_id,),
            ).fetchall()
        else:
            rows = connection.execute(
                """SELECT id, values_json, risk_probability, factors_json, created_at
                   FROM assessments WHERE patient_id = ? ORDER BY created_at""",
                (patient_id,),
            ).fetchall()
        _log(connection, actor["id"], "read_patient_history", patient_id)
        return [dict(row) for row in rows]


def patient_documents(
    actor_user: dict[str, Any] | None,
    patient_id: str | None = None,
    db_path: str | None = None,
) -> list[dict[str, Any]]:
    actor = _actor(actor_user, {"patient", "hospital"}, db_path)
    record_id = patient_id or actor["id"]
    with connect(db_path) as connection:
        if actor["role"] == "patient" and record_id != actor["id"]:
            raise PermissionError("Patients may only view their own documents")
        if actor["role"] == "hospital":
            hospital = connection.execute(
                "SELECT status FROM hospitals WHERE user_id = ?", (actor["id"],)
            ).fetchone()
            if hospital is None or hospital["status"] != "approved":
                raise PermissionError("Hospital registration is pending admin approval")
            if not _has_consent(connection, record_id, actor["id"]):
                raise PermissionError("Current patient consent is required")
        rows = connection.execute(
            """SELECT id, content_type, file_size, created_at
               FROM documents
               WHERE patient_id = ? AND deleted_at IS NULL
                 AND (? = 'patient' OR uploaded_by = ?)
               ORDER BY created_at DESC""",
            (record_id, actor["role"], actor["id"]),
        ).fetchall()
        _log(connection, actor["id"], "list_patient_documents", record_id)
        return [dict(row) for row in rows]


def save_assessment(
    patient: dict[str, Any] | None,
    values: dict[str, Any],
    probability: float,
    factors: list[str],
    db_path: str | None = None,
) -> str:
    actor = _actor(patient, {"patient"}, db_path)
    if not 0 <= probability <= 1:
        raise ValueError("Risk probability must be between 0 and 1")
    initialize_db(db_path)
    assessment_id = uuid.uuid4().hex
    with connect(db_path) as connection:
        connection.execute(
            """INSERT INTO assessments
               (id, patient_id, values_json, risk_probability, factors_json, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                assessment_id,
                actor["id"],
                json.dumps(values, allow_nan=False),
                probability,
                json.dumps(factors),
                _now(),
            ),
        )
        _log(connection, actor["id"], "save_assessment", assessment_id)
    return assessment_id


def save_hospital_assessment(
    hospital_user: dict[str, Any] | None,
    patient_id: str,
    values: dict[str, Any],
    probability: float,
    factors: list[str],
    db_path: str | None = None,
) -> str:
    hospital = _approved_hospital(hospital_user, db_path)
    if not 0 <= probability <= 1:
        raise ValueError("Risk probability must be between 0 and 1")
    assessment_id = uuid.uuid4().hex
    with connect(db_path) as connection:
        if not _has_consent(connection, patient_id, hospital["user_id"]):
            raise PermissionError("Current patient consent is required")
        connection.execute(
            """INSERT INTO assessments
               (id, patient_id, values_json, risk_probability, factors_json, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                assessment_id,
                patient_id,
                json.dumps(values, allow_nan=False),
                probability,
                json.dumps(factors),
                _now(),
            ),
        )
        _log(connection, hospital["user_id"], "save_hospital_assessment", assessment_id)
    return assessment_id


def create_emergency_alert(
    patient: dict[str, Any] | None,
    latitude: float | None = None,
    longitude: float | None = None,
    db_path: str | None = None,
) -> str:
    actor = _actor(patient, {"patient"}, db_path)
    if (latitude is None) != (longitude is None):
        raise ValueError("Both location coordinates must be provided together")
    if latitude is not None and not -90 <= latitude <= 90:
        raise ValueError("Latitude is out of range")
    if longitude is not None and not -180 <= longitude <= 180:
        raise ValueError("Longitude is out of range")
    alert_id = uuid.uuid4().hex
    with connect(db_path) as connection:
        profile = connection.execute(
            "SELECT joined_hospital_id FROM patients WHERE user_id = ?", (actor["id"],)
        ).fetchone()
        hospital_id = profile["joined_hospital_id"] if profile else None
        if not hospital_id or not _has_consent(connection, actor["id"], hospital_id):
            raise PermissionError("Join an approved hospital and consent before sending an alert")
        approval = connection.execute(
            "SELECT 1 FROM hospitals WHERE user_id = ? AND status = 'approved'",
            (hospital_id,),
        ).fetchone()
        if approval is None:
            raise PermissionError("The joined hospital is not approved")
        connection.execute(
            """INSERT INTO alerts
               (id, patient_id, hospital_id, latitude, longitude, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (alert_id, actor["id"], hospital_id, latitude, longitude, _now()),
        )
        _log(connection, actor["id"], "create_emergency_alert", alert_id)
    return alert_id


def hospital_alerts(
    hospital_user: dict[str, Any] | None, db_path: str | None = None
) -> list[dict[str, Any]]:
    hospital = _approved_hospital(hospital_user, db_path)
    with connect(db_path) as connection:
        rows = connection.execute(
            """SELECT a.id, a.patient_id, u.name AS patient_name, p.phone,
                      p.emergency_contact_name, p.emergency_contact_phone,
                      a.latitude, a.longitude, a.status, a.created_at
               FROM alerts a
               JOIN users u ON u.id = a.patient_id
               JOIN patients p ON p.user_id = a.patient_id
               WHERE a.hospital_id = ? AND a.status != 'closed'
               ORDER BY a.created_at DESC""",
            (hospital["user_id"],),
        ).fetchall()
        _log(connection, hospital["user_id"], "read_hospital_alerts", None)
        return [dict(row) for row in rows]


def respond_to_alert(
    hospital_user: dict[str, Any] | None,
    alert_id: str,
    db_path: str | None = None,
) -> None:
    hospital = _approved_hospital(hospital_user, db_path)
    with connect(db_path) as connection:
        result = connection.execute(
            """UPDATE alerts SET status = 'responding', responded_at = ?
               WHERE id = ? AND hospital_id = ? AND status = 'new'""",
            (_now(), alert_id, hospital["user_id"]),
        )
        if result.rowcount != 1:
            raise ValueError("Alert is missing, belongs to another hospital, or was already accepted")
        _log(connection, hospital["user_id"], "respond_to_alert", alert_id)


def admin_overview(admin: dict[str, Any] | None, db_path: str | None = None) -> dict[str, int]:
    actor = _actor(admin, {"admin"}, db_path)
    with connect(db_path) as connection:
        counts = {
            "patients": connection.execute(
                "SELECT COUNT(*) FROM patients"
            ).fetchone()[0],
            "pending_hospitals": connection.execute(
                "SELECT COUNT(*) FROM hospitals WHERE status = 'pending'"
            ).fetchone()[0],
            "approved_hospitals": connection.execute(
                "SELECT COUNT(*) FROM hospitals WHERE status = 'approved'"
            ).fetchone()[0],
            "rejected_hospitals": connection.execute(
                "SELECT COUNT(*) FROM hospitals WHERE status = 'rejected'"
            ).fetchone()[0],
        }
        _log(connection, actor["id"], "read_admin_counts", None)
    return counts


def pending_hospitals(
    admin: dict[str, Any] | None, db_path: str | None = None
) -> list[dict[str, Any]]:
    actor = _actor(admin, {"admin"}, db_path)
    with connect(db_path) as connection:
        rows = connection.execute(
            """SELECT user_id, hospital_name, address, registration_number,
                      phone, latitude, longitude
               FROM hospitals WHERE status = 'pending' ORDER BY hospital_name"""
        ).fetchall()
        _log(connection, actor["id"], "list_hospital_applications", None)
        return [dict(row) for row in rows]
