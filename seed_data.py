"""Seed synthetic demo accounts using passwords supplied in the local .env file."""

from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv

from heart_risk.auth import (
    authenticate,
    create_seed_admin,
    register_hospital,
    register_patient,
)
from heart_risk.db import connect, initialize_db
from heart_risk.services import (
    approve_hospital,
    hospital_profile,
    join_hospital,
    patient_profile as get_patient_profile,
    register_hospital_patient_record,
)


def _password(variable: str) -> str:
    value = os.getenv(variable, "")
    if len(value) < 12:
        raise ValueError(f"Set {variable} in .env to a password of at least 12 characters")
    return value


def _existing_user(email: str) -> dict[str, Any] | None:
    with connect() as connection:
        row = connection.execute(
            "SELECT id, role FROM users WHERE email = ?", (email.lower(),)
        ).fetchone()
    return dict(row) if row is not None else None


def _ensure_login(email: str, password: str, role: str) -> dict[str, Any]:
    user = authenticate(email, password)
    if user is None or user["role"] != role:
        raise ValueError(f"Existing account {email} must be accessible with its .env password and role {role}")
    return user


def _ensure_patient(
    name: str,
    email: str,
    password: str,
    age: int,
    sex: str,
) -> dict[str, Any]:
    existing = _existing_user(email)
    if existing is None:
        register_patient(
            name=name,
            email=email,
            password=password,
            address="Synthetic demo address",
            age=age,
            sex=sex,
            phone="0000000000",
            emergency_contact_name="Synthetic demo contact",
            emergency_contact_phone="0000000001",
        )
    elif existing["role"] != "patient":
        raise ValueError(f"Seed email {email} is already used by another role")
    return _ensure_login(email, password, "patient")


def seed_demo_data() -> dict[str, str]:
    load_dotenv()
    initialize_db()
    admin_email = os.getenv("SEED_ADMIN_EMAIL", "admin@example.test").lower()
    hospital_email = os.getenv("SEED_HOSPITAL_EMAIL", "hospital@example.test").lower()
    patient_email = os.getenv("SEED_PATIENT_EMAIL", "patient@example.test").lower()
    private_patient_email = os.getenv(
        "SEED_PRIVATE_PATIENT_EMAIL", "patient.private@example.test"
    ).lower()
    admin_password = _password("SEED_ADMIN_PASSWORD")
    hospital_password = _password("SEED_HOSPITAL_PASSWORD")
    patient_password = _password("SEED_PATIENT_PASSWORD")
    private_patient_password = _password("SEED_PRIVATE_PATIENT_PASSWORD")

    existing_admin = _existing_user(admin_email)
    if existing_admin is None:
        create_seed_admin(
            name="Demo Admin",
            email=admin_email,
            password=admin_password,
        )
    elif existing_admin["role"] != "admin":
        raise ValueError(f"Seed email {admin_email} is already used by another role")
    admin = _ensure_login(admin_email, admin_password, "admin")

    existing_hospital = _existing_user(hospital_email)
    if existing_hospital is None:
        hospital_id = register_hospital(
            name="Demo Hospital Staff",
            email=hospital_email,
            password=hospital_password,
            hospital_name="Demo Community Hospital",
            address="Synthetic demo hospital address",
            registration_number="DEMO-HOSPITAL-001",
            phone="0000000002",
        )
    elif existing_hospital["role"] == "hospital":
        hospital_id = existing_hospital["id"]
    else:
        raise ValueError(f"Seed email {hospital_email} is already used by another role")
    hospital = _ensure_login(hospital_email, hospital_password, "hospital")
    hospital_data = hospital_profile(hospital)
    if hospital_data["status"] == "pending":
        code = approve_hospital(admin, hospital_id)
    elif hospital_data["status"] == "approved":
        code = hospital_data["hospital_code"]
    else:
        raise ValueError("The seeded hospital was rejected; reset the local demo database to reseed")

    demo_patient = _ensure_patient(
        "Demo Patient",
        patient_email,
        patient_password,
        45,
        "female",
    )
    with connect() as connection:
        hospital_record = connection.execute(
            """SELECT id, full_name, sex, date_of_birth, phone
               FROM hospital_patients
               WHERE hospital_id = ? AND hospital_patient_id = ?""",
            (hospital_id, "DEMO-PT-001"),
        ).fetchone()
    if hospital_record is None:
        hospital_record_id = register_hospital_patient_record(
            hospital,
            hospital_patient_id="DEMO-PT-001",
            full_name="Demo Patient",
            sex="female",
            date_of_birth="1981-01-01",
            phone="0000000000",
        )
    else:
        if (
            hospital_record["full_name"] != "Demo Patient"
            or hospital_record["sex"] != "female"
            or hospital_record["date_of_birth"] != "1981-01-01"
            or hospital_record["phone"] != "0000000000"
        ):
            raise ValueError("The seeded hospital record differs from the synthetic demo values")
        hospital_record_id = hospital_record["id"]

    seeded_patient_profile = get_patient_profile(demo_patient)
    if (
        seeded_patient_profile["joined_hospital_id"]
        and seeded_patient_profile["joined_hospital_id"] != hospital_id
    ):
        raise ValueError("Seed demo patient is linked to a different hospital")
    if (
        seeded_patient_profile["hospital_record_id"] != hospital_record_id
        or not seeded_patient_profile["consent_active"]
    ):
        join_hospital(
            demo_patient,
            code,
            True,
            hospital_patient_id="DEMO-PT-001",
            date_of_birth="1981-01-01",
        )

    _ensure_patient(
        "Demo Patient Without Consent",
        private_patient_email,
        private_patient_password,
        52,
        "male",
    )
    return {
        "admin_email": admin_email,
        "hospital_email": hospital_email,
        "hospital_code": code,
        "patient_email": patient_email,
        "private_patient_email": private_patient_email,
    }


def main() -> None:
    accounts = seed_demo_data()
    print("Synthetic demo accounts seeded:")
    print(f"Admin: {accounts['admin_email']}")
    print(f"Hospital staff: {accounts['hospital_email']}")
    print(f"Approved hospital code: {accounts['hospital_code']}")
    print(f"Consenting patient: {accounts['patient_email']}")
    print(f"Patient without hospital consent: {accounts['private_patient_email']}")
    print("Passwords are not printed; use the values configured in .env.")


if __name__ == "__main__":
    main()
