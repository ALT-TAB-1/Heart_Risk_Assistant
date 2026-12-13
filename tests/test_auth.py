import pytest

from heart_risk.auth import (
    authenticate,
    register_hospital,
    register_patient,
    require_approved_hospital,
    require_role,
)
from heart_risk.db import initialize_db


def create_patient(db_path):
    return register_patient(
        name="Demo Patient",
        email="patient@example.test",
        password="a-safe-demo-password",
        address="Demo address",
        age=45,
        sex="female",
        phone="0000000000",
        emergency_contact_name="Demo Contact",
        emergency_contact_phone="0000000001",
        db_path=str(db_path),
    )


def test_login_hashing_and_role_access(tmp_path):
    db_path = tmp_path / "accounts.sqlite3"
    initialize_db(db_path)
    user_id = create_patient(db_path)

    user = authenticate("PATIENT@example.test", "a-safe-demo-password", str(db_path))
    assert user is not None and user["id"] == user_id
    assert "password_hash" not in user
    assert authenticate("patient@example.test", "wrong-password", str(db_path)) is None
    assert require_role(user, "patient")["role"] == "patient"
    with pytest.raises(PermissionError):
        require_role(user, "admin")


def test_hospital_registration_is_pending_until_approved(tmp_path):
    db_path = tmp_path / "accounts.sqlite3"
    hospital_id = register_hospital(
        name="Demo Staff",
        email="staff@example.test",
        password="another-safe-password",
        hospital_name="Demo Hospital",
        address="Demo address",
        registration_number="DEMO-REG-1",
        phone="0000000002",
        db_path=str(db_path),
    )
    user = authenticate("staff@example.test", "another-safe-password", str(db_path))

    assert user is not None and user["id"] == hospital_id
    with pytest.raises(PermissionError, match="pending"):
        require_approved_hospital(user, str(db_path))
