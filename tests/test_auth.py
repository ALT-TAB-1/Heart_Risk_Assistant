import sqlite3
import secrets

import pytest

from heart_risk.auth import (
    authenticate,
    current_user,
    register_hospital,
    register_patient,
    require_approved_hospital,
    require_role,
)
from heart_risk.db import connect, initialize_db


def create_patient(db_path, password):
    return register_patient(
        name="Demo Patient",
        email="patient@example.test",
        password=password,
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
    password = secrets.token_urlsafe(16)
    user_id = create_patient(db_path, password)

    user = authenticate("PATIENT@example.test", password, str(db_path))
    assert user is not None and user["id"] == user_id
    assert current_user(user_id, str(db_path)) == user
    assert "password_hash" not in user
    assert authenticate("patient@example.test", secrets.token_urlsafe(16), str(db_path)) is None
    assert require_role(user, "patient")["role"] == "patient"
    with pytest.raises(PermissionError):
        require_role(user, "admin")


def test_password_length_requires_at_least_eight_characters(tmp_path):
    db_path = tmp_path / "short-password.sqlite3"
    password = "a" * 8
    user_id = create_patient(db_path, password)

    assert authenticate("patient@example.test", password, str(db_path))["id"] == user_id

    with pytest.raises(ValueError, match="between 8 and 128 characters"):
        create_patient(tmp_path / "too-short.sqlite3", "a" * 7)

    with pytest.raises(ValueError, match="between 8 and 128 characters"):
        create_patient(tmp_path / "too-long.sqlite3", "a" * 129)


def test_hospital_registration_is_pending_until_approved(tmp_path):
    db_path = tmp_path / "accounts.sqlite3"
    password = secrets.token_urlsafe(16)
    hospital_id = register_hospital(
        name="Demo Staff",
        email="staff@example.test",
        password=password,
        hospital_name="Demo Hospital",
        address="Demo address",
        registration_number="DEMO-REG-1",
        phone="0000000002",
        db_path=str(db_path),
    )
    user = authenticate("staff@example.test", password, str(db_path))

    assert user is not None and user["id"] == hospital_id
    with pytest.raises(PermissionError, match="pending"):
        require_approved_hospital(user, str(db_path))


def test_database_context_closes_sqlite_connection(tmp_path):
    connection = connect(tmp_path / "accounts.sqlite3")
    with connection:
        connection.execute("CREATE TABLE sample (value TEXT)")
    with pytest.raises(sqlite3.ProgrammingError):
        connection.execute("SELECT 1")
