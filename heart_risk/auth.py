"""Account creation, password verification, and role authorization."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Any

from heart_risk.db import connect, initialize_db

ROLES = {"patient", "hospital", "admin"}
PASSWORD_ITERATIONS = 310_000
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_account(name: str, email: str, password: str) -> tuple[str, str, str]:
    name = name.strip()
    email = email.strip().lower()
    if not name or len(name) > 120:
        raise ValueError("Name is required and must be at most 120 characters")
    if not EMAIL_RE.fullmatch(email) or len(email) > 254:
        raise ValueError("Enter a valid email address")
    if len(password) < 12 or len(password) > 128:
        raise ValueError("Password must be between 12 and 128 characters")
    return name, email, password


def _hash_password(password: str, salt: bytes) -> bytes:
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, PASSWORD_ITERATIONS
    )


def _insert_user(
    connection: sqlite3.Connection,
    name: str,
    email: str,
    password: str,
    role: str,
) -> str:
    name, email, password = _validate_account(name, email, password)
    salt = secrets.token_bytes(16)
    user_id = uuid.uuid4().hex
    connection.execute(
        """INSERT INTO users
           (id, name, email, role, password_hash, password_salt, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (
            user_id,
            name,
            email,
            role,
            _hash_password(password, salt),
            salt,
            _now(),
        ),
    )
    return user_id


def register_patient(
    *,
    name: str,
    email: str,
    password: str,
    address: str,
    age: int,
    sex: str,
    phone: str,
    emergency_contact_name: str,
    emergency_contact_phone: str,
    db_path: str | None = None,
) -> str:
    initialize_db(db_path)
    if not address.strip() or not phone.strip():
        raise ValueError("Address and phone are required")
    if isinstance(age, bool) or not isinstance(age, int) or not 18 <= age <= 100:
        raise ValueError("Age must be between 18 and 100")
    if sex not in {"female", "male", "other", "prefer_not_to_say"}:
        raise ValueError("Choose a valid sex option")
    if not emergency_contact_name.strip() or not emergency_contact_phone.strip():
        raise ValueError("Emergency contact details are required")
    with connect(db_path) as connection:
        user_id = _insert_user(connection, name, email, password, "patient")
        connection.execute(
            """INSERT INTO patients
               (user_id, address, age, sex, phone, emergency_contact_name,
                emergency_contact_phone, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                user_id,
                address.strip(),
                age,
                sex,
                phone.strip(),
                emergency_contact_name.strip(),
                emergency_contact_phone.strip(),
                _now(),
            ),
        )
    return user_id


def register_hospital(
    *,
    name: str,
    email: str,
    password: str,
    hospital_name: str,
    address: str,
    registration_number: str,
    phone: str,
    latitude: float | None = None,
    longitude: float | None = None,
    db_path: str | None = None,
) -> str:
    initialize_db(db_path)
    required = (hospital_name, address, registration_number, phone)
    if any(not value.strip() for value in required):
        raise ValueError("Hospital name, address, registration number, and phone are required")
    if (latitude is None) != (longitude is None):
        raise ValueError("Both location coordinates must be provided together")
    if latitude is not None and not -90 <= latitude <= 90:
        raise ValueError("Latitude is out of range")
    if longitude is not None and not -180 <= longitude <= 180:
        raise ValueError("Longitude is out of range")
    with connect(db_path) as connection:
        user_id = _insert_user(connection, name, email, password, "hospital")
        connection.execute(
            """INSERT INTO hospitals
               (user_id, hospital_name, address, registration_number, phone,
                latitude, longitude)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                user_id,
                hospital_name.strip(),
                address.strip(),
                registration_number.strip(),
                phone.strip(),
                latitude,
                longitude,
            ),
        )
    return user_id


def create_seed_admin(
    *, name: str, email: str, password: str, db_path: str | None = None
) -> str:
    initialize_db(db_path)
    with connect(db_path) as connection:
        existing = connection.execute(
            "SELECT 1 FROM users WHERE role = 'admin' LIMIT 1"
        ).fetchone()
        if existing:
            raise ValueError("An admin account already exists")
        return _insert_user(connection, name, email, password, "admin")


def authenticate(
    email: str, password: str, db_path: str | None = None
) -> dict[str, Any] | None:
    initialize_db(db_path)
    with connect(db_path) as connection:
        row = connection.execute(
            """SELECT id, name, email, role, password_hash, password_salt, is_active
               FROM users WHERE email = ?""",
            (email.strip().lower(),),
        ).fetchone()
    if row is None:
        return None
    candidate = _hash_password(password, row["password_salt"])
    if not hmac.compare_digest(candidate, row["password_hash"]) or not row["is_active"]:
        return None
    with connect(db_path) as connection:
        connection.execute(
            "INSERT INTO access_logs (actor_id, action, created_at) VALUES (?, ?, ?)",
            (row["id"], "login", _now()),
        )
    return {
        "id": row["id"],
        "name": row["name"],
        "email": row["email"],
        "role": row["role"],
    }


def current_user(user_id: str, db_path: str | None = None) -> dict[str, Any] | None:
    initialize_db(db_path)
    with connect(db_path) as connection:
        row = connection.execute(
            """SELECT id, name, email, role FROM users
               WHERE id = ? AND is_active = 1""",
            (user_id,),
        ).fetchone()
    return dict(row) if row is not None else None


def require_role(user: dict[str, Any] | None, *allowed_roles: str) -> dict[str, Any]:
    if not user or user.get("role") not in allowed_roles:
        raise PermissionError("You do not have permission to access this area")
    return user


def require_approved_hospital(
    user: dict[str, Any] | None, db_path: str | None = None
) -> dict[str, Any]:
    hospital_user = require_role(user, "hospital")
    with connect(db_path) as connection:
        row = connection.execute(
            "SELECT status FROM hospitals WHERE user_id = ?", (hospital_user["id"],)
        ).fetchone()
    if row is None or row["status"] != "approved":
        raise PermissionError("Hospital registration is pending admin approval")
    return hospital_user
