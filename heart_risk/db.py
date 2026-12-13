"""SQLite persistence for local prototype data."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Iterator


DEFAULT_DB_PATH = Path(os.getenv("HEART_RISK_DB", "instance/heart_risk.sqlite3"))

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    email TEXT NOT NULL UNIQUE,
    role TEXT NOT NULL CHECK (role IN ('patient', 'hospital', 'admin')),
    password_hash BLOB NOT NULL,
    password_salt BLOB NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS hospitals (
    user_id TEXT PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
    hospital_name TEXT NOT NULL,
    address TEXT NOT NULL,
    registration_number TEXT NOT NULL UNIQUE,
    phone TEXT NOT NULL,
    latitude REAL,
    longitude REAL,
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'approved', 'rejected')),
    hospital_code TEXT UNIQUE
);
CREATE TABLE IF NOT EXISTS hospital_patients (
    id TEXT PRIMARY KEY,
    hospital_id TEXT NOT NULL REFERENCES hospitals(user_id) ON DELETE CASCADE,
    hospital_patient_id TEXT NOT NULL,
    full_name TEXT NOT NULL,
    sex TEXT NOT NULL CHECK (sex IN ('female', 'male', 'other', 'prefer_not_to_say')),
    date_of_birth TEXT NOT NULL,
    phone TEXT NOT NULL,
    UNIQUE (hospital_id, hospital_patient_id)
);
CREATE TABLE IF NOT EXISTS patients (
    user_id TEXT PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
    address TEXT NOT NULL,
    age INTEGER NOT NULL CHECK (age BETWEEN 18 AND 100),
    sex TEXT NOT NULL CHECK (sex IN ('female', 'male', 'other', 'prefer_not_to_say')),
    phone TEXT NOT NULL,
    emergency_contact_name TEXT NOT NULL,
    emergency_contact_phone TEXT NOT NULL,
    joined_hospital_id TEXT REFERENCES hospitals(user_id),
    hospital_record_id TEXT REFERENCES hospital_patients(id),
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS consent_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id TEXT NOT NULL REFERENCES patients(user_id),
    hospital_id TEXT NOT NULL REFERENCES hospitals(user_id),
    consent_given INTEGER NOT NULL CHECK (consent_given IN (0, 1)),
    shared_fields_json TEXT NOT NULL DEFAULT '[]',
    changed_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS correction_requests (
    id TEXT PRIMARY KEY,
    patient_id TEXT NOT NULL REFERENCES patients(user_id),
    hospital_id TEXT NOT NULL REFERENCES hospitals(user_id),
    details TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'reviewed')),
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS assessments (
    id TEXT PRIMARY KEY,
    patient_id TEXT NOT NULL REFERENCES patients(user_id),
    values_json TEXT NOT NULL,
    risk_probability REAL NOT NULL CHECK (risk_probability BETWEEN 0 AND 1),
    factors_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS alerts (
    id TEXT PRIMARY KEY,
    patient_id TEXT NOT NULL REFERENCES patients(user_id),
    hospital_id TEXT NOT NULL REFERENCES hospitals(user_id),
    latitude REAL,
    longitude REAL,
    status TEXT NOT NULL DEFAULT 'new'
        CHECK (status IN ('new', 'responding', 'closed')),
    created_at TEXT NOT NULL,
    responded_at TEXT
);
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    patient_id TEXT NOT NULL REFERENCES patients(user_id),
    uploaded_by TEXT NOT NULL REFERENCES users(id),
    stored_name TEXT NOT NULL UNIQUE,
    content_type TEXT NOT NULL CHECK (content_type IN ('application/pdf', 'image/jpeg', 'image/png')),
    file_size INTEGER NOT NULL CHECK (file_size > 0),
    created_at TEXT NOT NULL,
    deleted_at TEXT
);
CREATE TABLE IF NOT EXISTS access_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    actor_id TEXT REFERENCES users(id),
    action TEXT NOT NULL,
    subject_id TEXT,
    created_at TEXT NOT NULL
);
"""


class _ClosingConnection(sqlite3.Connection):
    def __exit__(self, exc_type, exc_value, traceback):
        try:
            return super().__exit__(exc_type, exc_value, traceback)
        finally:
            self.close()


def connect(db_path: str | Path | None = None) -> sqlite3.Connection:
    path = Path(db_path) if db_path is not None else Path(os.getenv("HEART_RISK_DB", DEFAULT_DB_PATH))
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10, factory=_ClosingConnection)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_db(db_path: str | Path | None = None) -> None:
    with connect(db_path) as connection:
        connection.executescript(SCHEMA)
        patient_columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(patients)")
        }
        if "hospital_record_id" not in patient_columns:
            connection.execute(
                "ALTER TABLE patients ADD COLUMN hospital_record_id TEXT "
                "REFERENCES hospital_patients(id)"
            )
        consent_columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(consent_history)")
        }
        if "shared_fields_json" not in consent_columns:
            connection.execute(
                "ALTER TABLE consent_history ADD COLUMN shared_fields_json "
                "TEXT NOT NULL DEFAULT '[]'"
            )


def rows_as_dicts(rows: Iterator[sqlite3.Row]) -> list[dict[str, object]]:
    return [dict(row) for row in rows]
