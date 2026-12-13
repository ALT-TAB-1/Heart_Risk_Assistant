"""Private local report storage with owner and consent checks."""

from __future__ import annotations

import os
import secrets
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from heart_risk.db import connect, initialize_db
from heart_risk.services import _actor, _approved_hospital, _has_consent, _log

MAX_UPLOAD_BYTES = 15 * 1024 * 1024
UPLOAD_ROOT = Path(os.getenv("HEART_RISK_UPLOAD_DIR", "instance/private_uploads"))
FILE_TYPES = {
    ".pdf": ("application/pdf", b"%PDF-"),
    ".jpg": ("image/jpeg", b"\xff\xd8\xff"),
    ".jpeg": ("image/jpeg", b"\xff\xd8\xff"),
    ".png": ("image/png", b"\x89PNG\r\n\x1a\n"),
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _private_path(stored_name: str) -> Path:
    if Path(stored_name).name != stored_name:
        raise ValueError("Invalid stored document name")
    return UPLOAD_ROOT / stored_name


def store_upload(
    actor_user: dict[str, Any] | None,
    filename: str,
    data: bytes,
    patient_id: str | None = None,
    db_path: str | None = None,
) -> str:
    if not isinstance(data, bytes) or not data:
        raise ValueError("The uploaded file is empty")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError("The uploaded file exceeds the 15 MB limit")
    extension = Path(filename).suffix.lower()
    file_type = FILE_TYPES.get(extension)
    if file_type is None or not data.startswith(file_type[1]):
        raise ValueError("Upload a valid PDF, JPG, or PNG file")
    initialize_db(db_path)
    actor = _actor(actor_user, {"patient", "hospital"}, db_path)
    if actor["role"] == "patient":
        if patient_id is not None and patient_id != actor["id"]:
            raise PermissionError("Patients may only upload to their own record")
        patient_id = actor["id"]
    else:
        hospital = _approved_hospital(actor_user, db_path)
        if not patient_id:
            raise ValueError("A patient record must be selected for hospital uploads")
        with connect(db_path) as connection:
            if not _has_consent(connection, patient_id, hospital["user_id"]):
                raise PermissionError("Current patient consent is required")

    upload_id = uuid.uuid4().hex
    stored_name = f"{secrets.token_hex(16)}{extension}"
    UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
    path = _private_path(stored_name)
    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(descriptor, "wb") as file:
        file.write(data)
    try:
        with connect(db_path) as connection:
            connection.execute(
                """INSERT INTO documents
                   (id, patient_id, uploaded_by, stored_name, content_type, file_size, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    upload_id,
                    patient_id,
                    actor["id"],
                    stored_name,
                    file_type[0],
                    len(data),
                    _now(),
                ),
            )
            _log(connection, actor["id"], "store_upload", upload_id)
    except sqlite3.Error:
        path.unlink()
        raise
    return upload_id


def get_upload(
    actor_user: dict[str, Any] | None,
    upload_id: str,
    db_path: str | None = None,
) -> tuple[bytes, str]:
    actor = _actor(actor_user, {"patient", "hospital"}, db_path)
    with connect(db_path) as connection:
        row = connection.execute(
            """SELECT id, patient_id, uploaded_by, stored_name, content_type, deleted_at
               FROM documents WHERE id = ?""",
            (upload_id,),
        ).fetchone()
        if row is None or row["deleted_at"] is not None:
            raise FileNotFoundError("Uploaded document was not found")
        if actor["role"] == "patient":
            allowed = row["patient_id"] == actor["id"]
        else:
            hospital = _approved_hospital(actor_user, db_path)
            allowed = (
                row["uploaded_by"] == hospital["user_id"]
                and _has_consent(connection, row["patient_id"], hospital["user_id"])
            )
        if not allowed:
            raise PermissionError("You do not have permission to access this document")
        content = _private_path(row["stored_name"]).read_bytes()
        _log(connection, actor["id"], "read_upload", upload_id)
    return content, row["content_type"]


def delete_upload(
    patient_user: dict[str, Any] | None,
    upload_id: str,
    db_path: str | None = None,
) -> None:
    actor = _actor(patient_user, {"patient"}, db_path)
    with connect(db_path) as connection:
        row = connection.execute(
            """SELECT stored_name FROM documents
               WHERE id = ? AND patient_id = ? AND deleted_at IS NULL""",
            (upload_id, actor["id"]),
        ).fetchone()
        if row is None:
            raise FileNotFoundError("Uploaded document was not found")
        _private_path(row["stored_name"]).unlink()
        connection.execute(
            "UPDATE documents SET deleted_at = ? WHERE id = ?",
            (_now(), upload_id),
        )
        _log(connection, actor["id"], "delete_upload", upload_id)
