import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import BASE_DIR

DATABASE_PATH = BASE_DIR / "data" / "enquiries.db"
SCHEMA_PATH = Path(__file__).with_name("schema.sql")


def get_connection(db_path: str | Path = DATABASE_PATH) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(path))
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database(db_path: str | Path = DATABASE_PATH) -> None:
    with get_connection(db_path) as connection:
        connection.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))


def create_booking_enquiry(details: dict[str, Any], db_path: str | Path = DATABASE_PATH) -> int:
    initialize_database(db_path)
    required = [
        "guest_name", "contact_number", "check_in", "check_out",
        "adult_count", "room_type"
    ]
    missing = [field for field in required if details.get(field) in (None, "", 0)]
    if missing:
        raise ValueError(f"Missing enquiry fields: {', '.join(missing)}")

    status = "Pending - not a confirmed reservation"
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    values = (
        created_at,
        str(details["guest_name"]).strip(),
        str(details["contact_number"]).strip(),
        str(details.get("email") or "").strip(),
        str(details["check_in"]),
        str(details["check_out"]),
        int(details["adult_count"]),
        int(details["child_count"]),
        str(details["room_type"]),
        int(details.get("estimated_amount") or 0),
        str(details.get("special_requests") or "").strip(),
        status,
    )
    with get_connection(db_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO enquiries (
                created_at, guest_name, contact_number, email, check_in, check_out,
                adult_count, child_count, room_type, estimated_amount,
                special_requests, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            values,
        )
        return int(cursor.lastrowid)


def get_enquiries(db_path: str | Path = DATABASE_PATH) -> list[dict[str, Any]]:
    initialize_database(db_path)
    with get_connection(db_path) as connection:
        rows = connection.execute(
            "SELECT * FROM enquiries ORDER BY created_at DESC, id DESC"
        ).fetchall()
    return [dict(row) for row in rows]


def update_enquiry_status(enquiry_id: int, status: str, db_path: str | Path = DATABASE_PATH) -> bool:
    with get_connection(db_path) as connection:
        cursor = connection.execute(
            "UPDATE enquiries SET status = ? WHERE id = ?",
            (status, enquiry_id),
        )
        return cursor.rowcount > 0
