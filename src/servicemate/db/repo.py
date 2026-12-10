"""Repository layer: connections, transactions and the queries the tools need.

Rows come back as sqlite3.Row (access by column name). Every write happens inside transaction(), which
takes the write lock at once (BEGIN IMMEDIATE), so two processes cannot interleave a check and a write.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

SCHEMA_PATH = Path(__file__).with_name("schema.sql")
BUSY_TIMEOUT_MS = 3000


def connect(path: str | Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path), timeout=BUSY_TIMEOUT_MS / 1000, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
    if str(path) != ":memory:":
        conn.execute("PRAGMA journal_mode = WAL")  # readers do not block the writer
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    conn.execute("COMMIT")


def stamp(moment: datetime) -> str:
    return moment.isoformat(timespec="seconds")


def next_id(conn: sqlite3.Connection, name: str, prefix: str, width: int = 4) -> str:
    """Sequential ids such as B-0001; call inside a transaction."""
    conn.execute("INSERT OR IGNORE INTO counters (name, value) VALUES (?, 0)", (name,))
    conn.execute("UPDATE counters SET value = value + 1 WHERE name = ?", (name,))
    value = conn.execute("SELECT value FROM counters WHERE name = ?", (name,)).fetchone()["value"]
    return f"{prefix}-{value:0{width}d}"


# -- reads ---------------------------------------------------------------------
def services(conn: sqlite3.Connection, size: str | None = None) -> list[sqlite3.Row]:
    if size is None:
        return conn.execute("SELECT * FROM services ORDER BY rowid").fetchall()
    return conn.execute(
        "SELECT * FROM services WHERE pet_size = ? ORDER BY rowid", (size,)
    ).fetchall()


def service(conn: sqlite3.Connection, service_type: str, size: str) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM services WHERE service_type = ? AND pet_size = ?", (service_type, size)
    ).fetchone()


def service_exists(conn: sqlite3.Connection, service_type: str) -> bool:
    return (
        conn.execute("SELECT 1 FROM services WHERE service_type = ?", (service_type,)).fetchone()
        is not None
    )


def pets_of(conn: sqlite3.Connection, customer_id: str) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM pets WHERE customer_id = ? ORDER BY rowid", (customer_id,)
    ).fetchall()


def pet(conn: sqlite3.Connection, pet_id: str) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM pets WHERE pet_id = ?", (pet_id,)).fetchone()


def slot(conn: sqlite3.Connection, slot_id: str) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM slots WHERE slot_id = ?", (slot_id,)).fetchone()


def day_slots(conn: sqlite3.Connection, day: str) -> list[sqlite3.Row]:
    """Free slots of one day, earliest first."""
    return conn.execute(
        "SELECT * FROM slots WHERE date = ? AND booking_id IS NULL ORDER BY start, groomer", (day,)
    ).fetchall()


def booking(conn: sqlite3.Connection, booking_id: str) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM bookings WHERE booking_id = ?", (booking_id,)).fetchone()


def bookings_of(conn: sqlite3.Connection, customer_id: str) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM bookings WHERE customer_id = ? ORDER BY date, start", (customer_id,)
    ).fetchall()


def pet_booked_on(
    conn: sqlite3.Connection, pet_id: str, day: str, ignore_booking: str | None = None
) -> bool:
    row = conn.execute(
        "SELECT 1 FROM bookings WHERE pet_id = ? AND date = ? AND status = 'booked' "
        "AND booking_id IS NOT ?",
        (pet_id, day, ignore_booking),
    ).fetchone()
    return row is not None


def existing_booking(
    conn: sqlite3.Connection, customer_id: str, pet_id: str, slot_id: str, service_type: str
) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM bookings WHERE customer_id = ? AND pet_id = ? AND slot_id = ? "
        "AND service_type = ? AND status = 'booked'",
        (customer_id, pet_id, slot_id, service_type),
    ).fetchone()


# -- writes (call inside transaction()) -----------------------------------------------
def insert_booking(
    conn: sqlite3.Connection,
    booking_id: str,
    customer_id: str,
    pet_row: sqlite3.Row,
    service_type: str,
    slot_row: sqlite3.Row,
    now: datetime,
    status: str = "booked",
) -> None:
    conn.execute(
        "INSERT INTO bookings (booking_id, customer_id, pet_id, pet_name, service_type, slot_id, "
        "date, start, groomer, status, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            booking_id,
            customer_id,
            pet_row["pet_id"],
            pet_row["name"],
            service_type,
            slot_row["slot_id"],
            slot_row["date"],
            slot_row["start"],
            slot_row["groomer"],
            status,
            stamp(now),
            stamp(now),
        ),
    )
    conn.execute(
        "UPDATE slots SET booking_id = ? WHERE slot_id = ?", (booking_id, slot_row["slot_id"])
    )


def cancel_booking(conn: sqlite3.Connection, booking_row: sqlite3.Row, now: datetime) -> None:
    conn.execute(
        "UPDATE bookings SET status = 'cancelled', updated_at = ? WHERE booking_id = ?",
        (stamp(now), booking_row["booking_id"]),
    )
    conn.execute("UPDATE slots SET booking_id = NULL WHERE slot_id = ?", (booking_row["slot_id"],))


def move_booking(
    conn: sqlite3.Connection, booking_row: sqlite3.Row, new_slot: sqlite3.Row, now: datetime
) -> None:
    conn.execute("UPDATE slots SET booking_id = NULL WHERE slot_id = ?", (booking_row["slot_id"],))
    conn.execute(
        "UPDATE slots SET booking_id = ? WHERE slot_id = ?",
        (booking_row["booking_id"], new_slot["slot_id"]),
    )
    conn.execute(
        "UPDATE bookings SET slot_id = ?, date = ?, start = ?, groomer = ?, updated_at = ? "
        "WHERE booking_id = ?",
        (
            new_slot["slot_id"],
            new_slot["date"],
            new_slot["start"],
            new_slot["groomer"],
            stamp(now),
            booking_row["booking_id"],
        ),
    )


def take_slot(conn: sqlite3.Connection, slot_id: str, by: str | None = None) -> None:
    """Mark a slot as taken by someone else (races in tests, walk-in customers)."""
    conn.execute(
        "UPDATE slots SET booking_id = ? WHERE slot_id = ?", (by or f"X-{slot_id}", slot_id)
    )


def rows_to_dicts(rows: list[sqlite3.Row]) -> list[dict[str, Any]]:
    return [dict(row) for row in rows]
