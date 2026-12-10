"""Deterministic synthetic data: services, groomers, customers, pets, the slot calendar and past bookings.

No real personal data. Names come from fixed lists, phone numbers use the reserved pattern
+91 00000 xxxxx and e-mail addresses end in example.test. The same seed always gives the same database.
C-101 and C-102 (the test customers) have no booking history, so every session starts from a known state.
"""

from __future__ import annotations

import random
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path

from servicemate.db import repo
from servicemate.db.catalog import (
    CALENDAR_END,
    CALENDAR_START,
    CLOSED_WEEKDAY,
    CURRENCY,
    FIRST_START_HOUR,
    GROOMERS,
    LAST_START_HOUR,
    SERVICE_CATALOG,
    slot_id,
)

FIXED_CUSTOMERS = (
    ("C-101", "Anita Rao"),
    ("C-102", "Vikram Shah"),
)
# pet_id, customer, name, species, breed, size, coat, temperament, vaccinated
FIXED_PETS = (
    ("P-1", "C-101", "Bruno", "dog", "beagle", "medium", "short, smooth", "friendly", 1),
    ("P-2", "C-101", "Luna", "cat", "persian", "small", "long, silky", "shy", 1),
    ("P-3", "C-102", "Max", "dog", "labrador", "large", "short, dense", "energetic", 1),
    ("P-4", "C-102", "Coco", "dog", "poodle", "small", "curly", "nervous", 0),
)
FIRST_NAMES = ("Meera", "Arjun", "Kavya", "Rohan", "Sneha", "Imran", "Divya", "Karan")
LAST_NAMES = ("Nair", "Iyer", "Menon", "Kapoor", "Desai", "Reddy", "Bose", "Mehta")
PET_NAMES = (
    "Milo",
    "Pepper",
    "Biscuit",
    "Simba",
    "Tara",
    "Rocky",
    "Mochi",
    "Zoe",
    "Daisy",
    "Oscar",
)
BREEDS = (
    ("dog", "pug", "small", "short, smooth"),
    ("dog", "golden retriever", "large", "long, dense"),
    ("dog", "shih tzu", "small", "long, silky"),
    ("dog", "indie", "medium", "short, coarse"),
    ("cat", "siamese", "small", "short, fine"),
    ("cat", "maine coon", "medium", "long, thick"),
)
TEMPERAMENTS = ("friendly", "shy", "energetic", "calm", "nervous")
GENERATED_CUSTOMERS = 8
HISTORY_CUSTOMERS = 4  # the first generated customers get one or two past bookings
SEED_MOMENT = datetime(2026, 11, 1, 9, 0, 0)


def open_database(
    path: str | Path, *, seed: bool = True, rng_seed: int = 2026
) -> sqlite3.Connection:
    """Connect, create the tables and, in an empty database, insert the seed data."""
    conn = repo.connect(path)
    repo.init_schema(conn)
    if seed:
        with repo.transaction(conn):  # the check and the seed are one step, even with two processes
            if conn.execute("SELECT COUNT(*) AS n FROM services").fetchone()["n"] == 0:
                seed_database(conn, rng_seed)
    return conn


def seed_database(conn: sqlite3.Connection, rng_seed: int = 2026) -> None:
    """Fill an empty database; the caller supplies the transaction."""
    rng = random.Random(rng_seed)
    for name in GROOMERS:
        conn.execute("INSERT INTO groomers (name) VALUES (?)", (name,))
    for service_type, entry in SERVICE_CATALOG.items():
        for size in ("small", "medium", "large"):
            conn.execute(
                "INSERT INTO services VALUES (?,?,?,?,?,?)",
                (
                    service_type,
                    size,
                    entry["name"],
                    entry["price"][size],
                    CURRENCY,
                    entry["minutes"][size],
                ),
            )
    _calendar(conn)
    _customers(conn, rng)
    _history(conn, rng)


def _calendar(conn: sqlite3.Connection) -> None:
    day = CALENDAR_START
    while day <= CALENDAR_END:
        if day.weekday() != CLOSED_WEEKDAY:
            for hour in range(FIRST_START_HOUR, LAST_START_HOUR + 1):
                for groomer in GROOMERS:
                    start = f"{hour:02d}:00"
                    conn.execute(
                        "INSERT INTO slots (slot_id, date, start, groomer) VALUES (?,?,?,?)",
                        (slot_id(day.isoformat(), start, groomer), day.isoformat(), start, groomer),
                    )
        day += timedelta(days=1)


def _person(conn: sqlite3.Connection, customer_id: str, name: str, number: int) -> None:
    email = name.lower().replace(" ", ".") + "@example.test"
    conn.execute(
        "INSERT INTO customers VALUES (?,?,?,?)",
        (customer_id, name, f"+91 00000 {number:05d}", email),
    )


def _customers(conn: sqlite3.Connection, rng: random.Random) -> None:
    for index, (customer_id, name) in enumerate(FIXED_CUSTOMERS, start=1):
        _person(conn, customer_id, name, 10100 + index)
    for row in FIXED_PETS:
        conn.execute("INSERT INTO pets VALUES (?,?,?,?,?,?,?,?,?)", row)
    pet_number = len(FIXED_PETS)
    for index in range(GENERATED_CUSTOMERS):
        customer_id = f"C-{103 + index}"
        name = f"{FIRST_NAMES[index % len(FIRST_NAMES)]} {LAST_NAMES[(index * 3 + 1) % len(LAST_NAMES)]}"
        _person(conn, customer_id, name, 10103 + index)
        for _ in range(rng.choice((1, 1, 2))):
            pet_number += 1
            species, breed, size, coat = rng.choice(BREEDS)
            conn.execute(
                "INSERT INTO pets VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    f"P-{pet_number}",
                    customer_id,
                    PET_NAMES[(pet_number * 3) % len(PET_NAMES)],
                    species,
                    breed,
                    size,
                    coat,
                    rng.choice(TEMPERAMENTS),
                    1,
                ),
            )


def _history(conn: sqlite3.Connection, rng: random.Random) -> None:
    """One or two past bookings for the first generated customers (ids B-H001, B-H002, ...)."""
    number = 0
    for index in range(HISTORY_CUSTOMERS):
        customer_id = f"C-{103 + index}"
        pets = repo.pets_of(conn, customer_id)
        for visit in range(rng.choice((1, 2))):
            pet_row = pets[visit % len(pets)]
            service_type = rng.choice(list(SERVICE_CATALOG))
            day = date(2026, 11, 2) + timedelta(days=rng.randrange(0, 26))
            if day.weekday() == CLOSED_WEEKDAY:
                day += timedelta(days=1)
            groomer = rng.choice(GROOMERS)
            start = f"{rng.randrange(FIRST_START_HOUR, LAST_START_HOUR + 1):02d}:00"
            slot_row = repo.slot(conn, slot_id(day.isoformat(), start, groomer))
            if (
                slot_row is None
                or slot_row["booking_id"]
                or repo.pet_booked_on(conn, pet_row["pet_id"], slot_row["date"])
            ):
                continue
            number += 1
            repo.insert_booking(
                conn, f"B-H{number:03d}", customer_id, pet_row, service_type, slot_row, SEED_MOMENT
            )
