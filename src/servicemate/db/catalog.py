"""Business data of the grooming centre that both the SQLite database and the test fakes use.

The rules are synthetic (assumption A18) and documented in docs/business_rules.md.
"""

from __future__ import annotations

from datetime import date
from typing import Any

SERVICE_CATALOG: dict[str, dict[str, Any]] = {
    "bath": {
        "name": "Bath and dry",
        "price": {"small": 500, "medium": 700, "large": 900},
        "minutes": {"small": 45, "medium": 60, "large": 75},
    },
    "full_groom": {
        "name": "Full groom",
        "price": {"small": 800, "medium": 1100, "large": 1500},
        "minutes": {"small": 60, "medium": 90, "large": 120},
    },
    "nail_trim": {
        "name": "Nail trim",
        "price": {"small": 300, "medium": 300, "large": 300},
        "minutes": {"small": 20, "medium": 20, "large": 20},
    },
    "de_shedding": {
        "name": "De-shedding",
        "price": {"small": 600, "medium": 800, "large": 1000},
        "minutes": {"small": 45, "medium": 60, "large": 75},
    },
}
CURRENCY = "INR"
GROOMERS = ("Asha", "Ravi")
OPENING_HOURS = "Mon-Sat 09:00-17:00, closed on Sunday"
FIRST_START_HOUR, LAST_START_HOUR, CLOSING_HOUR = 9, 16, 17
CLOSED_WEEKDAY = 6  # Sunday
CALENDAR_START, CALENDAR_END = date(2026, 11, 1), date(2027, 1, 31)


def slot_id(day: str, start: str, groomer: str) -> str:
    """'S-20261212-0900-A': date, start time and the first letter of the groomer."""
    return f"S-{day.replace('-', '')}-{start.replace(':', '')}-{groomer[0].upper()}"


def end_time(start: str, minutes: int) -> str:
    hours, mins = int(start[:2]), int(start[3:5])
    total = hours * 60 + mins + minutes
    return f"{total // 60:02d}:{total % 60:02d}"


def pretty_day(day: str) -> str:
    return date.fromisoformat(day).strftime("%a %d %b %Y")
