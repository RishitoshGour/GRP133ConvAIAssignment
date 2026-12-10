"""Offline demo: scripted model and fake tools, so it runs without a network, a key or a database.

    python -m servicemate demo

It books Bruno's full groom for Saturday morning (simulated session date Monday 2026-12-07), shows the
confirmation question, answers yes, and prints what the token budget looked like.
"""

from __future__ import annotations

from typing import Callable

from servicemate.app.bootstrap import build_offline_app
from servicemate.observability.logger import ListLogger
from servicemate.testing.fakes import FakeBackend, act, final

CUSTOMER_ID = "C-101"
SESSION_ID = "demo-1"
SLOT = FakeBackend.slot_id("2026-12-12", "09:00", "Asha")
TURNS = ("Book Bruno's full groom on Saturday morning", "yes")


def demo_script() -> list[str]:
    """What the model would write: look up the pets, check the slots, propose the booking."""
    return [
        act("list_pets", thought="find which pet the customer means"),
        act(
            "check_slots",
            {
                "date": "2026-12-12",
                "service_type": "full_groom",
                "pet_id": "P-1",
                "time_window": "morning",
            },
            thought="Saturday morning",
        ),
        act(
            "book_grooming",
            {"pet_id": "P-1", "service_type": "full_groom", "slot_id": SLOT},
            thought="propose the first free slot",
        ),
        final("unused: the confirmation question is written by code, not by the model"),
    ]


def run_demo(write: Callable[[str], None] = print, session_date: str = "2026-12-07") -> int:
    backend = FakeBackend.seeded()
    logger = ListLogger()
    app = build_offline_app(
        demo_script(), session_date=session_date, backend=backend, logger=logger
    )
    write(f"ServiceMate demo (offline). Simulated today: {session_date}.\n")
    for line in TURNS:
        write(f"Customer: {line}")
        result = app.manager.handle_turn(CUSTOMER_ID, SESSION_ID, line)
        write(f"ServiceMate: {result.reply}")
        write(
            f"  [route={result.route} model_calls={result.llm_calls} tool_calls={result.tool_calls} "
            f"tokens={result.prompt_tokens}+{result.completion_tokens} mode={result.mode}]\n"
        )
    calls = logger.of_type("llm_call")
    reserve = app.settings.budget.reply_reserve
    biggest = max((c["prompt_tokens_api"] + reserve for c in calls), default=0)
    write(
        f"Model calls: {len(calls)}. Largest call (prompt + {reserve} reply tokens): {biggest} "
        f"of {app.settings.budget.context_total} tokens."
    )
    booked = [b for b in backend.bookings.values() if b["status"] == "booked"]
    write(f"Bookings in the fake database: {len(booked)}.")
    return 0 if len(booked) == 1 else 1
