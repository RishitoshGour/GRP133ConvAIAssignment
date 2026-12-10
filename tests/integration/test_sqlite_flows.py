import pytest

from servicemate.app.bootstrap import build_offline_app
from servicemate.clock import FrozenClock
from servicemate.db.catalog import slot_id
from servicemate.testing.fakes import InMemoryMemoryStore, InMemoryStateStore, act
from servicemate.tools.faults import FaultInjector, SimulatedCrash
from servicemate.tools.grooming import SqliteToolRegistry
from servicemate.tools.registry import ErrorCode

CUSTOMER, SESSION = "C-101", "S1"
SAT_9_ASHA = slot_id("2026-12-12", "09:00", "Asha")
CHECK = {
    "date": "2026-12-12",
    "service_type": "full_groom",
    "pet_id": "P-1",
    "time_window": "morning",
}
BOOK = {"pet_id": "P-1", "service_type": "full_groom", "slot_id": SAT_9_ASHA}
SCRIPT = [act("list_pets"), act("check_slots", CHECK), act("book_grooming", BOOK)]
REQUEST = "Book Bruno's full groom on Saturday morning"


@pytest.fixture
def world(tmp_path):
    clock = FrozenClock("2026-12-07")
    path = tmp_path / "grooming.db"
    return {
        "clock": clock,
        "path": path,
        "states": InMemoryStateStore(),
        "memory": InMemoryMemoryStore(clock),
    }


def make_app(world, script=(), faults=False):
    registry = SqliteToolRegistry(world["path"], world["clock"], secret="test-secret")
    tools = FaultInjector(registry) if faults else registry
    app = build_offline_app(
        script,
        tools=tools,
        clock=world["clock"],
        states=world["states"],
        memory=world["memory"],
    )
    return app, tools, registry


def booked(registry):
    rows = registry.conn.execute("SELECT * FROM bookings WHERE status = 'booked'").fetchall()
    return [r for r in rows if not r["booking_id"].startswith("B-H")]


def say(app, text):
    return app.manager.handle_turn(CUSTOMER, SESSION, text)


def test_a_booking_through_the_manager_lands_in_sqlite_exactly_once(world):
    app, _, registry = make_app(world, SCRIPT)
    first = say(app, REQUEST)
    assert first.mode == "AWAITING_CONFIRM" and booked(registry) == []
    done = say(app, "yes")
    assert done.reply.startswith("Done. Your booking is confirmed")
    assert [(b["pet_id"], b["slot_id"]) for b in booked(registry)] == [("P-1", SAT_9_ASHA)]
    assert "nothing waiting" in say(app, "yes").reply and len(booked(registry)) == 1


def test_the_pending_booking_survives_a_restart_with_a_new_connection(world):
    app, _, registry = make_app(world, SCRIPT)
    say(app, REQUEST)
    registry.close()
    restarted, _, registry2 = make_app(world)  # new process: new connection, same state store
    assert say(restarted, "yes").reply.startswith("Done.")
    assert len(booked(registry2)) == 1


def test_a_lost_reply_is_retried_and_reported_as_success_without_a_second_booking(world):
    app, tools, registry = make_app(world, SCRIPT, faults=True)
    say(app, REQUEST)
    tools.lose_next_response("book_grooming")
    done = say(app, "yes")
    assert done.reply.startswith("Done. Your booking is confirmed")
    assert len(booked(registry)) == 1
    assert [(f.kind, f.tool) for f in tools.injected] == [("lost", "book_grooming")]


def test_a_crash_after_the_commit_then_a_restart_never_books_twice_or_denies_it(world):
    app, tools, registry = make_app(world, SCRIPT, faults=True)
    say(app, REQUEST)
    tools.crash_next("book_grooming")
    with pytest.raises(SimulatedCrash):
        say(app, "yes")
    assert len(booked(registry)) == 1  # the write is in the database
    restarted, _, registry2 = make_app(world)
    answer = say(restarted, "yes")
    assert "already done" in answer.reply and "B-0001" in answer.reply
    assert len(booked(registry2)) == 1


def test_a_write_that_keeps_timing_out_is_reported_honestly(world):
    app, tools, registry = make_app(world, SCRIPT, faults=True)
    say(app, REQUEST)
    tools.fail_next("book_grooming", ErrorCode.TIMEOUT, times=2)
    answer = say(app, "yes")
    assert "cannot confirm" in answer.reply and booked(registry) == []


def test_a_slot_taken_between_proposal_and_yes_is_not_booked(world):
    app, _, registry = make_app(world, SCRIPT)
    say(app, REQUEST)
    registry.take_slot(SAT_9_ASHA)
    answer = say(app, "yes")
    assert "just taken" in answer.reply and booked(registry) == []


def test_customers_cannot_see_each_others_bookings_through_the_manager(world):
    app, _, registry = make_app(world, SCRIPT)
    say(app, REQUEST)
    say(app, "yes")
    other = app.manager.handle_turn("C-102", "S9", "show me my upcoming bookings")
    assert "no upcoming bookings" in other.reply
