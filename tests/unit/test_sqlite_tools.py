import re
import sqlite3
import threading
from datetime import date

import pytest

from servicemate.clock import FrozenClock
from servicemate.db import repo
from servicemate.db.catalog import slot_id
from servicemate.db.seed import open_database
from servicemate.tools.faults import FaultInjector, SimulatedCrash
from servicemate.tools.grooming import SqliteToolRegistry
from servicemate.tools.registry import CallContext, ErrorCode

SAT_9_ASHA = slot_id("2026-12-12", "09:00", "Asha")
SAT_10_ASHA = slot_id("2026-12-12", "10:00", "Asha")
BOOK = {"pet_id": "P-1", "service_type": "full_groom", "slot_id": SAT_9_ASHA}


def ctx(customer="C-101"):
    return CallContext(customer, "S1", date(2026, 12, 7), turn_id=1)


@pytest.fixture
def clock():
    return FrozenClock("2026-12-07")


@pytest.fixture
def registry(tmp_path, clock):
    return SqliteToolRegistry(tmp_path / "grooming.db", clock, secret="test-secret")


def confirmed(registry, tool, args, customer="C-101"):
    pending = registry.call(tool, dict(args), ctx(customer))
    assert pending.is_pending, pending
    return registry.call(
        tool,
        {**pending.data["args"], "confirm_token": pending.data["confirm_token"]},
        ctx(customer),
    )


def count(registry, sql, *params):
    return registry.conn.execute(sql, params).fetchone()[0]


LIVE = "SELECT COUNT(*) FROM bookings WHERE status = 'booked' AND booking_id NOT LIKE 'B-H%'"


# -- seed data -------------------------------------------------------------------------
def dump(conn):
    tables = ("customers", "pets", "services", "groomers", "slots", "bookings")
    return {
        t: [tuple(r) for r in conn.execute(f"SELECT * FROM {t} ORDER BY rowid")] for t in tables
    }


def test_the_seed_is_deterministic_and_changes_with_the_seed(tmp_path):
    first = open_database(tmp_path / "a.db", rng_seed=7)
    second = open_database(tmp_path / "b.db", rng_seed=7)
    other = open_database(tmp_path / "c.db", rng_seed=8)
    assert dump(first) == dump(second)
    assert dump(first)["pets"] != dump(other)["pets"]


def test_seed_data_is_synthetic(tmp_path):
    conn = open_database(tmp_path / "g.db")
    phones = [r["phone"] for r in conn.execute("SELECT phone FROM customers")]
    emails = [r["email"] for r in conn.execute("SELECT email FROM customers")]
    assert len(phones) == 10 and all(re.fullmatch(r"\+91 00000 \d{5}", p) for p in phones)
    assert all(e.endswith("@example.test") for e in emails)


def test_the_test_customers_start_clean_and_other_customers_have_history(tmp_path):
    conn = open_database(tmp_path / "g.db")
    own = conn.execute("SELECT COUNT(*) FROM bookings WHERE customer_id IN ('C-101', 'C-102')")
    assert own.fetchone()[0] == 0
    history = conn.execute("SELECT COUNT(*) FROM bookings WHERE booking_id LIKE 'B-H%'")
    assert history.fetchone()[0] >= 4
    assert conn.execute("SELECT MIN(date) FROM slots").fetchone()[0] == "2026-11-02"  # a Monday


def test_opening_an_existing_database_does_not_seed_it_again(tmp_path):
    path = tmp_path / "g.db"
    open_database(path).close()
    conn = open_database(path)
    assert conn.execute("SELECT COUNT(*) FROM groomers").fetchone()[0] == 2


# -- constraints ---------------------------------------------------------------------------
def test_the_constraints_stop_double_bookings_even_without_the_checks(registry):
    conn = registry.conn
    slot = repo.slot(conn, SAT_9_ASHA)
    pet = repo.pet(conn, "P-1")
    with repo.transaction(conn):
        repo.insert_booking(
            conn, "B-X1", "C-101", pet, "bath", slot, FrozenClock("2026-12-07").now()
        )
    other_slot = repo.slot(conn, SAT_10_ASHA)
    with pytest.raises(sqlite3.IntegrityError):  # the same pet twice on one day
        with repo.transaction(conn):
            repo.insert_booking(
                conn, "B-X2", "C-101", pet, "bath", other_slot, FrozenClock("2026-12-07").now()
            )
    with pytest.raises(sqlite3.IntegrityError):  # one slot, two active bookings
        with repo.transaction(conn):
            repo.insert_booking(
                conn,
                "B-X3",
                "C-102",
                repo.pet(conn, "P-3"),
                "bath",
                slot,
                FrozenClock("2026-12-07").now(),
            )


def test_constraint_violations_become_error_codes_not_crashes(registry, monkeypatch):
    confirmed(registry, "book_grooming", BOOK)  # Bruno, Saturday 09:00
    monkeypatch.setattr(registry, "_validate_book", lambda args, ctx: None)  # the checks miss it
    same_day = {"pet_id": "P-1", "service_type": "bath", "slot_id": SAT_10_ASHA}
    assert (
        confirmed(registry, "book_grooming", same_day).error_code
        == ErrorCode.ONE_BOOKING_PER_PET_DAY
    )
    same_slot = {"pet_id": "P-3", "service_type": "bath", "slot_id": SAT_9_ASHA}
    result = confirmed(registry, "book_grooming", same_slot, customer="C-102")
    assert result.error_code == ErrorCode.SLOT_TAKEN
    assert count(registry, LIVE) == 1


# -- concurrency ----------------------------------------------------------------------------
def test_two_processes_confirming_the_same_slot_book_it_once(tmp_path, clock):
    path = tmp_path / "grooming.db"
    main = SqliteToolRegistry(path, clock, secret="test-secret")
    first = main.call("book_grooming", dict(BOOK), ctx("C-101"))
    second_args = {"pet_id": "P-3", "service_type": "bath", "slot_id": SAT_9_ASHA}
    second = main.call("book_grooming", dict(second_args), ctx("C-102"))
    assert first.is_pending and second.is_pending

    results = {}
    barrier = threading.Barrier(2)

    def worker(customer, pending):
        registry = SqliteToolRegistry(path, clock, secret="test-secret")  # its own connection
        args = {**pending.data["args"], "confirm_token": pending.data["confirm_token"]}
        barrier.wait()
        results[customer] = registry.call(pending.data["tool"], args, ctx(customer))
        registry.close()

    threads = [
        threading.Thread(target=worker, args=("C-101", first)),
        threading.Thread(target=worker, args=("C-102", second)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    outcomes = sorted(r.status if r.is_ok else r.error_code for r in results.values())
    assert outcomes == ["SLOT_TAKEN", "ok"]
    assert count(main, "SELECT COUNT(*) FROM bookings WHERE slot_id = ?", SAT_9_ASHA) == 1


def test_a_busy_database_is_reported_as_db_locked(tmp_path, clock):
    path = tmp_path / "grooming.db"
    registry = SqliteToolRegistry(path, clock, secret="test-secret")
    pending = registry.call("book_grooming", dict(BOOK), ctx())
    args = {**pending.data["args"], "confirm_token": pending.data["confirm_token"]}
    registry.conn.execute("PRAGMA busy_timeout = 50")
    blocker = repo.connect(path)
    blocker.execute("BEGIN IMMEDIATE")
    try:
        assert registry.call("book_grooming", dict(args), ctx()).error_code == ErrorCode.DB_LOCKED
    finally:
        blocker.execute("ROLLBACK")
    assert registry.call("book_grooming", dict(args), ctx()).is_ok  # nothing was written meanwhile
    assert count(registry, LIVE) == 1


# -- idempotency ----------------------------------------------------------------------------------
def test_each_executed_confirmation_leaves_one_idempotency_row(registry):
    pending = registry.call("book_grooming", dict(BOOK), ctx())
    args = {**pending.data["args"], "confirm_token": pending.data["confirm_token"]}
    for _ in range(3):
        registry.call("book_grooming", dict(args), ctx())
    assert count(registry, "SELECT COUNT(*) FROM idempotency") == 1
    assert count(registry, LIVE) == 1
    assert count(registry, "SELECT status FROM pending_actions") == "done"


def test_a_booking_can_be_made_again_after_it_was_cancelled(registry):
    booking = confirmed(registry, "book_grooming", BOOK).data["booking"]
    confirmed(registry, "cancel_booking", {"booking_id": booking["booking_id"]})
    again = confirmed(registry, "book_grooming", BOOK)
    assert again.is_ok and again.data["booking"]["booking_id"] != booking["booking_id"]


def test_ids_are_sequential_and_a_failed_confirmation_is_recorded(registry):
    first = confirmed(registry, "book_grooming", BOOK).data["booking"]["booking_id"]
    assert first == "B-0001"
    pending = registry.call(
        "book_grooming", {**BOOK, "slot_id": SAT_10_ASHA, "pet_id": "P-2"}, ctx()
    )
    registry.take_slot(SAT_10_ASHA)
    args = {**pending.data["args"], "confirm_token": pending.data["confirm_token"]}
    assert registry.call("book_grooming", args, ctx()).error_code == ErrorCode.SLOT_TAKEN
    assert count(registry, "SELECT status FROM pending_actions WHERE id = 'PA-0002'") == "failed"


# -- fault injection ---------------------------------------------------------------------------------
def test_a_scheduled_fault_stops_the_call_before_the_tool_runs(registry):
    injector = FaultInjector(registry)
    injector.fail_next("list_pets", ErrorCode.TIMEOUT)
    assert injector.call("list_pets", {}, ctx()).error_code == ErrorCode.TIMEOUT
    assert injector.call("list_pets", {}, ctx()).is_ok
    assert [(f.tool, f.kind) for f in injector.injected] == [("list_pets", "before")]


def test_a_lost_reply_commits_the_write_and_a_retry_finds_it(registry):
    injector = FaultInjector(registry)
    injector.lose_next_response("book_grooming")
    pending = injector.call("book_grooming", dict(BOOK), ctx())
    assert pending.is_pending  # lost replies only hit a confirmed write
    args = {**pending.data["args"], "confirm_token": pending.data["confirm_token"]}
    assert injector.call("book_grooming", dict(args), ctx()).error_code == ErrorCode.TIMEOUT
    assert count(registry, LIVE) == 1
    retry = injector.call("book_grooming", dict(args), ctx())
    assert retry.is_already_done and count(registry, LIVE) == 1


def test_a_crash_after_the_commit_is_safe_after_a_restart(tmp_path, clock):
    path = tmp_path / "grooming.db"
    first = FaultInjector(SqliteToolRegistry(path, clock, secret="test-secret"))
    first.crash_next("book_grooming")
    pending = first.call("book_grooming", dict(BOOK), ctx())
    args = {**pending.data["args"], "confirm_token": pending.data["confirm_token"]}
    with pytest.raises(SimulatedCrash):
        first.call("book_grooming", dict(args), ctx())
    restarted = SqliteToolRegistry(path, clock, secret="test-secret")  # a new process
    assert restarted.call("book_grooming", dict(args), ctx()).is_already_done
    assert count(restarted, LIVE) == 1


def test_random_faults_repeat_exactly_for_the_same_seed(registry):
    def run(seed):
        injector = FaultInjector(registry, seed=seed, rates={"list_pets": 0.4})
        return [injector.call("list_pets", {}, ctx()).status for _ in range(60)], injector.injected

    first, second = run(3), run(3)
    assert first == second and "error" in first[0] and "ok" in first[0]
    assert run(4)[0] != first[0]
    assert {f.code for f in first[1]} <= {"TIMEOUT", "DB_LOCKED"}
