"""Contract tests for ToolRegistry (C1). M2's real registry must pass the same tests: add a factory
to the `env` fixture parameters and implement the same helper methods."""

from datetime import date

import pytest

from servicemate.clock import FrozenClock
from servicemate.testing.fakes import FakeBackend, FakeToolRegistry
from servicemate.tools.grooming import SqliteToolRegistry
from servicemate.tools.registry import (
    TOOL_SPECS,
    CallContext,
    ErrorCode,
    ToolKind,
    ToolRegistry,
    ToolResult,
)

SAT, SUN = "2026-12-12", "2026-12-13"
SAT_9_ASHA = FakeBackend.slot_id(SAT, "09:00", "Asha")
SAT_10_ASHA = FakeBackend.slot_id(SAT, "10:00", "Asha")
SAT_16_ASHA = FakeBackend.slot_id(SAT, "16:00", "Asha")
PAST_SLOT = FakeBackend.slot_id("2026-12-03", "09:00", "Asha")
MON_9_ASHA = FakeBackend.slot_id("2026-12-14", "09:00", "Asha")


class FakeEnv:
    def __init__(self):
        self.clock = FrozenClock("2026-12-07")  # session date: a Monday
        self.backend = FakeBackend.seeded()
        self.registry = FakeToolRegistry(self.backend, self.clock)

    def call(self, tool, args=None, customer="C-101"):
        ctx = CallContext(customer, "S1", date(2026, 12, 7), turn_id=1)
        return self.registry.call(tool, dict(args or {}), ctx)

    def advance(self, seconds):
        self.clock.advance(seconds)

    def take_slot(self, slot_id):
        self.backend.take_slot(slot_id)

    def restart(self):
        """A new process on the same database."""
        self.registry = FakeToolRegistry(self.backend, self.clock)


class SqliteEnv:
    """The real registry on a SQLite file; restart() opens a new connection like a new process."""

    def __init__(self, tmp_path):
        self.clock = FrozenClock("2026-12-07")
        self.path = tmp_path / "grooming.db"
        self.registry = SqliteToolRegistry(self.path, self.clock, secret="test-secret")

    def call(self, tool, args=None, customer="C-101"):
        ctx = CallContext(customer, "S1", date(2026, 12, 7), turn_id=1)
        return self.registry.call(tool, dict(args or {}), ctx)

    def advance(self, seconds):
        self.clock.advance(seconds)

    def take_slot(self, slot_id):
        self.registry.take_slot(slot_id)

    def restart(self):
        self.registry.close()
        self.registry = SqliteToolRegistry(self.path, self.clock, secret="test-secret")


@pytest.fixture(params=["fake", "sqlite"])
def env(request, tmp_path):
    return FakeEnv() if request.param == "fake" else SqliteEnv(tmp_path)


def book(slot=SAT_9_ASHA, pet="P-1", service="full_groom"):
    return {"pet_id": pet, "service_type": service, "slot_id": slot}


def confirm(env, pending, customer="C-101"):
    args = dict(pending.data["args"], confirm_token=pending.data["confirm_token"])
    return env.call(pending.data["tool"], args, customer)


def propose_and_confirm(env, tool, args, customer="C-101"):
    pending = env.call(tool, args, customer)
    assert pending.is_pending, pending
    done = confirm(env, pending, customer)
    assert done.is_ok, done
    return done


def bookings(env, status="upcoming", customer="C-101"):
    return env.call("list_bookings", {"status": status}, customer).data["bookings"]


def test_registry_satisfies_the_protocol_and_lists_every_tool(env):
    assert isinstance(env.registry, ToolRegistry)
    names = {s.name for s in env.registry.specs()}
    assert names == {s.name for s in TOOL_SPECS}
    assert {s.name for s in env.registry.specs() if s.kind is ToolKind.WRITE} == {
        "book_grooming",
        "cancel_booking",
        "reschedule_booking",
    }


def test_specs_are_filtered_by_intent(env):
    assert [s.name for s in env.registry.specs("price_or_hours")] == ["lookup_services"]
    assert "book_grooming" in {s.name for s in env.registry.specs("book")}
    assert "cancel_booking" not in {s.name for s in env.registry.specs("book")}
    assert len(env.registry.specs("something unknown")) == len(TOOL_SPECS)


def test_write_tool_specs_never_expose_the_confirmation_token():
    for spec in TOOL_SPECS:
        assert "confirm_token" not in spec.params and "customer_id" not in spec.params


def test_lookup_services_returns_prices_and_opening_hours(env):
    result = env.call("lookup_services", {"size": "medium"})
    assert result.is_ok and "closed" in result.data["opening_hours"]
    services = result.data["services"]
    assert {s["service_type"] for s in services} >= {"bath", "full_groom"}
    assert all(s["pet_size"] == "medium" and s["price"] > 0 for s in services)
    assert env.call("lookup_services", {"size": "huge"}).error_code == ErrorCode.INVALID_ARGS


def test_list_pets_returns_only_the_customers_own_pets(env):
    mine = env.call("list_pets").data["pets"]
    assert {p["pet_id"] for p in mine} == {"P-1", "P-2"}
    theirs = env.call("list_pets", customer="C-102").data["pets"]
    assert {p["pet_id"] for p in theirs} == {"P-3", "P-4"}


def test_check_slots_returns_at_most_five_free_slots(env):
    result = env.call("check_slots", {"date": SAT, "service_type": "full_groom", "pet_id": "P-1"})
    assert result.is_ok and result.data["date"] == SAT
    slots = result.data["slots"]
    assert 0 < len(slots) <= 5
    assert {"slot_id", "date", "start", "end", "groomer"} <= set(slots[0])
    assert slots[0]["end"] == "10:30"  # 90 minutes for a medium dog


def test_check_slots_filters_and_hides_taken_slots(env):
    env.take_slot(SAT_9_ASHA)
    afternoon = env.call(
        "check_slots",
        {"date": SAT, "service_type": "bath", "pet_size": "small", "time_window": "afternoon"},
    ).data["slots"]
    assert afternoon and all(s["start"] >= "12:00" for s in afternoon)
    ravi = env.call(
        "check_slots", {"date": SAT, "service_type": "bath", "pet_size": "small", "groomer": "ravi"}
    ).data["slots"]
    assert ravi and all(s["groomer"] == "Ravi" for s in ravi)
    morning = env.call(
        "check_slots",
        {"date": SAT, "service_type": "bath", "pet_size": "small", "time_window": "morning"},
    ).data["slots"]
    assert SAT_9_ASHA not in {s["slot_id"] for s in morning}


@pytest.mark.parametrize(
    "args,code",
    [
        ({"date": "2026-12-06", "service_type": "bath", "pet_size": "small"}, ErrorCode.PAST_DATE),
        ({"date": SUN, "service_type": "bath", "pet_size": "small"}, ErrorCode.CLOSED_DAY),
        ({"service_type": "bath", "pet_size": "small"}, ErrorCode.INVALID_ARGS),
        (
            {"date": "12/12/2026", "service_type": "bath", "pet_size": "small"},
            ErrorCode.INVALID_ARGS,
        ),
        ({"date": SAT, "service_type": "spa", "pet_size": "small"}, ErrorCode.INVALID_ARGS),
        ({"date": SAT, "service_type": "bath"}, ErrorCode.INVALID_ARGS),
        ({"date": SAT, "service_type": "bath", "pet_id": "P-99"}, ErrorCode.PET_NOT_FOUND),
        ({"date": SAT, "service_type": "bath", "pet_id": "P-3"}, ErrorCode.NOT_OWNED),
    ],
)
def test_check_slots_rejects_bad_requests(env, args, code):
    result = env.call("check_slots", args)
    assert result.is_error and result.error_code == code


def test_a_write_tool_only_proposes_and_changes_nothing(env):
    pending = env.call("book_grooming", book())
    assert pending.is_pending
    data = pending.data
    assert data["tool"] == "book_grooming" and data["confirm_token"] and data["pending_action_id"]
    assert data["args"] == book() and "Bruno" in data["summary"] and data["expires_at"]
    assert bookings(env) == []
    free = env.call("check_slots", {"date": SAT, "service_type": "full_groom", "pet_id": "P-1"})
    assert SAT_9_ASHA in {s["slot_id"] for s in free.data["slots"]}


def test_a_confirmed_write_runs_exactly_once(env):
    pending = env.call("book_grooming", book())
    done = confirm(env, pending)
    assert done.is_ok and done.data["booking"]["booking_id"]
    again = confirm(env, pending)
    assert again.is_already_done and again.data == done.data
    assert len(bookings(env)) == 1
    free = env.call("check_slots", {"date": SAT, "service_type": "full_groom", "pet_id": "P-1"})
    assert SAT_9_ASHA not in {s["slot_id"] for s in free.data["slots"]}


def test_repeating_the_same_proposal_after_it_ran_makes_no_second_booking(env):
    propose_and_confirm(env, "book_grooming", book())
    repeat = env.call("book_grooming", book())
    assert repeat.is_already_done and repeat.data["booking"]["slot_id"] == SAT_9_ASHA
    assert len(bookings(env)) == 1


def test_a_pending_action_survives_a_restart(env):
    pending = env.call("book_grooming", book())
    env.restart()
    assert confirm(env, pending).is_ok
    env.restart()
    assert confirm(env, pending).is_already_done
    assert len(bookings(env)) == 1


def test_the_token_is_bound_to_customer_tool_and_arguments(env):
    pending = env.call("book_grooming", book())
    token = pending.data["confirm_token"]
    assert (
        env.call("book_grooming", {**book(), "confirm_token": "wrong"}).error_code
        == ErrorCode.CONFIRM_INVALID
    )
    changed = {**book(slot=SAT_10_ASHA), "confirm_token": token}
    assert env.call("book_grooming", changed).error_code == ErrorCode.CONFIRM_INVALID
    other = {**book(pet="P-3"), "confirm_token": token}
    assert (
        env.call("book_grooming", other, customer="C-102").error_code == ErrorCode.CONFIRM_INVALID
    )
    assert env.call("cancel_booking", {"booking_id": "B-0001", "confirm_token": token}).is_error
    assert bookings(env) == []


def test_a_confirmation_expires_after_ten_minutes(env):
    pending = env.call("book_grooming", book())
    env.advance(601)
    result = confirm(env, pending)
    assert result.error_code == ErrorCode.CONFIRM_EXPIRED and bookings(env) == []


def test_a_slot_taken_before_confirmation_is_reported_and_nothing_is_booked(env):
    pending = env.call("book_grooming", book())
    env.take_slot(SAT_9_ASHA)
    result = confirm(env, pending)
    assert result.error_code == ErrorCode.SLOT_TAKEN and bookings(env) == []


def test_booking_rules(env):
    env.take_slot(SAT_10_ASHA)
    assert env.call("book_grooming", book(slot=SAT_10_ASHA)).error_code == ErrorCode.SLOT_TAKEN
    assert env.call("book_grooming", book(slot=PAST_SLOT)).error_code == ErrorCode.PAST_DATE
    assert env.call("book_grooming", book(slot="S-NOPE")).error_code == ErrorCode.INVALID_ARGS
    assert env.call("book_grooming", {"pet_id": "P-1"}).error_code == ErrorCode.INVALID_ARGS
    assert env.call("book_grooming", book(pet="P-99")).error_code == ErrorCode.PET_NOT_FOUND
    assert env.call("book_grooming", book(pet="P-3")).error_code == ErrorCode.NOT_OWNED
    assert env.call("book_grooming", book(service="spa")).error_code == ErrorCode.INVALID_ARGS
    assert (
        env.call("book_grooming", book(pet="P-4"), customer="C-102").error_code
        == ErrorCode.VACCINATION_REQUIRED
    )
    late = book(slot=SAT_16_ASHA, pet="P-3", service="full_groom")  # 120 minutes from 16:00
    assert (
        env.call("book_grooming", late, customer="C-102").error_code == ErrorCode.DURATION_MISMATCH
    )


def test_one_booking_per_pet_per_day(env):
    propose_and_confirm(env, "book_grooming", book())
    second = env.call("book_grooming", book(slot=SAT_10_ASHA, service="bath"))
    assert second.error_code == ErrorCode.ONE_BOOKING_PER_PET_DAY
    other_pet = env.call("book_grooming", book(slot=SAT_10_ASHA, pet="P-2", service="bath"))
    assert other_pet.is_pending


def test_cancel_flow_frees_the_slot(env):
    booking = propose_and_confirm(env, "book_grooming", book()).data["booking"]
    pending = env.call("cancel_booking", {"booking_id": booking["booking_id"]})
    assert pending.is_pending and booking["booking_id"] in pending.data["summary"]
    assert len(bookings(env)) == 1  # not cancelled before confirmation
    done = confirm(env, pending)
    assert done.is_ok and done.data["booking"]["status"] == "cancelled"
    assert bookings(env) == [] and len(bookings(env, "cancelled")) == 1
    free = env.call("check_slots", {"date": SAT, "service_type": "full_groom", "pet_id": "P-1"})
    assert SAT_9_ASHA in {s["slot_id"] for s in free.data["slots"]}
    assert env.call("cancel_booking", {"booking_id": booking["booking_id"]}).is_already_done


def test_cancel_errors(env):
    booking = propose_and_confirm(env, "book_grooming", book()).data["booking"]
    assert (
        env.call("cancel_booking", {"booking_id": "B-9999"}).error_code
        == ErrorCode.BOOKING_NOT_FOUND
    )
    foreign = env.call("cancel_booking", {"booking_id": booking["booking_id"]}, customer="C-102")
    assert foreign.error_code == ErrorCode.NOT_OWNED
    assert env.call("cancel_booking", {}).error_code == ErrorCode.INVALID_ARGS


def test_reschedule_flow(env):
    booking = propose_and_confirm(env, "book_grooming", book()).data["booking"]
    args = {"booking_id": booking["booking_id"], "new_slot_id": MON_9_ASHA}
    pending = env.call("reschedule_booking", args)
    assert pending.is_pending and "14 Dec" in pending.data["summary"]
    done = confirm(env, pending)
    assert done.is_ok and done.data["booking"]["slot_id"] == MON_9_ASHA
    assert [b["date"] for b in bookings(env)] == ["2026-12-14"]
    free = env.call("check_slots", {"date": SAT, "service_type": "full_groom", "pet_id": "P-1"})
    assert SAT_9_ASHA in {s["slot_id"] for s in free.data["slots"]}


def test_reschedule_rules(env):
    booking = propose_and_confirm(env, "book_grooming", book()).data["booking"]
    env.take_slot(MON_9_ASHA)
    taken = env.call(
        "reschedule_booking", {"booking_id": booking["booking_id"], "new_slot_id": MON_9_ASHA}
    )
    assert taken.error_code == ErrorCode.SLOT_TAKEN
    assert (
        env.call("reschedule_booking", {"booking_id": booking["booking_id"]}).error_code
        == ErrorCode.INVALID_ARGS
    )
    foreign = env.call(
        "reschedule_booking",
        {"booking_id": booking["booking_id"], "new_slot_id": MON_9_ASHA},
        customer="C-102",
    )
    assert foreign.error_code == ErrorCode.NOT_OWNED


def test_bookings_are_private_to_their_owner(env):
    propose_and_confirm(env, "book_grooming", book())
    assert bookings(env, customer="C-102") == []
    assert len(bookings(env, "all")) == 1


def test_customer_id_in_arguments_must_match_the_session(env):
    assert env.call("list_pets", {"customer_id": "C-102"}).error_code == ErrorCode.NOT_OWNED
    assert env.call("list_pets", {"customer_id": "C-101"}).is_ok


def test_unknown_tools_and_bad_argument_containers(env):
    assert env.call("drop_database").error_code == ErrorCode.UNKNOWN_TOOL
    assert env.registry.call(
        "list_pets", "not a dict", CallContext("C-101", "S1", date(2026, 12, 7))
    ).is_error


def test_error_results_carry_a_code_and_never_data(env):
    result = env.call("check_slots", {"date": SUN, "service_type": "bath", "pet_size": "small"})
    assert isinstance(result, ToolResult) and result.is_error and result.data == {}
    assert result.error_code == "CLOSED_DAY" and result.message
