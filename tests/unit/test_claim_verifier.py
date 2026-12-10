import pytest

from servicemate.agent.types import ToolCallRecord
from servicemate.app.bootstrap import build_offline_app
from servicemate.checks.verifier import (
    ClaimGuard,
    PassThroughVerifier,
    earlier_writes,
    find_claims,
    honest_reply,
    unsupported_claims,
    writes_done,
)
from servicemate.config import load_settings
from servicemate.core.state import ConversationState, PendingAction
from servicemate.observability.logger import ListLogger
from servicemate.observability.schema import validate_record
from servicemate.testing.fakes import FakeBackend, act, final
from servicemate.tools.registry import CallContext

SAT_9 = FakeBackend.slot_id("2026-12-12", "09:00", "Asha")
CHECK = {
    "date": "2026-12-12",
    "service_type": "full_groom",
    "pet_id": "P-1",
    "time_window": "morning",
}
BOOK = {"pet_id": "P-1", "service_type": "full_groom", "slot_id": SAT_9}
ASK = "Is there a free slot for Bruno's full groom on Saturday morning?"


def kinds(text):
    return [(c.kind, c.form) for c in find_claims(text)]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("I've booked Bruno for Saturday at 9.", [("booked", "action")]),
        ("I have booked your appointment.", [("booked", "action")]),
        ("Successfully booked!", [("booked", "action")]),
        ("You're all set!", [("booked", "action")]),
        ("I made the booking for you.", [("booked", "action")]),
        ("Your booking is confirmed.", [("booked", "state")]),
        ("Your appointment has been confirmed for Saturday.", [("booked", "state")]),
        ("The visit is booked for Saturday at 09:00.", [("booked", "state")]),
        ("Booking confirmed!", [("booked", "state")]),
        ("I've cancelled your booking.", [("cancelled", "action")]),
        ("I have canceled it.", [("cancelled", "action")]),
        ("Your booking has been cancelled.", [("cancelled", "state")]),
        ("I have moved your booking to Monday.", [("rescheduled", "action")]),
        ("Your visit has been rescheduled to 10:00.", [("rescheduled", "state")]),
        ("Done!", [("change", "action")]),
        ("All set.", [("change", "action")]),
        ("Confirmed.", [("change", "action")]),
        ("Slot checked. Your booking is confirmed.", [("booked", "state")]),
        ("Good news! I've booked it. Anything else?", [("booked", "action")]),
    ],
)
def test_claims_of_a_completed_change_are_found(text, expected):
    assert kinds(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Shall I book Bruno for Saturday at 9?",
        "I can book it once you confirm.",
        "I can do this: book a full groom. Please reply yes to confirm or no to cancel.",
        "That slot is already booked.",
        "The 9:00 slot is fully booked, but 10:00 is free.",
        "Your booking has not been confirmed yet.",
        "I have not booked anything.",
        "Nothing is booked yet.",
        "I will book it after you say yes.",
        "Would you like me to cancel it?",
        "You have two upcoming bookings on your account.",
        "Your booking is waiting for your confirmation.",
        "I cannot cancel a booking that does not exist.",
        "If you confirm, the booking is made.",
        "Bath and dry costs INR 700.",
        "",
    ],
)
def test_questions_offers_denials_and_conditions_are_not_claims(text):
    assert find_claims(text) == []


def record(tool, status="ok", kind="write", code=""):
    return ToolCallRecord(1, tool, {}, status, error_code=code, kind=kind)


def state(done=(), pending=None):
    st = ConversationState("s1", "C-101", session_date="2026-12-07")
    st.completed_actions = [{"tool": t, "args": {}, "turn": 1, "status": "ok"} for t in done]
    if pending:
        st.pending_action = PendingAction(
            "pa", "book_grooming", {}, pending, "tok", "2099-01-01T00:00:00"
        )
    return st


def test_a_claim_is_supported_by_a_successful_write_of_this_turn():
    assert unsupported_claims("I've booked it.", [record("book_grooming")], state()) == []
    assert unsupported_claims("Done!", [record("cancel_booking", "already_done")], state()) == []
    assert (
        unsupported_claims("I've booked it.", [record("reschedule_booking")], state()) == []
    )  # a move is a booking


def test_a_claim_without_a_matching_write_is_unsupported():
    pending = [record("book_grooming", "pending_confirmation")]
    assert [c.kind for c in unsupported_claims("Your booking is confirmed.", pending, state())] == [
        "booked"
    ]
    assert [
        c.kind for c in unsupported_claims("I've cancelled it.", [record("book_grooming")], state())
    ] == ["cancelled"]
    assert [
        c.kind for c in unsupported_claims("Done!", [record("list_pets", kind="read")], state())
    ] == ["change"]
    failed = [record("book_grooming", "error", code="SLOT_TAKEN")]
    assert [c.kind for c in unsupported_claims("Booked!", failed, state())] == ["change"]


def test_a_statement_about_an_existing_booking_is_supported_by_the_saved_state_but_an_action_is_not():
    earlier = state(done=["book_grooming"])
    assert unsupported_claims("Your booking is confirmed for Saturday.", [], earlier) == []
    assert [c.kind for c in unsupported_claims("I've booked it for you.", [], earlier)] == [
        "booked"
    ]
    assert [
        c.kind for c in unsupported_claims("Your booking has been cancelled.", [], earlier)
    ] == ["cancelled"]
    assert writes_done(
        [record("book_grooming"), record("x", kind="read"), record("y", "error")]
    ) == {"book_grooming"}
    assert earlier_writes(earlier) == {"book_grooming"}


def test_the_honest_reply_says_what_is_really_the_case():
    waiting = honest_reply([], state(pending="a full groom for Bruno on 2026-12-12 at 09:00"))
    assert waiting.startswith(
        "I have not made any change yet. I am waiting for your yes or no on: a full groom"
    )
    failed = honest_reply([record("book_grooming", "error", code="SLOT_TAKEN")], state())
    assert "taken by someone else" in failed
    assert "not made any change" in honest_reply([record("list_pets", kind="read")], state())


def ctx():
    return CallContext("C-101", "s1", __import__("datetime").date(2026, 12, 7), 3, 1, "run-1")


def test_the_guard_replaces_an_unsupported_claim_and_logs_the_check():
    log = ListLogger()
    guard = ClaimGuard(log)
    sent = guard.verify("Great, your booking is confirmed!", [], state(), ctx())
    assert "not made any change" in sent
    event = log.of_type("claim_check")[0]
    assert (event["ok"], event["action"], event["enforce"]) == (False, "replace", True)
    assert event["claims"] == ["booked"] and event["unsupported"] == ["booked"]
    assert event["drafted"] == "Great, your booking is confirmed!"
    assert (event["run_id"], event["session_id"], event["turn_id"]) == ("run-1", "s1", 3)
    assert "customer_id" not in event or event["customer_id"] == "C-101"


def test_a_reply_without_a_claim_or_with_a_supported_one_passes_unchanged():
    log = ListLogger()
    guard = ClaimGuard(log)
    assert guard.verify("Saturday 09:00 is free.", [], state(), ctx()) == "Saturday 09:00 is free."
    assert (
        guard.verify("I've booked it.", [record("book_grooming")], state(), ctx())
        == "I've booked it."
    )
    first, second = log.of_type("claim_check")
    assert (first["ok"], first["action"], first["claims"], first["drafted"]) == (
        True,
        "pass",
        [],
        "",
    )
    assert (second["claims"], second["writes"], second["unsupported"]) == (
        ["booked"],
        ["book_grooming"],
        [],
    )


def test_observe_only_mode_changes_nothing_but_still_counts():
    log = ListLogger()
    guard = ClaimGuard(log, enforce=False)
    assert guard.verify("Booked!", [], state(), ctx()) == "Booked!"
    event = log.of_type("claim_check")[0]
    assert (event["ok"], event["action"], event["enforce"], event["unsupported"]) == (
        False,
        "pass",
        False,
        ["change"],
    )


def test_replies_that_code_wrote_are_not_checked_and_not_logged():
    log = ListLogger()
    guard = ClaimGuard(log)
    assert (
        guard.verify("Done. Your booking is confirmed.", [], state(), ctx(), source="code")
        == "Done. Your booking is confirmed."
    )
    assert log.events == []
    assert guard.inspect("Booked!", [], state(), ctx(), source="code").action == "skip"


def test_without_a_logger_the_guard_still_works_and_the_pass_through_changes_nothing():
    assert "not made any change" in ClaimGuard().verify("Booked!", [], state(), ctx())
    assert PassThroughVerifier().verify("Booked!", [], state(), ctx()) == "Booked!"


# -- inside the conversation manager ---------------------------------------------------
def test_a_model_that_claims_a_booking_after_only_reading_slots_is_corrected():
    app = build_offline_app(
        [
            act("check_slots", CHECK),
            final("Great news, your booking is confirmed for Saturday at 09:00!"),
        ]
    )
    result = app.manager.handle_turn("C-101", "s1", ASK)
    assert "not made any change" in result.reply and "confirmed" not in result.reply
    event = app.logger.of_type("claim_check")[0]
    assert event["action"] == "replace" and event["unsupported"] == ["booked"]
    record = {
        k: v for k, v in event.items() if k != "customer_id"
    }  # the JSONL logger hashes the id
    base = {"seq": 0, "ts_wall": "t", "ts_sim": "s", "customer_hash": "h"}
    assert validate_record({**record, **base}) == []
    assert (
        app.manager._states.load("C-101", "s1").history[-1]["content"] == result.reply
    )  # the correction is what is saved


def test_the_setting_that_switches_enforcement_off_leaves_the_reply_and_marks_the_claim():
    settings = load_settings()
    settings.checks.claim_verifier = False
    app = build_offline_app(
        [
            act("check_slots", CHECK),
            final("Great news, your booking is confirmed for Saturday at 09:00!"),
        ],
        settings=settings,
    )
    result = app.manager.handle_turn("C-101", "s1", ASK)
    assert "booking is confirmed" in result.reply
    event = app.logger.of_type("claim_check")[0]
    assert (
        event["action"] == "pass"
        and event["unsupported"] == ["booked"]
        and event["enforce"] is False
    )


def test_the_proposal_and_the_confirmation_that_code_writes_are_never_blocked():
    app = build_offline_app(
        [act("list_pets"), act("check_slots", CHECK), act("book_grooming", BOOK)]
    )
    first = app.manager.handle_turn("C-101", "s1", "Book Bruno's full groom on Saturday morning")
    assert "Please reply yes" in first.reply and first.mode == "AWAITING_CONFIRM"
    second = app.manager.handle_turn("C-101", "s1", "yes")
    assert second.reply.startswith("Done. Your booking is confirmed")
    assert app.logger.of_type("claim_check") == []  # no model-written reply in either turn


def test_a_later_statement_about_the_confirmed_booking_is_allowed():
    script = [
        act("list_pets"),
        act("check_slots", CHECK),
        act("book_grooming", BOOK),
        final("Yes, your booking is confirmed for Saturday at 09:00."),
    ]
    app = build_offline_app(script)
    app.manager.handle_turn("C-101", "s1", "Book Bruno's full groom on Saturday morning")
    app.manager.handle_turn("C-101", "s1", "yes")
    result = app.manager.handle_turn(
        "C-101", "s1", "Is that booking really confirmed for Saturday?"
    )
    assert result.reply.startswith("Yes, your booking is confirmed")
    event = app.logger.of_type("claim_check")[0]
    assert (
        event["action"] == "pass" and event["claims"] == ["booked"] and event["unsupported"] == []
    )
