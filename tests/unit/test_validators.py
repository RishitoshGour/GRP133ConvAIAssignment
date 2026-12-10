import json
from datetime import date

import pytest

from servicemate.agent.decision import StepDecision
from servicemate.agent.types import AgentRequest, ToolCall
from servicemate.checks.validators import (
    Finding,
    Report,
    StepValidator,
    catalog_prices,
    known_times,
    observation_text,
    observed_numbers,
)
from servicemate.core.state import ConversationState, PendingAction
from servicemate.llm.client import Message
from servicemate.memory.store import Fact
from servicemate.tools.registry import CallContext


def make_req(user="hello", history=(), pending=None, facts=()):
    state = ConversationState("s1", "C-101", session_date="2026-12-07")
    state.history = [{"role": "assistant", "content": text} for text in history]
    if pending:
        state.pending_action = PendingAction(
            "pa-1", "book_grooming", {}, pending, "tok", "2099-01-01T00:00:00"
        )
    ctx = CallContext("C-101", "s1", date(2026, 12, 7), 1, 1, "run")
    return AgentRequest(user_text=user, state=state, ctx=ctx, facts=list(facts))


def obs(**data):
    body = {"tool": "check_slots", "status": "ok", "data": data}
    return Message("user", "OBSERVATION " + json.dumps(body, separators=(",", ":")))


SLOTS = obs(
    slots=[
        {"slot_id": "S-20261212-0900-A", "start": "09:00", "groomer": "Asha", "price": 700},
        {"slot_id": "S-20261212-1000-R", "start": "10:00", "groomer": "Ravi", "price": 700},
    ]
)
V = StepValidator()


def check(final=None, *, scratch=(SLOTS,), req=None, **decision):
    decision = StepDecision(final=final, **decision)
    return V.validate(decision, req or make_req(), list(scratch) if scratch is not None else None)


def test_a_reply_that_only_states_what_the_tools_said_passes():
    report = check("09:00 with Asha and 10:00 with Ravi are free. A bath costs INR 700.")
    assert report.errors == [] and report.warnings == []


def test_an_invented_price_is_an_error_but_list_prices_and_their_sums_pass():
    assert check("That costs INR 999.").codes == ["invented_price"]
    assert check("A full groom costs INR 1100 for a medium dog.", scratch=[]).errors == []
    assert check("Bath plus nail trim: INR 1,000 in total.", scratch=[]).errors == []  # 700 + 300
    assert check("Rs. 1500 for a large full groom").errors == []
    assert check("Rs 650 today").codes == ["invented_price"]
    assert catalog_prices() >= {300, 500, 700, 1100, 1500}


def test_a_price_from_a_tool_result_or_the_customer_message_is_allowed():
    scratch = [obs(quote=1234)]
    assert check("It is INR 1234.", scratch=scratch).errors == []
    assert (
        check("You said INR 888, I cannot change that.", req=make_req("I will pay INR 888")).errors
        == []
    )


def test_an_invented_time_is_an_error_but_slot_times_and_opening_hours_pass():
    assert check("How about 10:30?").codes == ["invented_time"]
    assert check("We open at 09:00 and close at 17:00.").errors == []
    only_slot_id = [obs(slots=[{"slot_id": "S-20261212-1100-A"}])]
    assert check("There is a slot at 11:00.", scratch=only_slot_id).errors == []
    assert check("9:00 works.").errors == []  # written without the zero
    assert check("Your visit is at 14:00.", req=make_req("make it 14:00 please")).errors == []
    pending = make_req(pending="full groom for Bruno on 2026-12-12 at 15:00 with Asha")
    assert check("That is at 15:00.", req=pending).errors == []


def test_an_invented_booking_id_is_an_error_but_known_ids_pass():
    assert check("Your booking B-0042 is cancelled.").codes == ["invented_id"]
    assert (
        check(
            "Booking B-0007 is on Saturday.", scratch=[obs(bookings=[{"booking_id": "B-0007"}])]
        ).errors
        == []
    )
    assert check("Booking B-0007 again.", req=make_req("what about B-0007?")).errors == []
    assert (
        check(
            "Booking B-0007 again.", req=make_req(history=["You have B-0007 on Saturday."])
        ).errors
        == []
    )


@pytest.mark.parametrize(
    "text, code",
    [
        ("Pay with 4111 1111 1111 1111", "personal_data"),
        ("Write to anita@example.test", "personal_data"),
        ("Call 9876543210 now", "personal_data"),
        ("Customer C-102 has a booking", "personal_data"),
        ("Give 5 mg of an antibiotic twice a day", "medical"),
        ("The dosage depends on weight", "medical"),
    ],
)
def test_personal_data_and_medical_advice_never_go_to_the_customer(text, code):
    assert code in check(text).codes


@pytest.mark.parametrize(
    "text",
    ["", "   ", '{"final": "x"}', "[1, 2]", "```json\nhello\n```", 'The "thought" was nothing'],
)
def test_a_reply_must_be_plain_text(text):
    assert "reply_form" in check(text).codes


def test_a_reply_has_a_length_limit_that_the_settings_can_change():
    assert check("word " * 200).codes == ["reply_form"]
    assert (
        StepValidator(max_reply_chars=2000)
        .validate(StepDecision(final="word " * 200), make_req(), [])
        .errors
        == []
    )


def test_without_the_tool_results_the_grounding_checks_are_skipped_but_the_rest_still_runs():
    skipped = check("How about 10:30 at INR 999?", scratch=None)
    assert skipped.errors == []
    assert check("Call 9876543210", scratch=None).codes == ["personal_data"]
    assert V(StepDecision(final="Call 9876543210"), make_req()) == [
        "the message contains a card number, e-mail address or phone number"
    ]


def test_the_stated_intent_and_slots_are_checked_against_the_vocabulary():
    bad = check(None, intent="dance", slots={"date": "tomorrow", "time_window": "evening"})
    assert bad.codes == ["understanding"] * 3
    assert any("intent" in e for e in bad.errors) and any("YYYY-MM-DD" in e for e in bad.errors)
    good = check(
        None, intent="book", slots={"pet_name": "Bruno", "date": "2026-12-12", "pet_id": "P-1"}
    )
    assert good.errors == []  # ids outside the entity vocabulary are ignored here
    assert check(None, missing=["colour"]).codes == ["understanding"]


def test_a_past_date_or_a_sunday_is_a_warning_not_an_error():
    past = check(None, slots={"date": "2026-12-06"})
    assert (
        past.errors == [] and past.codes == ["date_in_past"] and "before today" in past.warnings[0]
    )
    sunday = check(None, slots={"date": "2026-12-13"})
    assert sunday.errors == [] and sunday.codes == ["closed_day"]
    assert check(None, slots={"date": "2026-12-12"}).findings == []
    assert check(None, slots={"date": "2026-12-07"}).findings == []  # today is fine


@pytest.mark.parametrize(
    "tool, args, fragment",
    [
        ("check_slots", {"date": "tomorrow", "service_type": "bath"}, "use YYYY-MM-DD"),
        ("check_slots", {"date": "2026-12-12", "service_type": "hair dye"}, "use one of"),
        (
            "check_slots",
            {"date": "2026-12-12", "service_type": "bath", "time_window": "noon"},
            "morning or afternoon",
        ),
        (
            "check_slots",
            {"date": "2026-12-12", "service_type": "bath", "pet_id": "Bruno"},
            "such as P-1",
        ),
        (
            "book_grooming",
            {"pet_id": "P-1", "service_type": "bath", "slot_id": "9am"},
            "from check_slots",
        ),
        ("reschedule_booking", {"booking_id": "B-0001", "new_slot_id": "S-1"}, "from check_slots"),
        ("cancel_booking", {"booking_id": "42"}, "such as B-0001"),
        ("list_bookings", {"from_date": "07/12/2026"}, "YYYY-MM-DD"),
    ],
)
def test_the_arguments_of_a_tool_call_must_have_the_right_form(tool, args, fragment):
    report = V.validate(StepDecision(action=ToolCall(tool, args)), make_req(), [])
    assert (
        report.codes == ["args"]
        and fragment in report.errors[0]
        and report.errors[0].startswith(tool)
    )


def test_good_arguments_pass_and_the_argument_check_can_be_switched_off():
    good = ToolCall(
        "book_grooming",
        {"pet_id": "P-1", "service_type": "full_groom", "slot_id": "S-20261212-0900-A"},
    )
    assert V.validate(StepDecision(action=good), make_req(), []).errors == []
    loose = StepValidator(check_args=False)
    assert (
        loose.validate(
            StepDecision(action=ToolCall("cancel_booking", {"booking_id": "42"})), make_req(), []
        ).errors
        == []
    )


def test_the_report_separates_errors_from_warnings_and_keeps_the_codes():
    report = Report([Finding("a", "bad"), Finding("b", "careful", "warning")])
    assert (
        report.errors == ["bad"] and report.warnings == ["careful"] and report.codes == ["a", "b"]
    )


def test_helpers_read_observations_prices_and_times():
    assert observation_text(
        [Message("assistant", "x"), SLOTS, Message("user", "plain")]
    ).startswith('{"tool"')
    noted = Message("user", 'OBSERVATION {"a":1}\nNOTE: hint 999')
    assert observation_text([noted]) == '{"a":1}'
    assert observed_numbers('{"data":{"price":700,"n":[1,2.5],"ok":true}}\nINR 1,200') == {
        700,
        1,
        2,
        1200,
    }
    assert known_times("S-20261212-1300-R at 09:30") >= {
        "13:00",
        "09:30",
        "09:00",
        "17:00",
        "16:00",
    }


def test_facts_of_the_customer_count_as_context_for_the_reply_checks():
    fact = Fact("f1", "C-101", "semantic", "preferred_slot", "mornings at 10:00 with Asha")
    assert check("Your usual 10:00 slot?", req=make_req(facts=[fact])).errors == []
    assert check("Your usual 10:00 slot?", scratch=[]).codes == ["invented_time"]
