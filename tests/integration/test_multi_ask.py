from types import SimpleNamespace

import pytest

from servicemate.agent.decision import MAX_LATER_CHARS, parse_decision
from servicemate.app.bootstrap import build_offline_app
from servicemate.core.router import IntentRouter
from servicemate.core.state import ConversationState, find_mentions, scrub_state
from servicemate.observability.logger import ListLogger
from servicemate.testing.fakes import (
    FakeBackend,
    InMemoryMemoryStore,
    InMemoryStateStore,
    act,
    final,
)

FRIDAY_9 = FakeBackend.slot_id("2026-12-11", "09:00", "Asha")
SAT_11 = FakeBackend.slot_id("2026-12-12", "11:00", "Asha")
LATER = "book Bruno's full groom on Saturday at 11"
ASKS = "Cancel my Friday booking, then book Bruno's full groom on Saturday at 11"
CHECK = {
    "date": "2026-12-12",
    "service_type": "full_groom",
    "pet_id": "P-1",
    "time_window": "morning",
}
BOOK = {"pet_id": "P-1", "service_type": "full_groom", "slot_id": SAT_11}


@pytest.fixture
def world(clock, backend):
    backend.add_booking("C-101", "P-1", "bath", FRIDAY_9)
    return SimpleNamespace(
        clock=clock,
        backend=backend,
        states=InMemoryStateStore(),
        memory=InMemoryMemoryStore(clock),
        logger=ListLogger(),
    )


def make_app(world, script):
    return build_offline_app(
        script,
        backend=world.backend,
        states=world.states,
        memory=world.memory,
        logger=world.logger,
        clock=world.clock,
    )


def say(app, text):
    return app.manager.handle_turn("C-101", "s1", text)


def saved(world):
    return world.states.load("C-101", "s1")


# -- routing of messages with several asks ----------------------------------------------------
@pytest.mark.parametrize(
    "text, kind, detail",
    [
        ("What are your opening hours?", "workflow", "price_or_hours"),
        ("How much is a bath?", "workflow", "price_or_hours"),
        ("Is there a free slot on Saturday?", "tool", "check_slots"),
        (
            "What are your opening hours and is there a free slot for Bruno's bath on Saturday morning?",
            "agent",
            "",
        ),
        ("How much is a full groom, and is Saturday morning free?", "agent", ""),
        ("Which pets do I have and show me my upcoming bookings", "agent", ""),
        ("What are my bookings and what do you charge?", "agent", ""),
    ],
)
def test_two_different_read_asks_in_one_message_go_to_the_agent_not_to_one_fixed_path(
    text, kind, detail
):
    route = IntentRouter().route(text, ConversationState("s1", "C-101"))
    assert (route.kind, route.intent) == (kind, detail)
    if kind == "agent":
        assert route.reason == "several asks"


# -- the ask that is left over ---------------------------------------------------------------
def test_an_ask_that_waits_behind_a_change_is_offered_after_the_confirmed_change(world):
    app = make_app(
        world,
        [act("list_bookings", {}, later=LATER), act("cancel_booking", {"booking_id": "B-0001"})],
    )
    first = say(app, ASKS)
    assert first.mode == "AWAITING_CONFIRM" and "Please reply yes" in first.reply
    assert saved(world).later == LATER  # kept in the saved state, outside the model

    second = say(app, "yes")
    assert second.reply.startswith("Done. Your booking is cancelled")
    assert f"Earlier you also asked: {LATER}. Say yes and I will go on with that." in second.reply
    assert saved(world).later == LATER and world.backend.bookings["B-0001"]["status"] == "cancelled"


def test_a_yes_to_the_reminder_continues_with_the_ask_as_if_the_customer_had_typed_it(world):
    script = [
        act("list_bookings", {}, later=LATER),
        act("cancel_booking", {"booking_id": "B-0001"}),
        act("list_pets"),
        act("check_slots", CHECK),
        act("book_grooming", BOOK),
    ]
    app = make_app(world, script)
    say(app, ASKS)
    say(app, "yes")
    third = say(app, "yes")
    assert (
        third.route == "agent"
        and third.mode == "AWAITING_CONFIRM"
        and third.pending_action.tool == "book_grooming"
    )
    assert app.llm.calls[2]["messages"][-1].content == LATER  # what the model was asked
    route = [e for e in world.logger.of_type("route_decision") if e["turn_id"] == 3][0]
    assert route["handler"] == "continue"
    assert (
        saved(world).later == "" and saved(world).history[-2]["content"] == "yes"
    )  # the transcript has the yes

    fourth = say(app, "yes")
    assert fourth.reply.startswith("Done. Your booking is confirmed")
    assert [b["status"] for b in world.backend.bookings.values()] == ["cancelled", "booked"]
    assert "Earlier you also asked" not in fourth.reply


def test_a_no_to_the_reminder_drops_the_ask(world):
    app = make_app(
        world,
        [act("list_bookings", {}, later=LATER), act("cancel_booking", {"booking_id": "B-0001"})],
    )
    say(app, ASKS)
    say(app, "yes")
    dropped = say(app, "no")
    assert dropped.reply.startswith("Okay, I will leave that") and saved(world).later == ""
    assert say(app, "no").reply.startswith("There is nothing waiting")  # nothing is left now


def test_a_no_to_the_change_itself_drops_the_left_over_ask_too(world):
    app = make_app(
        world,
        [act("list_bookings", {}, later=LATER), act("cancel_booking", {"booking_id": "B-0001"})],
    )
    say(app, ASKS)
    assert saved(world).later == LATER
    refused = say(app, "no")
    assert refused.reply == "Okay, I have not made that change." and saved(world).later == ""
    assert world.backend.bookings["B-0001"]["status"] == "booked"


def test_a_new_request_replaces_what_was_left_over(world):
    app = make_app(
        world,
        [
            act("list_bookings", {}, later=LATER),
            act("cancel_booking", {"booking_id": "B-0001"}),
            final("Which day would suit you for the bath?"),
        ],
    )
    say(app, ASKS)
    say(app, "yes")
    assert saved(world).later == LATER
    say(app, "I wonder about the bath for Bruno")
    assert saved(world).later == ""  # an answered request leaves nothing over


def test_without_a_left_over_ask_a_bare_yes_still_has_nothing_to_confirm(world):
    app = make_app(world, [])
    result = say(app, "yes")
    assert result.route == "workflow" and "nothing waiting for confirmation" in result.reply


def test_the_left_over_ask_survives_a_restart_and_is_removed_by_a_forget(world):
    app = make_app(
        world,
        [act("list_bookings", {}, later=LATER), act("cancel_booking", {"booking_id": "B-0001"})],
    )
    say(app, ASKS)
    restarted = make_app(world, [])  # a new process over the same stores
    assert saved(world).later == LATER
    reminder = say(restarted, "yes")  # the pending change is confirmed first
    assert reminder.reply.startswith("Done.") and "Earlier you also asked" in reminder.reply
    state = saved(world)
    assert "later" in find_mentions(state, ["Saturday"])
    assert scrub_state(state, ["Saturday"]) and state.later == ""


def test_the_state_stores_the_field_and_old_saved_states_load_without_it():
    state = ConversationState("s1", "C-101", later="book a bath")
    assert ConversationState.from_json(state.to_json()).later == "book a bath"
    data = state.to_dict()
    del data["later"]
    assert ConversationState.from_dict(data).later == ""


def test_the_step_parser_reads_the_ask_that_is_left_over():
    ok = parse_decision('{"final": "Hi", "later": "  book   a bath\\non Saturday "}')
    assert ok.decision.later == "book a bath on Saturday"
    cut = parse_decision('{"final": "Hi", "later": "' + "x" * 500 + '"}')
    assert len(cut.decision.later) == MAX_LATER_CHARS
    assert parse_decision('{"final": "Hi"}').decision.later == ""
    bad = parse_decision('{"final": "Hi", "later": ["a"]}')
    assert bad.decision is None and '"later" must be text' in bad.errors[0]
