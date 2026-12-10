from datetime import datetime

import pytest

from servicemate.core.state import (
    ALLOWED_TRANSITIONS,
    ConversationState,
    IllegalTransition,
    Mode,
    PendingAction,
)
from servicemate.tools.registry import ToolResult


def make_pending(**overrides):
    values = dict(
        id="PA-0001",
        tool="book_grooming",
        args={"pet_id": "P-1", "slot_id": "S-1"},
        summary="Book Bruno",
        token="tok",
        expires_at="2026-12-07T09:10:00",
    )
    values.update(overrides)
    return PendingAction(**values)


def test_every_mode_has_transitions_defined():
    assert set(ALLOWED_TRANSITIONS) == set(Mode)


def test_single_legal_and_illegal_transitions():
    state = ConversationState("S1", "C-101")
    state.transition(Mode.COLLECTING)
    assert state.mode is Mode.COLLECTING
    with pytest.raises(IllegalTransition):
        state.transition(Mode.EXECUTING)
    state.transition(Mode.COLLECTING)  # staying put is allowed
    assert state.mode is Mode.COLLECTING


def test_advance_walks_the_shortest_legal_path():
    state = ConversationState("S1", "C-101")
    steps = state.advance(Mode.AWAITING_CONFIRM)
    assert steps == [
        (Mode.IDLE, Mode.COLLECTING),
        (Mode.COLLECTING, Mode.READY),
        (Mode.READY, Mode.AWAITING_CONFIRM),
    ]
    assert state.advance(Mode.EXECUTING) == [(Mode.AWAITING_CONFIRM, Mode.EXECUTING)]
    assert state.advance(Mode.DONE) == [(Mode.EXECUTING, Mode.DONE)]
    assert state.advance(Mode.IDLE) == [(Mode.DONE, Mode.IDLE)]
    assert state.advance(Mode.IDLE) == []


def test_advance_only_uses_legal_single_steps():
    state = ConversationState("S1", "C-101")
    state.advance(Mode.AWAITING_CONFIRM)
    state.advance(Mode.EXECUTING)
    with pytest.raises(IllegalTransition):
        state.transition(Mode.COLLECTING)  # a direct jump is illegal
    steps = state.advance(Mode.COLLECTING)  # the long way round is legal
    assert steps[0][0] is Mode.EXECUTING and steps[-1][1] is Mode.COLLECTING
    assert all(b in ALLOWED_TRANSITIONS[a] for a, b in steps)
    assert state.mode is Mode.COLLECTING


def test_abandoning_a_request_goes_back_to_idle():
    state = ConversationState("S1", "C-101")
    state.advance(Mode.COLLECTING)
    assert state.advance(Mode.IDLE) == [(Mode.COLLECTING, Mode.IDLE)]


def test_state_round_trips_through_json_including_the_pending_action():
    state = ConversationState("S1", "C-101", session_date="2026-12-07", turn_index=3)
    state.slots = {"pet_id": "P-1"}
    state.missing_slots = ["date"]
    state.pending_action = make_pending()
    state.history = [{"role": "user", "content": "hi"}]
    state.token_ledger = [{"turn": 1, "prompt_tokens": 100}]
    state.advance(Mode.AWAITING_CONFIRM)
    copy = ConversationState.from_json(state.to_json())
    assert copy == state
    assert copy.pending_action.args_hash == state.pending_action.args_hash


def test_pending_action_expiry_and_status():
    pending = make_pending()
    assert pending.is_awaiting
    assert not pending.is_expired(datetime(2026, 12, 7, 9, 9, 59))
    assert pending.is_expired(datetime(2026, 12, 7, 9, 10, 0))
    assert not make_pending(expires_at="").is_expired(datetime(2030, 1, 1))


def test_pending_action_from_tool_result():
    result = ToolResult.pending(
        pending_action_id="PA-1",
        confirm_token="tok",
        tool="cancel_booking",
        args={"booking_id": "B-1"},
        summary="Cancel B-1",
        expires_at="2026-12-07T09:10:00",
    )
    pending = PendingAction.from_result(result)
    assert (pending.id, pending.tool, pending.token) == ("PA-1", "cancel_booking", "tok")
    assert PendingAction.from_result(ToolResult.ok({"x": 1})) is None
