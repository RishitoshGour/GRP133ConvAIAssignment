from datetime import date

import pytest

from servicemate.agent.types import AgentRequest
from servicemate.clock import FrozenClock
from servicemate.core.state import ConversationState
from servicemate.testing.fakes import FakeBackend, FakeToolRegistry
from servicemate.tools.registry import CallContext

SAT_9_ASHA = FakeBackend.slot_id("2026-12-12", "09:00", "Asha")  # Saturday morning
SAT_9_RAVI = FakeBackend.slot_id("2026-12-12", "09:00", "Ravi")
SAT_10_ASHA = FakeBackend.slot_id("2026-12-12", "10:00", "Asha")


@pytest.fixture
def clock():
    return FrozenClock("2026-12-07")  # a Monday


@pytest.fixture
def backend():
    return FakeBackend.seeded()


@pytest.fixture
def registry(backend, clock):
    return FakeToolRegistry(backend, clock)


@pytest.fixture
def ctx():
    return CallContext("C-101", "S1", date(2026, 12, 7), turn_id=1, run_id="run-test")


@pytest.fixture
def make_request(ctx):
    def _make(text="hello", state=None, **overrides):
        state = state or ConversationState("S1", "C-101", session_date="2026-12-07")
        return AgentRequest(user_text=text, state=state, ctx=ctx, **overrides)

    return _make
