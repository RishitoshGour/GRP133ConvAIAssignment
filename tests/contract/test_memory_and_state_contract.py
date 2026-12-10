"""Contract tests for MemoryStore (C2) and StateStore (C4). The real stores of M3 pass the same tests."""

import pytest

from servicemate.clock import FrozenClock
from servicemate.core.state import ConversationState, Mode, PendingAction, StateStore
from servicemate.core.state_store import SqliteStateStore
from servicemate.memory.sqlite_store import SqliteMemoryStore
from servicemate.memory.store import Candidate, Fact, MemoryStore, Selector
from servicemate.testing.fakes import InMemoryMemoryStore, InMemoryStateStore


@pytest.fixture(params=["in-memory", "sqlite"])
def memory(request, tmp_path):
    clock = FrozenClock("2026-12-07")
    if request.param == "sqlite":
        store = SqliteMemoryStore(tmp_path / "memory.db", clock)
        yield store
        store.close()
    else:
        yield InMemoryMemoryStore(clock)


@pytest.fixture(params=["in-memory", "sqlite"])
def states(request, tmp_path):
    if request.param == "sqlite":
        store = SqliteStateStore(tmp_path / "state.db", FrozenClock("2026-12-07"))
        yield store
        store.close()
    else:
        yield InMemoryStateStore()


def candidate(memory, customer="C-101", key="preferred_groomer", value="Asha", pet_id=None):
    fact = Fact("", customer, "semantic", key, value, pet_id=pet_id)
    return memory.propose(customer, fact)


def remember(memory, **kwargs):
    return memory.save(candidate(memory, **kwargs).candidate_id)


def test_store_satisfies_the_protocol(memory):
    assert isinstance(memory, MemoryStore)


def test_a_proposed_fact_is_not_stored_until_the_customer_consents(memory):
    proposal = candidate(memory)
    assert isinstance(proposal, Candidate) and "Asha" in proposal.question
    assert memory.list_all("C-101") == []
    saved = memory.save(proposal.candidate_id)
    assert (
        saved.fact_id
        and saved.consent_at
        and [f.value for f in memory.list_all("C-101")] == ["Asha"]
    )


def test_a_refused_proposal_stores_nothing(memory):
    proposal = candidate(memory)
    memory.discard(proposal.candidate_id)
    assert memory.list_all("C-101") == []
    memory.discard(proposal.candidate_id)  # discarding twice is harmless


def test_a_changed_fact_replaces_the_old_value(memory):
    remember(memory, key="preferred_time", value="morning")
    remember(memory, key="preferred_time", value="afternoon")
    facts = memory.list_all("C-101")
    assert [(f.key, f.value) for f in facts] == [("preferred_time", "afternoon")]


def test_pet_facts_are_kept_per_pet(memory):
    remember(memory, key="sensitivities", value="sensitive skin", pet_id="P-1")
    remember(memory, key="sensitivities", value="afraid of dryers", pet_id="P-2")
    assert len(memory.list_all("C-101")) == 2


def test_facts_are_isolated_between_customers(memory):
    remember(memory, customer="C-101", value="Asha")
    remember(memory, customer="C-102", value="Ravi")
    assert [f.value for f in memory.list_all("C-101")] == ["Asha"]
    assert [f.value for f in memory.list_all("C-102")] == ["Ravi"]
    assert memory.retrieve("C-102", "groomer", 300)[0].value == "Ravi"


def test_retrieval_ranks_by_relevance_and_respects_the_token_budget(memory):
    remember(memory, key="preferred_groomer", value="Asha")
    remember(memory, key="contact_preference", value="WhatsApp messages")
    remember(memory, key="preferred_time", value="afternoon")
    top = memory.retrieve("C-101", "which groomer do I like", 300)
    assert top[0].key == "preferred_groomer"
    assert len(memory.retrieve("C-101", "anything", 300)) == 3
    assert len(memory.retrieve("C-101", "anything", 12)) < 3
    assert memory.retrieve("C-101", "anything", 0) == []


def test_forget_removes_matching_facts_and_audits_the_result(memory):
    remember(memory, key="preferred_groomer", value="Asha")
    remember(memory, key="preferred_time", value="morning")
    report = memory.forget("C-101", Selector(key="preferred_groomer"))
    assert report.removed == 1 and report.audit_ok
    assert [f.key for f in memory.list_all("C-101")] == ["preferred_time"]
    assert memory.forget("C-101", Selector()).removed == 0  # an empty selector matches nothing
    assert (
        memory.forget("C-102", Selector(everything=True)).removed == 0
    )  # other customers are untouched
    assert memory.forget("C-101", Selector(everything=True)).removed == 1
    assert memory.list_all("C-101") == []


def test_forgetting_also_drops_a_pending_proposal_for_the_same_fact(memory):
    proposal = candidate(memory)
    memory.forget("C-101", Selector(key="preferred_groomer"))
    with pytest.raises(KeyError):
        memory.save(proposal.candidate_id)


def test_state_store_satisfies_the_protocol(states):
    assert isinstance(states, StateStore)


def test_unknown_sessions_start_fresh_and_saved_sessions_come_back_equal(states):
    fresh = states.load("C-101", "S1")
    assert fresh.mode is Mode.IDLE and fresh.turn_index == 0 and fresh.customer_id == "C-101"
    fresh.turn_index = 2
    fresh.slots = {"pet_id": "P-1"}
    fresh.pending_action = PendingAction(
        "PA-1", "book_grooming", {"slot_id": "S"}, "Book", "tok", "2026-12-07T09:10:00"
    )
    fresh.advance(Mode.AWAITING_CONFIRM)
    states.save(fresh)
    assert states.load("C-101", "S1") == fresh


def test_states_do_not_share_objects_or_leak_between_sessions_and_customers(states):
    first = states.load("C-101", "S1")
    first.slots = {"a": 1}
    states.save(first)
    first.slots["a"] = 2  # mutating after save must not change the stored copy
    assert states.load("C-101", "S1").slots == {"a": 1}
    assert states.load("C-101", "S2").slots == {}
    assert states.load("C-102", "S1").slots == {}
    assert isinstance(states.load("C-101", "S1"), ConversationState)
