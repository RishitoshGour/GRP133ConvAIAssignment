import pytest

from servicemate.clock import FrozenClock
from servicemate.core.state import ConversationState, find_mentions, scrub_state
from servicemate.core.state_store import SqliteStateStore


@pytest.fixture
def clock():
    return FrozenClock("2026-12-07")


@pytest.fixture
def store(tmp_path, clock):
    states = SqliteStateStore(tmp_path / "state.db", clock)
    yield states
    states.close()


def session(customer="C-101", session_id="S1", **fields):
    state = ConversationState(session_id=session_id, customer_id=customer)
    for name, value in fields.items():
        setattr(state, name, value)
    return state


def lines(*texts):
    return [
        {"role": "user" if i % 2 == 0 else "assistant", "content": t} for i, t in enumerate(texts)
    ]


# -- persistence -------------------------------------------------------------------------------------
def test_a_new_process_continues_where_the_old_one_stopped(tmp_path, clock):
    first = SqliteStateStore(tmp_path / "state.db", clock)
    state = session(turn_index=3, slots={"pet_id": "P-1"}, history=lines("hi", "hello"))
    state.summarised_messages = 2
    first.save(state)
    first.close()
    second = SqliteStateStore(tmp_path / "state.db", clock)
    assert second.load("C-101", "S1") == state
    assert second.load("C-101", "S1").summarised_messages == 2
    second.close()


def test_saving_again_replaces_the_row_and_records_the_time(store, clock):
    store.save(session(turn_index=1))
    clock.advance(60)
    store.save(session(turn_index=2))
    row = store.conn.execute("SELECT turn_index, updated_at FROM session_state").fetchall()
    assert [tuple(r) for r in row] == [(2, "2026-12-07T09:01:00")]


def test_old_state_without_the_new_field_still_loads():
    data = session().to_dict()
    del data["summarised_messages"]
    assert ConversationState.from_dict(data).summarised_messages == 0


def test_sessions_lists_only_the_customers_own(store):
    store.save(session("C-101", "S1"))
    store.save(session("C-101", "S2"))
    store.save(session("C-102", "S1"))
    assert [s.session_id for s in store.sessions("C-101")] == ["S1", "S2"]
    assert store.sessions("C-999") == []


# -- scrubbing ---------------------------------------------------------------------------------------
def test_scrub_customer_cleans_every_session_of_that_customer_only(store):
    for customer in ("C-101", "C-102"):
        store.save(
            session(
                customer,
                history=lines("I prefer Asha", "Noted", "Hello again", "Hi"),
                rolling_summary="The customer prefers Asha.",
                slots={"groomer": "Asha"},
            )
        )
    assert store.scrub_customer("C-101", ["Asha"]) == 1
    cleaned = store.load("C-101", "S1")
    assert [h["content"] for h in cleaned.history] == ["Noted", "Hello again", "Hi"]
    assert cleaned.rolling_summary == "" and cleaned.slots == {}
    assert "Asha" in store.load("C-102", "S1").rolling_summary
    assert store.scrub_customer("C-101", ["Asha"]) == 0  # nothing left to change
    assert store.scrub_customer("C-101", []) == 0


def test_a_scrubbed_file_keeps_no_copy_even_in_overflow_pages(tmp_path, clock):
    needle = "zebra-crossing-unique-value"
    store = SqliteStateStore(tmp_path / "state.db", clock)
    padding = " filler" * 900  # the saved state is larger than a page
    store.save(session(history=lines(f"my note is {needle}" + padding, "ok")))
    assert any(needle.encode() in p.read_bytes() for p in tmp_path.iterdir() if p.is_file())
    assert store.scrub_customer("C-101", [needle]) == 1
    store.close()
    assert all(needle.encode() not in p.read_bytes() for p in tmp_path.iterdir() if p.is_file())


# -- the pure helpers in core/state.py ----------------------------------------------------------------------
def test_find_mentions_reports_where_a_value_still_is():
    state = session(
        history=lines("I like Asha", "Noted"),
        rolling_summary="Likes ASHA",
        slots={"groomer": "asha", "pet": "P-1"},
        memory_candidates=[{"fact": {"value": "Asha"}}, {"fact": {"value": "Ravi"}}],
    )
    assert find_mentions(state, ["Asha"]) == [
        "history[0]",
        "rolling_summary",
        "slots.groomer",
        "memory_candidates[0]",
    ]
    assert find_mentions(state, []) == find_mentions(state, [" "]) == []
    assert find_mentions(session(), ["Asha"]) == []


def test_scrubbing_keeps_the_summary_counter_consistent():
    state = session(history=lines("a", "b", "mention Asha", "d", "e", "f"), rolling_summary="x")
    state.summarised_messages = 5
    assert scrub_state(state, ["Asha"]) is True
    assert len(state.history) == 5 and state.summarised_messages == 5
    state.summarised_messages = 5
    state.rolling_summary = "about Asha"
    assert scrub_state(state, ["Asha"]) is True
    assert state.rolling_summary == "" and state.summarised_messages == 0


def test_clock_less_store_leaves_the_stamp_empty(tmp_path):
    states = SqliteStateStore(tmp_path / "state.db")
    states.save(session())
    assert states.conn.execute("SELECT updated_at FROM session_state").fetchone()[0] == ""
    states.close()
