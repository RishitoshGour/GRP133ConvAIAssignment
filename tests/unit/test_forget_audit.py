from pathlib import Path

import pytest

from servicemate.clock import FrozenClock
from servicemate.core.state import ConversationState
from servicemate.core.state_store import SqliteStateStore
from servicemate.memory import forget as forget_module
from servicemate.memory.forget import ForgetAuditor, count_in_file, forget_needles, live_text
from servicemate.memory.sqlite_store import SqliteMemoryStore
from servicemate.memory.store import Fact, Selector
from servicemate.testing.fakes import InMemoryMemoryStore, InMemoryStateStore

NEEDLE = "zebra-crossing-unique-value"


@pytest.fixture
def stores(tmp_path):
    clock = FrozenClock("2026-12-07")
    memory = SqliteMemoryStore(tmp_path / "servicemate.db", clock)
    states = SqliteStateStore(tmp_path / "servicemate.db", clock)  # one file for both
    yield memory, states
    memory.close()
    states.close()


def remember(memory, key, value, customer="C-101", pet_id=None):
    return memory.save(
        memory.propose(
            customer, Fact("", customer, "semantic", key, value, pet_id=pet_id)
        ).candidate_id
    )


def talk(states, customer, text, session_id="S1"):
    state = states.load(customer, session_id)
    state.history += [
        {"role": "user", "content": text},
        {"role": "assistant", "content": "Noted."},
    ]
    states.save(state)


def forget_everywhere(memory, states, customer, selector):
    removed = [f for f in memory.list_all(customer) if selector.matches(f)]
    memory.forget(customer, selector)
    states.scrub_customer(customer, [f.value for f in removed])
    return removed


# -- a clean pipeline ------------------------------------------------------------------------------------------
def test_a_complete_forget_leaves_nothing_anywhere(stores):
    memory, states = stores
    fact = remember(memory, "note", f"{NEEDLE} and more")
    remember(memory, "preferred_time", "morning")
    talk(states, "C-101", f"please remember {NEEDLE} and more")
    removed = forget_everywhere(memory, states, "C-101", Selector(key="note"))
    result = ForgetAuditor(memory, states).scan("C-101", removed)
    assert result.ok and result.residue == []
    assert result.checked == ["memory", "sessions", "file servicemate.db"]
    assert [f.key for f in memory.list_all("C-101")] == ["preferred_time"] and fact.fact_id


def test_nothing_removed_means_nothing_to_audit(stores):
    memory, states = stores
    assert ForgetAuditor(memory, states).scan("C-101", []).ok


# -- each check can fail --------------------------------------------------------------------------------------------
def test_a_fact_that_is_still_stored_is_reported(stores):
    memory, states = stores
    fact = remember(memory, "note", "something private")
    result = ForgetAuditor(memory, states).scan("C-101", [fact])  # forget was never run
    assert not result.ok and "memory: fact note is still stored" in result.residue


def test_a_pending_proposal_for_the_same_fact_is_reported(stores):
    memory, states = stores
    proposal = memory.propose("C-101", Fact("", "C-101", "semantic", "note", "something private"))
    removed = [Fact("f9", "C-101", "semantic", "note", "something private")]
    result = ForgetAuditor(memory, states).scan("C-101", removed)
    assert any("a proposal for note" in r for r in result.residue)
    memory.discard(proposal.candidate_id)
    assert ForgetAuditor(memory, states).scan("C-101", removed).ok


def test_a_saved_session_that_still_mentions_the_value_is_reported(stores):
    memory, states = stores
    fact = remember(memory, "note", "my secret nickname is Zorro")
    talk(states, "C-101", "my secret nickname is Zorro", session_id="S7")
    memory.forget("C-101", Selector(key="note"))  # the states were not scrubbed
    result = ForgetAuditor(memory, states).scan("C-101", [fact])
    assert "session S7: history[0]" in result.residue and not result.ok


def test_deleted_text_left_in_the_file_is_reported(tmp_path):
    clock = FrozenClock("2026-12-07")
    memory = SqliteMemoryStore(tmp_path / "m.db", clock)
    memory.conn.execute(
        "PRAGMA secure_delete = OFF"
    )  # the default of some SQLite builds, simulated
    fact = remember(memory, "note", NEEDLE + " " + "pad " * 40)
    memory.forget("C-101", Selector(key="note"))
    result = ForgetAuditor(memory).scan("C-101", [fact])
    assert not result.ok and any("outside the live rows" in r for r in result.residue)
    memory.close()


def test_the_same_value_of_another_customer_is_not_a_residue(stores):
    memory, states = stores
    mine = remember(memory, "preferred_groomer", "Asha", customer="C-101")
    remember(memory, "preferred_groomer", "Asha", customer="C-102")
    talk(states, "C-102", "I like Asha")
    memory.forget("C-101", Selector(key="preferred_groomer"))
    assert ForgetAuditor(memory, states).scan("C-101", [mine]).ok


def test_a_forgotten_value_in_a_log_is_reported_and_a_key_is_not(stores, tmp_path):
    memory, states = stores
    fact = remember(memory, "note", "my secret nickname is Zorro")
    memory.forget("C-101", Selector(key="note"))
    leaky, tidy = tmp_path / "leaky.jsonl", tmp_path / "tidy.jsonl"
    leaky.write_text(
        '{"event_type": "x", "text": "My secret nickname is zorro"}\n', encoding="utf-8"
    )
    tidy.write_text(
        '{"event_type": "memory_op", "op": "forget", "keys": ["note"]}\n', encoding="utf-8"
    )
    assert not ForgetAuditor(memory, states, logs=[leaky]).scan("C-101", [fact]).ok
    clean = ForgetAuditor(memory, states, logs=[tidy, tmp_path / "missing.jsonl"]).scan(
        "C-101", [fact]
    )
    assert clean.ok and "log tidy.jsonl" in clean.checked


def test_the_audit_works_with_the_in_memory_fakes():
    clock = FrozenClock("2026-12-07")
    memory, states = InMemoryMemoryStore(clock), InMemoryStateStore()
    fact = memory.save(
        memory.propose("C-101", Fact("", "C-101", "semantic", "note", "Zorro")).candidate_id
    )
    state = ConversationState(session_id="S1", customer_id="C-101")
    state.history = [{"role": "user", "content": "call me Zorro"}]
    states.save(state)
    auditor = ForgetAuditor(memory, states)
    assert not auditor.scan("C-101", [fact]).ok
    memory.forget("C-101", Selector(key="note"))
    states.scrub_customer("C-101", ["Zorro"])
    assert auditor.scan("C-101", [fact]).ok and auditor.scan("C-101", [fact]).checked == [
        "memory",
        "sessions",
    ]


# -- the file helpers ---------------------------------------------------------------------------------------------------
def test_counting_in_a_file_is_right_across_chunk_borders(tmp_path, monkeypatch):
    path = tmp_path / "data.bin"
    path.write_bytes(b"xxabcabcxxabc" + b"y" * 20 + b"abc")
    monkeypatch.setattr(forget_module, "CHUNK", 5)
    assert count_in_file(path, b"abc") == 4
    assert count_in_file(path, b"zzz") == 0 and count_in_file(path, b"") == 0
    assert count_in_file(tmp_path / "missing", b"abc") == 0
    monkeypatch.setattr(forget_module, "CHUNK", 1)
    assert count_in_file(path, b"abc") == 4


def test_live_text_holds_the_values_of_every_text_column(stores):
    memory, states = stores
    remember(memory, "note", "visible value")
    talk(states, "C-101", "visible sentence")
    text = live_text(Path(memory.path))
    assert "visible value" in text and "visible sentence" in text and "C-101" in text


# -- what has to disappear -----------------------------------------------------------------------------------------
def test_the_needles_are_the_value_and_the_words_that_identify_it():
    slot = Fact("f1", "C-101", "semantic", "preferred_slot", "morning slots with groomer Asha")
    visit = Fact("f2", "C-101", "pet", "note", "Bruno saw the vet on 2026-12-01 (B-0007)")
    plain = Fact("f3", "C-101", "semantic", "note", "Please call me after lunch")
    blank = Fact("f4", "C-101", "semantic", "note", "  ")
    assert forget_needles([slot]) == ["morning slots with groomer Asha", "Asha"]
    assert forget_needles([visit]) == [visit.value, "Bruno", "2026-12-01", "B-0007"]
    assert forget_needles([plain]) == ["Please call me after lunch"]  # no identifying word
    assert forget_needles([slot, slot]) == forget_needles([slot])  # no repeats
    assert forget_needles([blank]) == [] and forget_needles([]) == []
