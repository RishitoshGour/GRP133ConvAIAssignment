import sqlite3
from datetime import timedelta

import pytest

from servicemate.clock import FrozenClock
from servicemate.memory.ranking import EmbeddingRanker, HashingEmbedder, RecencyRanker
from servicemate.memory.sqlite_store import MAX_VALUE_CHARS, SqliteMemoryStore
from servicemate.memory.store import Fact, Selector


@pytest.fixture
def clock():
    return FrozenClock("2026-12-07")


@pytest.fixture
def store(tmp_path, clock):
    memory = SqliteMemoryStore(tmp_path / "memory.db", clock)
    yield memory
    memory.close()


def remember(store, key="preferred_groomer", value="Asha", customer="C-101", pet_id=None, **extra):
    fact = Fact("", customer, extra.pop("kind", "semantic"), key, value, pet_id=pet_id, **extra)
    return store.save(store.propose(customer, fact).candidate_id)


# -- persistence -------------------------------------------------------------------------------------
def test_facts_and_proposals_survive_a_restart(tmp_path, clock):
    first = SqliteMemoryStore(tmp_path / "memory.db", clock)
    remember(first, value="Asha")
    waiting = first.propose("C-101", Fact("", "C-101", "semantic", "preferred_time", "morning"))
    first.close()
    second = SqliteMemoryStore(tmp_path / "memory.db", clock)  # a new process
    assert [f.value for f in second.list_all("C-101")] == ["Asha"]
    assert [c.candidate_id for c in second.candidates("C-101")] == [waiting.candidate_id]
    assert second.save(waiting.candidate_id).key == "preferred_time"
    assert len(second.list_all("C-101")) == 2
    second.close()


def test_ids_continue_after_a_restart_and_are_not_reused(tmp_path, clock):
    first = SqliteMemoryStore(tmp_path / "memory.db", clock)
    one = remember(first, key="a", value="1")
    first.forget("C-101", Selector(everything=True))
    first.close()
    second = SqliteMemoryStore(tmp_path / "memory.db", clock)
    assert remember(second, key="b", value="2").fact_id != one.fact_id
    second.close()


def test_a_replaced_fact_keeps_its_id_and_creation_time(store, clock):
    first = remember(store, key="preferred_time", value="morning")
    clock.advance(3 * 86400)
    second = remember(store, key="preferred_time", value="afternoon")
    assert second.fact_id == first.fact_id and second.value == "afternoon"
    assert second.created_at == first.created_at and second.updated_at > first.updated_at
    assert second.consent_at == second.updated_at  # the customer agreed to the new value now
    assert len(store.list_all("C-101")) == 1


def test_the_same_key_with_and_without_a_pet_are_different_facts(store):
    remember(store, key="sensitivities", value="afraid of dryers", pet_id=None)
    remember(store, key="sensitivities", value="sensitive skin", pet_id="P-1")
    remember(store, key="sensitivities", value="shy", pet_id="P-1")  # replaces the P-1 value
    assert sorted((f.pet_id or "", f.value) for f in store.list_all("C-101")) == [
        ("", "afraid of dryers"),
        ("P-1", "shy"),
    ]


def test_an_unknown_candidate_cannot_be_saved(store):
    with pytest.raises(KeyError):
        store.save("c999")


# -- what is stored ----------------------------------------------------------------------------------------
def test_the_proposal_is_cleaned_before_it_is_stored(store):
    fact = Fact("x", "C-999", "mood", " Preferred  Time ", "  early   morning  ", importance=7)
    saved = store.save(store.propose("C-101", fact).candidate_id)
    assert (saved.customer_id, saved.kind, saved.key, saved.value) == (
        "C-101",
        "semantic",
        "preferred_time",
        "early morning",
    )
    assert saved.importance == 1.0 and saved.fact_id.startswith("f") and saved.pet_id is None


def test_a_long_value_is_cut_and_an_empty_one_is_refused(store):
    saved = remember(store, key="note", value="word " * 200)
    assert len(saved.value) == MAX_VALUE_CHARS
    with pytest.raises(ValueError, match="key and a value"):
        store.propose("C-101", Fact("", "C-101", "semantic", "  ", "x"))
    with pytest.raises(ValueError, match="key and a value"):
        store.propose("C-101", Fact("", "C-101", "semantic", "k", " "))


def test_the_question_names_the_fact(store):
    proposal = store.propose("C-101", Fact("", "C-101", "semantic", "preferred_groomer", "Asha"))
    assert proposal.question == "Shall I remember: Preferred groomer: Asha?"


# -- retrieval ---------------------------------------------------------------------------------------------
def test_retrieval_returns_at_most_top_k_best_first(tmp_path, clock):
    store = SqliteMemoryStore(tmp_path / "m.db", clock, top_k=3)
    for index in range(8):
        remember(store, key=f"note_{index}", value=f"detail {index}")
    remember(store, key="preferred_groomer", value="Asha")
    top = store.retrieve("C-101", "which groomer do I like", 300)
    assert len(top) == 3 and top[0].key == "preferred_groomer"
    assert store.last_ranking[0].fact.key == "preferred_groomer" and len(store.last_ranking) == 9
    store.close()


def test_a_smaller_budget_keeps_a_prefix_of_the_ranking(store):
    for key, value in (
        ("preferred_groomer", "Asha"),
        ("preferred_time", "afternoon"),
        ("contact_preference", "WhatsApp messages"),
        ("note", "afraid of dryers"),
    ):
        remember(store, key=key, value=value)
    full = store.retrieve("C-101", "groomer please", 300)
    for budget in (0, 8, 16, 40, 300):
        got = store.retrieve("C-101", "groomer please", budget)
        assert [f.fact_id for f in got] == [f.fact_id for f in full][: len(got)]
    assert store.retrieve("C-101", "groomer", 0) == [] and store.last_ranking == []


def test_a_more_recent_fact_wins_when_the_relevance_is_the_same(store, clock):
    remember(store, key="preferred_time", value="morning", pet_id="P-1")
    clock.advance(90 * 86400)
    remember(store, key="preferred_time", value="afternoon", pet_id="P-2")
    assert store.retrieve("C-101", "what time do I prefer", 300)[0].value == "afternoon"


def test_retrieval_never_crosses_customers(store):
    remember(store, customer="C-101", value="Asha")
    assert store.retrieve("C-102", "groomer", 300) == []


def test_a_minimum_relevance_leaves_out_unrelated_facts(tmp_path, clock):
    store = SqliteMemoryStore(tmp_path / "m.db", clock, min_relevance=0.5)
    remember(store, key="preferred_groomer", value="Asha")
    remember(store, key="contact_preference", value="WhatsApp")
    assert [f.key for f in store.retrieve("C-101", "which groomer", 300)] == ["preferred_groomer"]
    store.close()


def test_the_recency_ranker_can_be_chosen(tmp_path, clock):
    store = SqliteMemoryStore(tmp_path / "m.db", clock, ranker=RecencyRanker())
    remember(store, key="preferred_groomer", value="Asha")
    clock.advance(86400)
    remember(store, key="contact_preference", value="WhatsApp")
    assert store.retrieve("C-101", "which groomer", 300)[0].key == "contact_preference"
    store.close()


# -- the embedding index -------------------------------------------------------------------------------------
def test_the_embedding_index_follows_save_replace_and_forget(tmp_path, clock):
    store = SqliteMemoryStore(
        tmp_path / "m.db", clock, ranker=EmbeddingRanker(HashingEmbedder()), top_k=1
    )

    def count():
        return store.conn.execute("SELECT COUNT(*) FROM memory_index").fetchone()[0]

    first = remember(store, key="preferred_time", value="mornings")
    remember(store, key="contact_preference", value="WhatsApp messages")
    assert count() == 2
    assert store.retrieve("C-101", "I like the morning", 300)[0].fact_id == first.fact_id
    before = store.conn.execute(
        "SELECT vector_json FROM memory_index WHERE fact_id = ?", (first.fact_id,)
    ).fetchone()[0]
    remember(store, key="preferred_time", value="evenings")
    after = store.conn.execute(
        "SELECT vector_json FROM memory_index WHERE fact_id = ?", (first.fact_id,)
    ).fetchone()[0]
    assert count() == 2 and before != after  # replaced, not added
    report = store.forget("C-101", Selector(key="preferred_time"))
    assert report.derived_cleared["index"] == 1 and count() == 1
    store.close()


# -- forgetting --------------------------------------------------------------------------------------------------
def test_forget_reports_what_it_cleared_and_leaves_other_customers_alone(store):
    remember(store, customer="C-101", key="preferred_groomer", value="Asha")
    store.propose("C-101", Fact("", "C-101", "semantic", "preferred_groomer", "Asha"))  # a proposal
    remember(store, customer="C-102", key="preferred_groomer", value="Asha")
    report = store.forget("C-101", Selector(key="preferred_groomer"))
    assert report.removed == 1 and report.audit_ok and report.notes == []
    assert report.derived_cleared["candidates"] == 1
    assert store.candidates("C-101") == [] and [f.value for f in store.list_all("C-102")] == [
        "Asha"
    ]


def test_the_database_file_keeps_no_copy_of_a_forgotten_value(tmp_path, clock):
    needle = b"zebra-crossing-unique-value"
    store = SqliteMemoryStore(tmp_path / "m.db", clock)
    remember(store, key="note", value=needle.decode() + " " + "pad " * 40)
    assert (
        needle in (tmp_path / "m.db").read_bytes() or needle in (tmp_path / "m.db-wal").read_bytes()
    )
    store.forget("C-101", Selector(key="note"))
    store.close()
    leftovers = [p for p in tmp_path.iterdir() if p.name.startswith("m.db")]
    assert leftovers and all(needle not in p.read_bytes() for p in leftovers)


def test_without_secure_delete_the_same_check_would_find_the_value(tmp_path):
    """The check above is not vacuous: a plain SQLite file does keep deleted text."""
    needle = b"zebra-crossing-unique-value"
    conn = sqlite3.connect(tmp_path / "plain.db")
    conn.execute("PRAGMA secure_delete = OFF")  # some SQLite builds switch it on by default
    conn.execute("CREATE TABLE t (v TEXT)")
    conn.execute("INSERT INTO t VALUES (?)", (needle.decode() + " " + "pad " * 40,))
    conn.commit()
    conn.execute("DELETE FROM t")
    conn.commit()
    conn.close()
    assert needle in (tmp_path / "plain.db").read_bytes()


def test_clock_less_store_still_works(tmp_path):
    store = SqliteMemoryStore(tmp_path / "m.db")
    fact = remember(store)
    assert (
        fact.created_at == "" and store.retrieve("C-101", "groomer", 300)[0].fact_id == fact.fact_id
    )
    store.close()


def test_timestamps_come_from_the_injected_clock(store, clock):
    clock.advance(timedelta(hours=2).total_seconds())
    assert remember(store).created_at == "2026-12-07T11:00:00"
