from pathlib import Path

import pytest

from servicemate.app.bootstrap import build_dev_app, build_offline_app
from servicemate.clock import FrozenClock
from servicemate.config import ConfigError, load_settings
from servicemate.core.state_store import SqliteStateStore
from servicemate.memory.forget import ForgetAuditor
from servicemate.memory.sqlite_store import SqliteMemoryStore
from servicemate.testing.fakes import FakeLLM, final

REPO_ROOT = Path(__file__).resolve().parents[2]
PREFERENCE = {"key": "preferred_slot", "value": "morning slots with groomer Asha"}
NEEDLE = "Quillfeather"  # an unusual groomer name that appears nowhere else


def process(tmp_path, script=(), date="2026-12-07", settings=None):
    """One process: new connections to the same files, a new clock, a new app."""
    clock = FrozenClock(date)
    states = SqliteStateStore(tmp_path / "servicemate.db", clock)
    memory = SqliteMemoryStore(tmp_path / "servicemate.db", clock)
    app = build_offline_app(
        script,
        settings=settings or load_settings(),
        session_date=date,
        clock=clock,
        states=states,
        memory=memory,
        auditor=ForgetAuditor(memory, states),
    )
    return app, states, memory


def stop(*stores):
    for store in stores:
        store.close()


def say(app, text, session="S1", customer="C-101"):
    return app.manager.handle_turn(customer, session, text)


# -- consent and memory across processes ----------------------------------------------------------------------
def test_a_consented_fact_is_remembered_by_the_next_process(tmp_path):
    app, states, memory = process(tmp_path, [final("Noted.", memory=PREFERENCE)], "2026-12-01")
    first = say(app, "I prefer mornings with Asha")
    assert first.route == "agent" and "Shall I remember: Preferred slot" in first.reply
    assert memory.list_all("C-101") == []  # nothing is stored before the yes
    saved = say(app, "yes")
    assert saved.route == "consent" and saved.reply.startswith("Saved. I will remember")
    stop(states, memory)

    app2, states2, memory2 = process(tmp_path, [], "2026-12-08")  # a new process on a new day
    read = say(app2, "What do you remember about me?", session="S2")
    assert "morning slots with groomer Asha" in read.reply and read.llm_calls == 0
    assert [f.updated_at for f in memory2.list_all("C-101")] == ["2026-12-01T09:00:00"]
    other = say(app2, "What do you remember about me?", session="S3", customer="C-102")
    assert "nothing saved" in other.reply
    stop(states2, memory2)


def test_a_no_stores_nothing_and_an_unanswered_question_counts_as_no(tmp_path):
    app, states, memory = process(tmp_path, [final("Noted.", memory=PREFERENCE)] * 2)
    say(app, "I prefer mornings with Asha")
    assert say(app, "no").reply == "Okay, I will not save that."
    assert memory.list_all("C-101") == [] and memory.candidates("C-101") == []
    say(app, "I prefer mornings with Asha")
    assert len(memory.candidates("C-101")) == 1  # the question waits for an answer
    say(app, "How much is a bath?")  # the customer ignores the question
    assert memory.candidates("C-101") == [] and memory.list_all("C-101") == []
    stop(states, memory)


def test_a_changed_preference_replaces_the_old_value_in_a_later_session(tmp_path):
    afternoon = {"key": "preferred_slot", "value": "afternoon slots with groomer Asha"}
    app, states, memory = process(tmp_path, [final("Noted.", memory=PREFERENCE)], "2026-12-01")
    say(app, "I prefer mornings with Asha")
    say(app, "yes")
    first_id = memory.list_all("C-101")[0].fact_id
    stop(states, memory)
    app2, states2, memory2 = process(tmp_path, [final("Noted.", memory=afternoon)], "2026-12-08")
    say(app2, "I prefer afternoons with Asha now", session="S2")
    say(app2, "yes", session="S2")
    facts = memory2.list_all("C-101")
    assert [(f.fact_id, f.value) for f in facts] == [(first_id, afternoon["value"])]
    assert "morning" not in say(app2, "What do you remember about me?", session="S2").reply
    stop(states2, memory2)


# -- forgetting --------------------------------------------------------------------------------------------------
def remember_the_needle(tmp_path):
    fact = {"key": "preferred_slot", "value": f"morning slots with groomer {NEEDLE}"}
    app, states, memory = process(tmp_path, [final("Noted.", memory=fact)], "2026-12-01")
    say(app, f"I prefer mornings with {NEEDLE}")  # not word for word the stored value
    say(app, "yes")
    stop(states, memory)


def test_forgetting_clears_every_store_and_the_audit_says_so(tmp_path):
    remember_the_needle(tmp_path)
    app, states, memory = process(tmp_path, [], "2026-12-08")
    reply = say(app, "Forget my groomer preference", session="S2")
    assert reply.reply.startswith("Done. I have forgotten")
    audit = app.logger.of_type("forget_audit")[0]
    assert audit["ok"] is True and audit["notes"] == [] and audit["removed"] == 1
    assert audit["checked"] == ["memory", "sessions", "file servicemate.db"]
    assert memory.list_all("C-101") == [] and audit["sessions_scrubbed"] == 1
    assert NEEDLE not in states.load("C-101", "S1").to_json()  # the transcript line is gone
    assert NEEDLE not in " ".join(m["content"] for m in states.load("C-101", "S2").history)
    stop(states, memory)
    assert all(NEEDLE.encode() not in p.read_bytes() for p in tmp_path.iterdir() if p.is_file())
    log = " ".join(str(e) for e in app.logger.events)
    assert NEEDLE not in log and "preferred_slot" in log  # the log keeps the key only


def test_a_value_left_in_the_file_makes_the_reply_honest(tmp_path):
    remember_the_needle(tmp_path)
    app, states, memory = process(tmp_path, [], "2026-12-08")
    for store in (states, memory):
        store.conn.execute(
            "PRAGMA secure_delete = OFF"
        )  # simulate a SQLite build that keeps old text
    reply = say(app, "Forget my groomer preference", session="S2")
    assert "could not verify that every copy is gone" in reply.reply
    audit = app.logger.of_type("forget_audit")[0]
    assert audit["ok"] is False and any("outside the live rows" in n for n in audit["notes"])
    assert memory.list_all("C-101") == []  # it was removed, the reply just does not overclaim
    stop(states, memory)


# -- short-term memory in the prompt ---------------------------------------------------------------------------------
QUESTIONS = [
    "My cat Luna needs a bath on 2026-12-12",
    "Make it the morning",
    "Actually with Asha",
    "No groomer preference",
    "What was the date again?",
]


def last_prompt(tmp_path, settings):
    app, states, memory = process(
        tmp_path, [final(f"Reply {i}") for i in range(5)], settings=settings
    )
    for text in QUESTIONS:
        say(app, text)
    prompt = "\n".join(m.content for m in app.llm.calls[-1]["messages"])
    stop(states, memory)
    return prompt, app


def test_s2_puts_the_early_facts_into_the_prompt_where_s1_loses_them(tmp_path):
    s2 = load_settings()
    s2.memory.short_term, s2.memory.summariser = "s2", "extractive"
    (tmp_path / "s2").mkdir()
    prompt, _ = last_prompt(tmp_path / "s2", s2)
    assert "SUMMARY:" in prompt and "Luna" in prompt and "2026-12-12" in prompt
    s1 = load_settings()
    s1.agent.recent_turn_pairs = 1
    (tmp_path / "s1").mkdir()
    prompt, _ = last_prompt(tmp_path / "s1", s1)
    assert "Luna" not in prompt and "SUMMARY:" not in prompt


def test_a_model_summary_is_an_extra_call_that_the_ledger_shows(tmp_path):
    settings = load_settings()
    settings.memory.short_term = "s2"
    app, states, memory = process(
        tmp_path, ["- earlier: Luna's bath was discussed"], settings=settings
    )
    results = [say(app, "hello") for _ in range(4)]  # greetings need no model call at all
    assert [r.llm_calls for r in results] == [0, 0, 0, 1]
    state = states.load("C-101", "S1")
    assert [e["summary_calls"] for e in state.token_ledger] == [0, 0, 0, 1]
    assert (
        state.rolling_summary == "- earlier: Luna's bath was discussed"
        and state.summarised_messages == 4
    )
    event = app.logger.of_type("llm_call")[0]
    assert event["purpose"] == "summariser" and event["temperature"] == 0.0
    stop(states, memory)


# -- the budget manager in the loop ---------------------------------------------------------------------------------------
def test_a_huge_message_is_cut_by_the_budget_manager_and_the_cap_holds(tmp_path):
    app, states, memory = process(tmp_path, [final("I could not read all of that.")])
    message = "Please book Bruno's bath. " + "blah " * 2500  # about 3,600 tokens
    result = say(app, message)
    assert result.reply == "I could not read all of that."
    trim = app.logger.of_type("trim_event")[0]
    assert any(
        a["segment"] == "user" and a["action"] == "head_tail_truncate" for a in trim["actions"]
    )
    assert trim["prompt_tokens_est"] <= 2500
    call = app.logger.of_type("llm_call")[0]
    assert call["within_cap"] is True and call["prompt_tokens_api"] + 400 <= 3000
    assert app.logger.of_type("error") == []
    stop(states, memory)


# -- wiring --------------------------------------------------------------------------------------------------------------------
def test_build_dev_app_with_a_state_db_uses_the_sqlite_stores(tmp_path):
    app = build_dev_app(
        load_settings(),
        session_date="2026-12-07",
        llm=FakeLLM(),
        db_path=tmp_path / "grooming.db",
        state_db=tmp_path / "servicemate.db",
    )
    assert isinstance(app.states, SqliteStateStore) and isinstance(app.memory, SqliteMemoryStore)
    assert say(app, "hello").route == "workflow"
    stored = SqliteStateStore(tmp_path / "servicemate.db").load("C-101", "S1")
    assert stored.turn_index == 1 and len(stored.history) == 2
    app.states.close()
    app.memory.close()


def test_the_shipped_settings_file_has_the_memory_block():
    settings = load_settings(REPO_ROOT / "configs" / "settings.yaml")
    mem = settings.memory
    assert (mem.short_term, mem.ranking, mem.top_k, mem.summary_tokens) == ("s1", "hybrid", 5, 250)
    assert (mem.weight_relevance, mem.weight_recency, mem.weight_importance) == (0.5, 0.3, 0.2)
    assert settings.budget.packer == "priority" and settings.budget.prompt_target == 2500


def test_a_typo_in_the_memory_settings_is_rejected(tmp_path):
    path = tmp_path / "settings.yaml"
    path.write_text("memory:\n  shortterm: s2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="memory.shortterm"):
        load_settings(path)
