import pytest

from servicemate.app.bootstrap import make_short_term
from servicemate.config import load_settings
from servicemate.core.shortterm import S1Window, S2Summary, S3Slots, SummaryUsage, make_strategy
from servicemate.core.state import ConversationState
from servicemate.core.summary import (
    ExtractiveSummariser,
    LlmSummariser,
    clip,
    extract_entities,
    split_summary,
)
from servicemate.llm.client import Message
from servicemate.llm.tokens import HeuristicCounter
from servicemate.observability.logger import BoundLogger, ListLogger
from servicemate.testing.fakes import FakeLLM

COUNTER = HeuristicCounter()


def user(text):
    return Message("user", text)


def assistant(text):
    return Message("assistant", text)


def logger():
    sink = ListLogger()
    return sink, BoundLogger(sink, run_id="r", session_id="S1", turn_id=1, customer_id="C-101")


# -- entities -------------------------------------------------------------------------------------------
def test_entities_are_found_in_order_without_repeats():
    text = "Please book Bruno's full groom on Saturday 2026-12-12 at 9 am with Asha, booking B-0001. Bruno again"
    assert extract_entities(text) == [
        "Bruno",
        "full groom",
        "saturday",
        "2026-12-12",
        "9 am",
        "Asha",
        "B-0001",
    ]
    assert extract_entities("hello, thanks") == []
    assert extract_entities("Is Max ready at 10:30?") == ["Max", "10:30"]


def test_clip_collapses_white_space_and_adds_dots():
    assert clip("a  b\n c", 50) == "a b c"
    assert clip("x" * 20, 10) == "xxxxxxx..." and len(clip("x" * 20, 10)) == 10


def test_split_summary_separates_the_facts_line():
    facts, lines = split_summary("facts: Bruno; 2026-12-12\n- customer: hi\n\n- result: Done.")
    assert facts == ["Bruno", "2026-12-12"] and lines == ["- customer: hi", "- result: Done."]
    assert split_summary("") == ([], [])


# -- the extractive summary ------------------------------------------------------------------------------
def test_the_extractive_summary_keeps_facts_and_one_line_per_customer_message():
    summariser = ExtractiveSummariser(COUNTER)
    turns = [
        user("My cat Luna is shy and I want a bath on 2026-12-12"),
        assistant("I can do this: Book Luna's bath. Please reply yes."),
        user("yes"),
        assistant("Done. Your booking is confirmed: Luna's bath (booking B-0001). Anything else?"),
    ]
    outcome = summariser.summarise("", turns, 250)
    assert outcome.source == "extractive" and outcome.llm_calls == 0
    facts, lines = split_summary(outcome.text)
    assert {"Luna", "2026-12-12", "bath", "B-0001"} <= set(facts)
    assert lines[0].startswith("- customer: My cat Luna")
    assert any(line.startswith("- result: Done") for line in lines)
    assert not any("I can do this" in line for line in lines)  # a proposal is not a result


def test_a_second_update_merges_and_a_repeated_fact_moves_to_the_end():
    summariser = ExtractiveSummariser(COUNTER)
    first = summariser.summarise("", [user("Bruno on 2026-12-12")], 250).text
    second = summariser.summarise(first, [user("Luna and Bruno")], 250).text
    facts, lines = split_summary(second)
    assert facts == ["2026-12-12", "Luna", "Bruno"] and len(lines) == 2


def test_the_summary_respects_its_token_cap_and_drops_the_oldest_first():
    summariser = ExtractiveSummariser(COUNTER)

    def pet(i):
        return f"Pet{chr(97 + i // 26)}{chr(97 + i % 26)}"  # Petaa, Petab, ...

    turns = [user(f"Message number {i} about {pet(i)} " + "x" * 90) for i in range(30)]
    outcome = summariser.summarise("", turns, 120)
    assert COUNTER.count(outcome.text) <= 120
    facts, lines = split_summary(outcome.text)
    assert lines and "Message number 29" in lines[-1]
    assert not any("number 0 " in line for line in lines)
    assert pet(29) in facts and pet(0) not in facts  # the newest facts are kept


def test_trimming_an_existing_summary_needs_no_new_turns():
    summariser = ExtractiveSummariser(COUNTER)
    long = (
        "facts: "
        + "; ".join(f"fact{i}" for i in range(40))
        + "\n"
        + "\n".join(f"- customer: line {i} " + "y" * 80 for i in range(10))
    )
    shorter = summariser.summarise(long, [], 60)
    assert COUNTER.count(shorter.text) <= 60 and shorter.text
    tiny = summariser.summarise("facts: " + "; ".join("word" * 30 for _ in range(5)), [], 10)
    assert COUNTER.count(tiny.text) <= 10 + 3


# -- the model summary ------------------------------------------------------------------------------------
def test_the_model_summary_is_one_call_at_temperature_zero_and_is_logged():
    llm = FakeLLM(["- Luna has a bath booked on 2026-12-12 (B-0001)."], counter=COUNTER)
    sink, log = logger()
    outcome = LlmSummariser(llm, COUNTER).summarise(
        "", [user("book Luna"), assistant("Done.")], 250, log
    )
    assert outcome.source == "llm" and outcome.text.startswith("- Luna") and outcome.llm_calls == 1
    assert outcome.prompt_tokens > 0 and outcome.completion_tokens > 0
    call = llm.calls[0]
    assert (
        call["temperature"] == 0.0 and call["max_tokens"] == 200 and call["response_format"] is None
    )
    assert "PREVIOUS SUMMARY:\n(none)" in call["messages"][1].content
    event = sink.of_type("llm_call")[0]
    assert (
        event["purpose"] == "summariser"
        and event["within_cap"] is True
        and event["temperature"] == 0.0
    )


def test_a_failing_model_falls_back_to_the_extractive_summary():
    llm = FakeLLM([RuntimeError("down")], counter=COUNTER)
    sink, log = logger()
    outcome = LlmSummariser(llm, COUNTER).summarise("", [user("Bruno on 2026-12-12")], 250, log)
    assert outcome.source == "fallback" and outcome.llm_calls == 0 and "Bruno" in outcome.text
    assert sink.of_type("error")[0]["kind"] == "summariser_failed"


@pytest.mark.parametrize("answer", ["", "   ", '{"summary": "x"}', "word " * 400])
def test_an_unusable_model_answer_falls_back_but_the_call_is_counted(answer):
    llm = FakeLLM([answer], counter=COUNTER)
    outcome = LlmSummariser(llm, COUNTER).summarise("", [user("Bruno on 2026-12-12")], 100)
    assert outcome.source == "fallback" and outcome.llm_calls == 1 and "Bruno" in outcome.text
    assert COUNTER.count(outcome.text) <= 100


def test_the_summariser_prompt_stays_inside_the_cap_whatever_the_input():
    llm = FakeLLM(["- ok"], counter=COUNTER)
    turns = [user("long message " + "z" * 3000) for _ in range(40)]
    LlmSummariser(llm, COUNTER).summarise("facts: " + "a; " * 300, turns, 250)
    assert COUNTER.count(llm.calls[0]["messages"]) <= 2500


# -- the strategies -------------------------------------------------------------------------------------------
def history_of(turns):
    state = ConversationState(session_id="S1", customer_id="C-101")
    for i in range(1, turns + 1):
        state.history += [
            {"role": "user", "content": f"u{i}"},
            {"role": "assistant", "content": f"a{i}"},
        ]
        state.turn_index = i
    return state


def test_s1_returns_the_last_k_pairs_and_nothing_else():
    state = history_of(6)
    assert [m.content for m in S1Window(2).recent(state)] == ["u5", "a5", "u6", "a6"]
    assert [m.content for m in S1Window(10).recent(state)][:2] == ["u1", "a1"]
    assert S1Window(0).recent(state) == []
    assert S1Window(2).after_turn(state) == SummaryUsage() and state.rolling_summary == ""


def test_s3_keeps_only_the_last_pair():
    assert [m.content for m in S3Slots().recent(history_of(5))] == ["u5", "a5"]
    assert S3Slots().recent(history_of(0)) == []


def test_s2_refreshes_the_summary_every_two_turns_and_never_leaves_a_gap():
    s2 = S2Summary(ExtractiveSummariser(COUNTER), recent_pairs=2, every=2)
    state = history_of(0)
    updates, sizes = [], []
    for turn in range(1, 9):
        state.history += [
            {"role": "user", "content": f"Pet{turn} asks"},
            {"role": "assistant", "content": f"a{turn}"},
        ]
        state.turn_index = turn
        s2.after_turn(state)
        updates.append(state.summarised_messages)
        sizes.append(len(s2.recent(state)))
    assert updates == [0, 0, 0, 4, 4, 8, 8, 12]
    assert sizes == [2, 4, 6, 4, 6, 4, 6, 4]  # at most recent_pairs + every pairs, never a gap
    assert "Pet1" in state.rolling_summary and "Pet6" in state.rolling_summary
    assert "Pet8" not in state.rolling_summary  # still verbatim


def test_s2_with_a_model_counts_one_extra_call_per_refresh():
    llm = FakeLLM(["- summary one", "- summary two"], counter=COUNTER)
    s2 = S2Summary(LlmSummariser(llm, COUNTER), recent_pairs=2, every=2)
    state = history_of(3)
    assert s2.after_turn(state).llm_calls == 0
    state = history_of(4)
    usage = s2.after_turn(state)
    assert (
        usage.llm_calls == 1
        and usage.prompt_tokens > 0
        and state.rolling_summary == "- summary one"
    )
    assert state.summarised_messages == 4 and llm.remaining == 1


def test_s2_catches_up_after_a_forget_cleared_the_summary():
    s2 = S2Summary(ExtractiveSummariser(COUNTER), recent_pairs=2, every=2)
    state = history_of(10)
    state.rolling_summary, state.summarised_messages = "", 0  # what scrub_state leaves behind
    assert len(s2.recent(state)) == 20  # nothing is lost while the summary is missing
    s2.after_turn(state)
    assert state.summarised_messages == 16 and state.rolling_summary and len(s2.recent(state)) == 4


def test_make_strategy_and_make_short_term_follow_the_settings():
    assert isinstance(make_strategy("s1", pairs=3), S1Window)
    assert isinstance(make_strategy("s3", pairs=3), S3Slots)
    with pytest.raises(ValueError, match="needs a summariser"):
        make_strategy("s2", pairs=3)
    with pytest.raises(ValueError, match="memory.short_term"):
        make_strategy("s9", pairs=3)
    settings = load_settings()
    llm = FakeLLM()
    assert isinstance(make_short_term(settings, llm, COUNTER), S1Window)
    settings.memory.short_term, settings.memory.summariser = "s2", "extractive"
    strategy = make_short_term(settings, llm, COUNTER)
    assert isinstance(strategy, S2Summary) and isinstance(
        strategy._summariser, ExtractiveSummariser
    )
    settings.memory.summariser = "llm"
    assert isinstance(make_short_term(settings, llm, COUNTER)._summariser, LlmSummariser)
    settings.memory.short_term = "s3"
    assert isinstance(make_short_term(settings, llm, COUNTER), S3Slots)
