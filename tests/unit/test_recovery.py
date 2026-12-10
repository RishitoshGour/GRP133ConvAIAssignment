import pytest

from servicemate.agent.base import AgentConfig
from servicemate.agent.messages import SAFE_INVALID_OUTPUT
from servicemate.agent.react import ReActAgent
from servicemate.checks.recovery import (
    RUNG_NAMES,
    plain_text_decision,
    reask_note,
    recovery_summary,
    rescue_note,
)
from servicemate.checks.validators import StepValidator
from servicemate.core.prompt import SimplePromptBuilder
from servicemate.llm.client import LLMError
from servicemate.llm.tokens import HeuristicCounter
from servicemate.observability.logger import ListLogger
from servicemate.testing.fakes import FakeLLM, act, final


@pytest.fixture
def logger():
    return ListLogger()


@pytest.fixture
def build(registry, logger):
    def _build(script, *, rungs=4, validator=None):
        llm = FakeLLM(script)
        agent = ReActAgent(
            llm=llm,
            tools=registry,
            prompts=SimplePromptBuilder(HeuristicCounter()),
            logger=logger,
            config=AgentConfig(recovery_rungs=rungs),
            validator=validator,
            sleep=lambda seconds: None,
        )
        return agent, llm

    return _build


def ladder(logger):
    return [(e["rung"], e["outcome"]) for e in logger.of_type("recovery") if "rung" in e]


# -- pieces -------------------------------------------------------------------------
def test_the_notes_tell_the_model_what_was_wrong():
    assert reask_note(["a", "b"]) == (
        "Your last reply was not valid: a; b. Reply again with ONE valid JSON object as specified."
    )
    assert "plain words" in rescue_note(["a"]) and "a" in rescue_note(["a"])
    assert RUNG_NAMES == {1: "repair", 2: "re-ask", 3: "plain-text rescue", 4: "safe reply"}


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Your slot is free at 09:00.", "Your slot is free at 09:00."),
        ('"Quoted message"', "Quoted message"),
        ("Assistant: Hello there", "Hello there"),
        ("ServiceMate: Hello there", "Hello there"),
        ("```\nFenced words\n```", "Fenced words"),
        ('{"thought": "x", "final": "From JSON"}', "From JSON"),
    ],
)
def test_plain_text_becomes_a_final_reply(text, expected):
    decision = plain_text_decision(text)
    assert decision is not None and decision.final == expected and decision.action is None


@pytest.mark.parametrize(
    "text", ["", "   ", "{broken", "[1, 2]", '{"final": 3}', '{"action": {}}', "x" * 800]
)
def test_unusable_text_gives_no_decision(text):
    assert plain_text_decision(text) is None


def test_recovery_summary_counts_runs_fixes_failures_and_skips_per_rung():
    events = [
        {"event_type": "recovery", "rung": 1, "outcome": "fixed"},
        {"event_type": "recovery", "rung": 2, "outcome": "fixed"},
        {"event_type": "recovery", "rung": 2, "outcome": "failed"},
        {"event_type": "recovery", "rung": 2, "outcome": "llm_error"},
        {"event_type": "recovery", "rung": 3, "outcome": "skipped"},
        {"event_type": "recovery", "rung": 4, "outcome": "safe_reply"},
        {"event_type": "recovery", "kind": "tool_error", "error_code": "SLOT_TAKEN"},
        {"event_type": "llm_call"},
        {"event_type": "recovery", "rung": 9, "outcome": "fixed"},
    ]
    table = recovery_summary(events)
    assert table[1] == {"ran": 1, "fixed": 1, "failed": 0, "skipped": 0}
    assert table[2] == {"ran": 3, "fixed": 1, "failed": 2, "skipped": 0}
    assert table[3] == {"ran": 0, "fixed": 0, "failed": 0, "skipped": 1}
    assert table[4] == {"ran": 1, "fixed": 0, "failed": 0, "skipped": 0}


# -- the ladder inside the agent ----------------------------------------------------
def test_rung_two_fixes_a_reply_that_the_business_rules_reject(build, make_request, logger):
    agent, llm = build(
        [final("A bath costs INR 123."), final("A bath costs INR 700 for a medium dog.")],
        validator=StepValidator(),
    )
    result = agent.run(make_request("how much is a bath"))
    assert result.reply.endswith("medium dog.") and result.llm_calls == 2
    assert "not a price from the price list" in llm.calls[1]["messages"][-1].content
    validation = logger.of_type("validation")[0]
    assert validation["ok"] is False and "INR 123" in validation["errors"][0]
    assert ladder(logger) == [(2, "fixed")]


def test_rung_three_turns_plain_words_into_the_reply_when_json_fails_twice(
    build, make_request, logger
):
    agent, llm = build(
        ["I would like to help", "still no json", "Your slot is free at 09:00."], rungs=4
    )
    result = agent.run(make_request("hi"))
    assert result.stop_reason == "final" and result.reply == "Your slot is free at 09:00."
    assert result.llm_calls == 3 and result.tool_trace == []
    assert ladder(logger) == [(2, "failed"), (3, "fixed")]
    assert [c["response_format"] for c in llm.calls] == [{"type": "json_object"}] * 2 + [None]
    assert "plain words" in llm.calls[2]["messages"][-1].content
    assert [e["purpose"] for e in logger.of_type("llm_call")] == [
        "react_step",
        "recovery",
        "recovery",
    ]


def test_the_plain_text_of_rung_three_must_pass_the_reply_checks_too(build, make_request, logger):
    agent, _ = build(["nope", "nope again", "That costs INR 999."], validator=StepValidator())
    result = agent.run(make_request("hi"))
    assert result.stop_reason == "invalid_output" and result.reply == SAFE_INVALID_OUTPUT
    assert ladder(logger) == [(2, "failed"), (3, "failed"), (4, "safe_reply")]


def test_a_rescue_that_is_not_text_ends_with_the_safe_reply(build, make_request, logger):
    agent, _ = build(["nope", "nope again", "{broken json"])
    result = agent.run(make_request("hi"))
    assert result.reply == SAFE_INVALID_OUTPUT and ladder(logger)[-2:] == [
        (3, "failed"),
        (4, "safe_reply"),
    ]


@pytest.mark.parametrize(
    "rungs, calls, expected",
    [
        (1, 1, [(2, "skipped"), (3, "skipped"), (4, "safe_reply")]),
        (2, 2, [(2, "failed"), (3, "skipped"), (4, "safe_reply")]),
        (3, 3, [(2, "failed"), (3, "failed"), (4, "safe_reply")]),
    ],
)
def test_the_ladder_stops_at_the_rung_of_the_settings(
    build, make_request, logger, rungs, calls, expected
):
    agent, llm = build(["nope", "nope", "{broken"], rungs=rungs)
    result = agent.run(make_request("hi"))
    assert result.reply == SAFE_INVALID_OUTPUT and len(llm.calls) == calls
    assert ladder(logger) == expected


def test_a_model_error_in_a_recovery_call_ends_the_ladder_with_the_safe_reply(
    build, make_request, logger
):
    down = LLMError("down", status=503)
    agent, _ = build(["nope", down, down])
    result = agent.run(make_request("hi"))
    assert result.reply == SAFE_INVALID_OUTPUT
    assert ladder(logger) == [(2, "llm_error"), (3, "llm_error"), (4, "safe_reply")]


def test_a_repaired_reply_needs_no_further_rung(build, make_request, logger):
    agent, _ = build(["```json\n" + final("Hi") + "\n```"])
    result = agent.run(make_request("hi"))
    assert result.reply == "Hi" and result.llm_calls == 1 and ladder(logger) == [(1, "fixed")]


def test_warnings_are_logged_but_do_not_start_a_recovery(build, make_request, logger):
    agent, _ = build(
        [
            act("list_pets", {}, slots={"date": "2026-12-06"}),
            final("Which day would you like instead?"),
        ],
        validator=StepValidator(),
    )
    result = agent.run(make_request("book yesterday"))
    assert result.llm_calls == 2 and ladder(logger) == []
    assert any("before today" in w for e in logger.of_type("validation") for w in e["warnings"])


def test_the_stated_intent_is_returned_with_the_result(build, make_request):
    agent, _ = build([act("list_pets", {}, intent="book"), final("Which pet?", intent="cancel")])
    result = agent.run(make_request("book"))
    assert result.intent == "book"  # the first one counts
