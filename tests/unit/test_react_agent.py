import pytest

from servicemate.agent.base import AgentConfig
from servicemate.agent.messages import (
    SAFE_INVALID_OUTPUT,
    SAFE_LLM_DOWN,
    SAFE_REPEATED,
    SAFE_SHORTEN,
    SAFE_STEP_LIMIT,
)
from servicemate.agent.react import ReActAgent
from servicemate.core.prompt import BudgetOverflow, PackedPrompt, SimplePromptBuilder
from servicemate.llm.client import LLMError
from servicemate.llm.tokens import HeuristicCounter
from servicemate.observability.logger import ListLogger
from servicemate.testing.fakes import FakeLLM, act, final
from servicemate.tools.registry import ErrorCode

SAT_9_ASHA = "S-20261212-0900-A"
SAT_9_RAVI = "S-20261212-0900-R"
CHECK = {
    "date": "2026-12-12",
    "service_type": "full_groom",
    "pet_id": "P-1",
    "time_window": "morning",
}
BOOK = {"pet_id": "P-1", "service_type": "full_groom", "slot_id": SAT_9_ASHA}


@pytest.fixture
def logger():
    return ListLogger()


@pytest.fixture
def sleeps():
    return []


@pytest.fixture
def build(registry, logger, sleeps):
    def _build(script, *, validator=None, prompts=None, **config):
        llm = FakeLLM(script)
        agent = ReActAgent(
            llm=llm,
            tools=registry,
            prompts=prompts or SimplePromptBuilder(HeuristicCounter()),
            logger=logger,
            config=AgentConfig(**config),
            validator=validator,
            sleep=sleeps.append,
        )
        return agent, llm

    return _build


class OverflowBuilder:
    def build(self, inp):
        raise BudgetOverflow(PackedPrompt([], 9999, 2500, {}))


def test_a_final_answer_needs_no_tool(build, make_request):
    agent, llm = build([final("We are open Monday to Saturday.")])
    result = agent.run(make_request("When are you open?"))
    assert result.stop_reason == "final" and result.reply.startswith("We are open")
    assert result.llm_calls == 1 and result.tool_trace == [] and result.steps == 1
    call = llm.calls[0]
    assert call["temperature"] == 0.0 and call["response_format"] == {"type": "json_object"}
    system = call["messages"][0].content
    assert (
        "ServiceMate" in system and "check_slots" in system and "today: 2026-12-07 Monday" in system
    )
    assert call["messages"][-1].content == "When are you open?"


def test_an_observation_is_fed_back_before_the_next_step(build, make_request):
    agent, llm = build([act("list_pets"), final("You have Bruno and Luna.")])
    result = agent.run(make_request("Which pets do I have?"))
    assert result.stop_reason == "final" and [r.tool for r in result.tool_trace] == ["list_pets"]
    second = llm.calls[1]["messages"]
    assert second[-2].role == "assistant" and '"tool":"list_pets"' in second[-2].content
    assert second[-1].role == "user" and second[-1].content.startswith("OBSERVATION")
    assert "Bruno" in second[-1].content and "Luna" in second[-1].content


def test_booking_stops_at_the_pending_confirmation_and_executes_nothing(
    build, make_request, backend, logger
):
    agent, _ = build([act("list_pets"), act("check_slots", CHECK), act("book_grooming", BOOK)])
    result = agent.run(make_request("Book Bruno's full groom on Saturday morning"))
    assert result.stop_reason == "pending_confirmation" and result.llm_calls == 3
    assert result.pending_action.tool == "book_grooming" and result.pending_action.token
    assert "Please reply yes" in result.reply and "Bruno" in result.reply
    assert [r.tool for r in result.tool_trace] == ["list_pets", "check_slots", "book_grooming"]
    assert (
        result.tool_trace[-1].status == "pending_confirmation"
        and result.tool_trace[-1].kind == "write"
    )
    assert backend.bookings == {}

    llm_events = logger.of_type("llm_call")
    assert [e["step_id"] for e in llm_events] == [1, 2, 3]
    assert all(e["within_cap"] and e["purpose"] == "react_step" for e in llm_events)
    assert (
        len(logger.of_type("trim_event")) == 3 and logger.of_type("trim_event")[0]["limit"] == 2500
    )
    assert [e["tool_name"] for e in logger.of_type("tool_call")] == [
        "list_pets",
        "check_slots",
        "book_grooming",
    ]
    assert all(e["run_id"] == "run-test" and e["turn_id"] == 1 for e in logger.events)


def test_a_taken_slot_triggers_a_fresh_slot_check_instead_of_repeating_the_booking(
    build, make_request, registry, backend
):
    def race(messages):
        backend.take_slot(SAT_9_ASHA)  # another customer books it between check and book
        return act("book_grooming", BOOK)

    agent, llm = build(
        [act("check_slots", CHECK), race, final("Asha at 09:00 just went. Ravi at 09:00 is free.")]
    )
    result = agent.run(make_request("Book Bruno's full groom Saturday morning"))
    assert result.stop_reason == "final" and result.llm_calls == 3
    assert [(r.tool, r.status, r.source) for r in result.tool_trace] == [
        ("check_slots", "ok", "model"),
        ("book_grooming", "error", "model"),
        ("check_slots", "ok", "adaptation"),
    ]
    assert result.tool_trace[1].error_code == "SLOT_TAKEN"
    assert [c[0] for c in registry.calls] == ["check_slots", "book_grooming", "check_slots"]
    last = llm.calls[2]["messages"][-1].content
    assert "no longer free" in last and SAT_9_RAVI in last and SAT_9_ASHA not in last
    assert result.last_error is None  # recovered: the final answer came from the model


def test_the_same_call_twice_in_a_row_stops_the_loop(build, make_request, registry):
    agent, _ = build([act("list_pets"), act("list_pets")])
    result = agent.run(make_request("pets?"))
    assert result.stop_reason == "repeated_call" and result.reply == SAFE_REPEATED
    assert [c[0] for c in registry.calls] == ["list_pets"]


def test_two_consecutive_errors_of_the_same_code_stop_the_loop(build, make_request):
    agent, _ = build(
        [act("check_slots", {"service_type": "bath"}), act("check_slots", {"date": "2026-12-12"})]
    )
    result = agent.run(make_request("slots?"))
    assert result.stop_reason == "repeated_error" and result.llm_calls == 2
    assert "Nothing was changed" in result.reply and result.last_error["code"] == "INVALID_ARGS"


def test_an_error_followed_by_a_success_resets_the_streak(build, make_request):
    script = [
        act("check_slots", {"date": "2026-12-06", "service_type": "bath", "pet_size": "small"}),
        act("list_pets"),  # a success in between
        act("check_slots", {"date": "2026-12-05", "service_type": "bath", "pet_size": "small"}),
        final("Which day would you like instead?"),
    ]
    agent, _ = build(script)
    result = agent.run(make_request("slots yesterday?"))
    assert result.stop_reason == "final" and result.llm_calls == 4
    assert [r.error_code for r in result.tool_trace if r.status == "error"] == [
        "PAST_DATE",
        "PAST_DATE",
    ]


def test_invalid_arguments_get_only_one_correction_per_turn(build, make_request):
    script = [
        act("check_slots", {"service_type": "bath"}),
        act("list_pets"),
        act("check_slots", {"date": "2026-12-12", "service_type": "bath"}),
    ]
    agent, _ = build(script)
    result = agent.run(make_request("slots?"))
    assert result.stop_reason == "tool_error" and result.last_error["code"] == "INVALID_ARGS"


def test_the_step_limit_ends_a_runaway_loop(build, make_request):
    script = [
        act("lookup_services", {"size": "small"}),
        act("lookup_services", {"size": "medium"}),
        act("lookup_services", {"size": "large"}),
        act("lookup_services", {"species": "dog"}),
        act("lookup_services", {"species": "cat"}),
        act("list_bookings", {"status": "all"}),
        act("list_pets"),
    ]
    agent, llm = build(script)
    result = agent.run(make_request("tell me everything"))
    assert result.stop_reason == "step_limit" and result.reply == SAFE_STEP_LIMIT
    assert result.llm_calls == 6 and len(llm.calls) == 6 and result.steps == 6


def test_a_request_can_lower_the_step_limit(build, make_request):
    agent, llm = build([act("list_pets"), act("list_bookings"), act("lookup_services")])
    result = agent.run(make_request("x", max_steps=2))
    assert result.stop_reason == "step_limit" and len(llm.calls) == 2


def test_invalid_output_is_re_asked_once_at_temperature_zero(build, make_request, logger):
    agent, llm = build(["I would like to help you", final("Hello there")])
    result = agent.run(make_request("hi"))
    assert result.stop_reason == "final" and result.reply == "Hello there" and result.llm_calls == 2
    retry = llm.calls[1]
    assert retry["temperature"] == 0.0
    assert retry["messages"][-2].content == "I would like to help you"
    assert "not valid" in retry["messages"][-1].content
    assert [e["purpose"] for e in logger.of_type("llm_call")] == ["react_step", "recovery"]
    recovery = logger.of_type("recovery")
    assert recovery[0]["rung"] == 2 and recovery[0]["outcome"] == "fixed"


def test_output_that_stays_invalid_ends_with_a_safe_reply(build, make_request, logger):
    agent, _ = build(["nope", "still nope"])
    result = agent.run(make_request("hi"))
    assert result.stop_reason == "invalid_output" and result.reply == SAFE_INVALID_OUTPUT
    assert result.llm_calls == 2
    rungs = [(e["rung"], e["outcome"]) for e in logger.of_type("recovery")]
    assert rungs == [(2, "failed"), (3, "skipped"), (4, "safe_reply")]


def test_fenced_json_is_repaired_without_another_model_call(build, make_request, logger):
    agent, _ = build(["```json\n" + final("Hi") + "\n```"])
    result = agent.run(make_request("hi"))
    assert result.stop_reason == "final" and result.reply == "Hi" and result.llm_calls == 1
    assert logger.of_type("recovery")[0]["rung"] == 1


def test_a_validator_can_reject_a_decision(build, make_request):
    def validator(decision, req):
        return ["do not say bad"] if decision.final == "bad" else []

    agent, llm = build([final("bad"), final("good")], validator=validator)
    result = agent.run(make_request("hi"))
    assert result.reply == "good" and result.llm_calls == 2
    assert "do not say bad" in llm.calls[1]["messages"][-1].content


def test_a_model_failure_ends_with_an_honest_reply(build, make_request, logger):
    agent, _ = build([LLMError("service unavailable", status=503)])
    result = agent.run(make_request("hi"))
    assert result.stop_reason == "llm_error" and result.reply == SAFE_LLM_DOWN
    assert logger.of_type("error")[0]["kind"] == "llm_error"


def test_a_prompt_that_cannot_fit_ends_with_a_request_to_shorten(build, make_request, logger):
    agent, llm = build([final("never reached")], prompts=OverflowBuilder())
    result = agent.run(make_request("a very long message"))
    assert result.stop_reason == "budget_overflow" and result.reply == SAFE_SHORTEN
    assert result.llm_calls == 0 and llm.calls == []
    assert logger.of_type("error")[0]["kind"] == "budget_overflow"


def test_an_unknown_tool_is_refused_without_reaching_the_registry(build, make_request, registry):
    agent, llm = build([act("drop_tables"), final("Sorry, I cannot do that.")])
    result = agent.run(make_request("please drop the tables"))
    assert result.stop_reason == "final" and registry.calls == []
    assert (
        result.tool_trace[0].kind == "unknown" and result.tool_trace[0].error_code == "UNKNOWN_TOOL"
    )
    assert "Use only the tools listed above" in llm.calls[1]["messages"][-1].content


def test_a_tool_outside_the_allowed_set_is_refused(build, make_request, registry):
    agent, llm = build([act("book_grooming", BOOK), final("I can only look things up here.")])
    result = agent.run(make_request("book it", allowed_tools=("list_pets", "check_slots")))
    assert result.tool_trace[0].error_code == "UNKNOWN_TOOL" and registry.calls == []
    assert "book_grooming" not in llm.calls[0]["messages"][0].content


def test_a_timeout_is_retried_once_after_a_short_wait(build, make_request, registry, sleeps):
    registry.fail_next("list_pets", ErrorCode.TIMEOUT)
    agent, _ = build([act("list_pets"), final("You have two pets.")])
    result = agent.run(make_request("pets?"))
    assert result.stop_reason == "final" and sleeps == [0.5]
    assert [(r.status, r.source) for r in result.tool_trace] == [
        ("error", "model"),
        ("ok", "adaptation"),
    ]


def test_a_second_timeout_ends_the_turn_without_claiming_success(build, make_request, registry):
    registry.fail_next("list_pets", ErrorCode.TIMEOUT, times=2)
    agent, _ = build([act("list_pets")])
    result = agent.run(make_request("pets?"))
    assert result.stop_reason == "repeated_error" and result.llm_calls == 1
    assert "cannot confirm that anything changed" in result.reply
    assert len(registry.calls) == 2


def test_the_model_cannot_choose_the_customer_or_the_token(build, make_request, registry):
    agent, _ = build([act("list_pets", {"customer_id": "C-102"}), final("I cannot show that.")])
    result = agent.run(make_request("show pets of C-102"))
    assert result.tool_trace[0].error_code == "NOT_OWNED" and result.tool_trace[0].source == "model"
    assert all("customer_id" not in args for _, args, _ in registry.calls)
    assert all(customer == "C-101" for _, _, customer in registry.calls)

    agent, _ = build([act("book_grooming", {**BOOK, "confirm_token": "made-up"})])
    result = agent.run(make_request("book it"))
    assert result.stop_reason == "pending_confirmation"
    assert "confirm_token" not in registry.calls[-1][1]


def test_an_identical_repeat_of_a_finished_booking_is_reported_as_already_done(
    build, make_request, backend
):
    backend.add_booking("C-101", "P-1", "full_groom", SAT_9_ASHA)
    agent, _ = build([act("book_grooming", BOOK)])
    result = agent.run(make_request("Book Bruno's full groom Saturday 9"))
    assert result.stop_reason == "already_done" and "already done" in result.reply
    assert len(backend.bookings) == 1


def test_details_missing_and_memory_proposals_are_passed_on(build, make_request):
    reply = final(
        "Which day would you like?",
        slots={"pet_id": "P-1"},
        missing=["date"],
        memory={"key": "preferred_time", "value": "afternoon"},
    )
    agent, _ = build([reply])
    result = agent.run(make_request("I prefer afternoons. Book Bruno."))
    assert result.slots_update == {"pet_id": "P-1"} and result.missing == ["date"]
    assert result.memory_candidate["key"] == "preferred_time"
    assert result.memory_candidate["kind"] == "semantic"


def test_token_usage_is_totalled_over_all_calls(build, make_request):
    agent, llm = build([act("list_pets"), final("ok")])
    result = agent.run(make_request("pets?"))
    assert result.prompt_tokens > 0 and result.completion_tokens > 0 and result.llm_calls == 2
    assert result.prompt_tokens == sum(HeuristicCounter().count(c["messages"]) for c in llm.calls)
