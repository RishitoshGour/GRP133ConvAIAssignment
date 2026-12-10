import json

import pytest

from servicemate.agent.adapter import ErrorAdapter
from servicemate.agent.base import AgentConfig
from servicemate.agent.baseline import BaselineAgent, ReferenceFailure, resolve_refs
from servicemate.agent.messages import SAFE_INVALID_OUTPUT, SAFE_LLM_DOWN
from servicemate.agent.types import ToolCall, ToolCallRecord
from servicemate.core.prompt import SimplePromptBuilder
from servicemate.llm.client import LLMError
from servicemate.llm.tokens import HeuristicCounter
from servicemate.observability.logger import ListLogger
from servicemate.testing.fakes import FakeLLM
from servicemate.tools.registry import ErrorCode

SAT_9_ASHA = "S-20261212-0900-A"
CHECK = {
    "date": "2026-12-12",
    "service_type": "full_groom",
    "pet_id": "P-1",
    "time_window": "morning",
}
BOOKING_PLAN = {
    "steps": [
        {"id": "s1", "tool": "check_slots", "args": CHECK},
        {
            "id": "s2",
            "tool": "book_grooming",
            "args": {
                "pet_id": "P-1",
                "service_type": "full_groom",
                "slot_id": "$s1.slots.0.slot_id",
            },
        },
    ],
    "final": None,
}


@pytest.fixture
def logger():
    return ListLogger()


@pytest.fixture
def build(registry, logger):
    def _build(script):
        llm = FakeLLM(script)
        agent = BaselineAgent(
            llm=llm,
            tools=registry,
            prompts=SimplePromptBuilder(HeuristicCounter()),
            logger=logger,
            config=AgentConfig(),
        )
        return agent, llm

    return _build


def test_references_are_resolved_from_earlier_results():
    results = {"s1": {"slots": [{"slot_id": "S-1"}, {"slot_id": "S-2"}], "date": "2026-12-12"}}
    assert resolve_refs("$s1.slots.1.slot_id", results) == "S-2"
    assert resolve_refs({"a": ["$s1.date", "plain"], "n": 3}, results) == {
        "a": ["2026-12-12", "plain"],
        "n": 3,
    }
    for bad in ("$s2.x", "$s1.slots.5.slot_id", "$s1.nothing"):
        with pytest.raises(ReferenceFailure):
            resolve_refs(bad, results)


def test_a_booking_plan_runs_in_one_model_call_and_stops_at_the_confirmation(
    build, make_request, registry, backend
):
    agent, llm = build([BOOKING_PLAN])
    result = agent.run(make_request("Book Bruno's full groom on Saturday morning"))
    assert result.stop_reason == "pending_confirmation" and result.llm_calls == 1
    assert result.pending_action.args["slot_id"] == SAT_9_ASHA
    assert [c[0] for c in registry.calls] == ["check_slots", "book_grooming"]
    assert backend.bookings == {} and "Please reply yes" in result.reply
    assert (
        llm.calls[0]["messages"][0].content.count("steps") >= 1
    )  # the planning protocol is in the prompt


def test_a_read_only_plan_gets_a_worded_reply_from_a_second_call(build, make_request):
    plan = {"steps": [{"id": "s1", "tool": "list_pets", "args": {}}], "final": None}
    agent, llm = build([plan, {"final": "You have Bruno and Luna."}])
    result = agent.run(make_request("Which pets do I have?"))
    assert result.stop_reason == "final" and result.reply == "You have Bruno and Luna."
    assert result.llm_calls == 2
    results_message = llm.calls[1]["messages"][-1].content
    assert results_message.startswith("RESULTS") and "Bruno" in results_message


def test_a_failed_reply_call_falls_back_to_the_raw_results(build, make_request):
    plan = {"steps": [{"id": "s1", "tool": "list_pets", "args": {}}], "final": None}
    agent, _ = build([plan, "not json at all"])
    result = agent.run(make_request("pets?"))
    assert (
        result.stop_reason == "final"
        and result.reply.startswith("Here is what I found")
        and "Bruno" in result.reply
    )

    agent, _ = build([plan, LLMError("down")])
    assert agent.run(make_request("pets?")).reply.startswith("Here is what I found")


def test_a_plan_without_tools_is_answered_directly(build, make_request):
    agent, _ = build([{"steps": [], "final": "We open at nine."}])
    result = agent.run(make_request("When do you open?"))
    assert (
        result.stop_reason == "final"
        and result.reply == "We open at nine."
        and result.llm_calls == 1
    )


def test_there_is_no_re_planning_after_an_error(build, make_request, backend):
    backend.take_slot(SAT_9_ASHA)
    plan = {
        "steps": [
            {
                "id": "s1",
                "tool": "book_grooming",
                "args": {"pet_id": "P-1", "service_type": "full_groom", "slot_id": SAT_9_ASHA},
            }
        ],
        "final": None,
    }
    agent, llm = build([plan])
    result = agent.run(make_request("Book Bruno Saturday 9"))
    assert (
        result.stop_reason == "tool_error"
        and result.last_error["code"] == ErrorCode.SLOT_TAKEN.value
    )
    assert (
        result.llm_calls == 1 and len(llm.calls) == 1
    )  # unlike ReAct: no fresh slot check, no alternatives
    assert "nothing was booked" in result.reply


def test_an_unresolvable_reference_stops_the_plan(build, make_request, registry):
    plan = {
        "steps": [
            {"id": "s1", "tool": "list_pets", "args": {}},
            {
                "id": "s2",
                "tool": "check_slots",
                "args": {"date": "$s1.nothing.0", "service_type": "bath"},
            },
        ]
    }
    agent, _ = build([plan])
    result = agent.run(make_request("slots?"))
    assert result.stop_reason == "tool_error" and result.last_error["code"] == "INVALID_ARGS"
    assert [c[0] for c in registry.calls] == ["list_pets"]


def test_invalid_plans_are_not_re_asked(build, make_request):
    agent, llm = build(["this is not a plan"])
    result = agent.run(make_request("hi"))
    assert result.stop_reason == "invalid_output" and result.reply == SAFE_INVALID_OUTPUT
    assert len(llm.calls) == 1


def test_a_model_failure_ends_with_an_honest_reply(build, make_request):
    agent, _ = build([LLMError("down", status=503)])
    result = agent.run(make_request("hi"))
    assert result.stop_reason == "llm_error" and result.reply == SAFE_LLM_DOWN


def test_baseline_logs_its_calls_with_the_same_fields_as_react(build, make_request, logger):
    agent, _ = build([BOOKING_PLAN])
    agent.run(make_request("Book Bruno Saturday morning"))
    event = logger.of_type("llm_call")[0]
    assert event["purpose"] == "baseline_plan" and event["within_cap"] is True
    assert {"prompt_tokens_api", "prompt_tokens_est", "completion_tokens", "latency_ms"} <= set(
        event
    )
    assert json.dumps(BOOKING_PLAN)  # the plan itself stays plain JSON


def record(tool="check_slots", status="ok", **args):
    return ToolCallRecord(1, tool, args, status)


def test_slot_taken_reuses_the_arguments_of_the_last_slot_check():
    plan = ErrorAdapter().adapt(
        "SLOT_TAKEN", ToolCall("book_grooming", {}), [record(date="2026-12-12")]
    )
    assert plan.action == "auto_call" and plan.auto_call.tool == "check_slots"
    assert plan.auto_call.args == {"date": "2026-12-12"} and "two" in plan.hint


def test_slot_taken_without_an_earlier_check_falls_back_to_a_hint():
    plan = ErrorAdapter().adapt(
        "SLOT_TAKEN", ToolCall("book_grooming", {}), [record(status="error")]
    )
    assert plan.action == "hint" and "check_slots" in plan.hint


@pytest.mark.parametrize("code", ["PET_NOT_FOUND", "NOT_OWNED"])
def test_unknown_pets_show_the_customers_own_pets(code):
    plan = ErrorAdapter().adapt(code, ToolCall("book_grooming", {}), [])
    assert (
        plan.action == "auto_call"
        and plan.auto_call.tool == "list_pets"
        and "Never guess" in plan.hint
    )


@pytest.mark.parametrize("code", ["PAST_DATE", "CLOSED_DAY"])
def test_date_rules_ask_for_a_new_date(code):
    plan = ErrorAdapter().adapt(code, ToolCall("check_slots", {}), [])
    assert plan.action == "hint" and "new date" in plan.hint


def test_a_second_booking_on_the_same_day_offers_to_reschedule():
    plan = ErrorAdapter().adapt("ONE_BOOKING_PER_PET_DAY", ToolCall("book_grooming", {}), [])
    assert plan.action == "auto_call" and plan.auto_call.tool == "list_bookings"
    assert "reschedule" in plan.hint


def test_vaccination_rule_refers_to_staff_and_gives_no_medical_advice():
    plan = ErrorAdapter().adapt("VACCINATION_REQUIRED", ToolCall("book_grooming", {}), [])
    assert (
        plan.action == "hint"
        and "staff" in plan.hint
        and "no veterinary advice" in plan.hint.lower()
    )


def test_timeouts_are_retried_once_then_the_turn_stops_honestly():
    adapter = ErrorAdapter(retry_wait_s=0.25)
    first = adapter.adapt("TIMEOUT", ToolCall("list_pets", {}), [])
    assert first.action == "retry" and first.wait_s == 0.25
    second = adapter.adapt("DB_LOCKED", ToolCall("list_pets", {}), [], retried=True)
    assert second.action == "stop" and "cannot confirm that anything changed" in second.reply


def test_invalid_arguments_get_one_correction_then_stop():
    adapter = ErrorAdapter()
    first = adapter.adapt("INVALID_ARGS", ToolCall("check_slots", {}), [], message="missing: date")
    assert first.action == "hint" and "missing: date" in first.hint
    again = adapter.adapt(
        "INVALID_ARGS", ToolCall("check_slots", {}), [], message="missing: date", corrections=1
    )
    assert again.action == "stop"


def test_unknown_codes_stop_with_an_honest_message():
    plan = ErrorAdapter().adapt("SOMETHING_NEW", ToolCall("x", {}), [], message="boom")
    assert plan.action == "stop" and "Nothing was changed" in plan.reply and "boom" in plan.reply
