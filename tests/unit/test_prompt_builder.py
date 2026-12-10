import pytest

from servicemate.core.prompt import (
    BudgetOverflow,
    PromptBuilder,
    PromptInput,
    SimplePromptBuilder,
    format_state,
    format_tool,
)
from servicemate.core.state import ConversationState, PendingAction
from servicemate.llm.client import Message
from servicemate.llm.tokens import HeuristicCounter
from servicemate.memory.store import Fact
from servicemate.tools.registry import TOOL_SPECS


def make_state():
    return ConversationState("S1", "C-101", session_date="2026-12-12")  # a Saturday


def make_input(**overrides):
    values = dict(
        purpose="react_step",
        system="You are ServiceMate.",
        state=make_state(),
        user_message="Book Bruno on Saturday",
        tool_specs=list(TOOL_SPECS),
    )
    values.update(overrides)
    return PromptInput(**values)


def pairs(n, size=200):
    turns = []
    for i in range(n):
        turns.append(Message("user", f"u{i} " + "x" * size))
        turns.append(Message("assistant", f"a{i} " + "y" * size))
    return turns


def facts(n):
    return [Fact(f"f{i}", "C-101", "semantic", f"key{i}", "v" * 60) for i in range(n)]


def test_builder_satisfies_the_protocol():
    assert isinstance(SimplePromptBuilder(HeuristicCounter()), PromptBuilder)


def test_messages_are_ordered_and_sections_are_labelled():
    builder = SimplePromptBuilder(HeuristicCounter())
    scratch = [Message("assistant", '{"action": 1}'), Message("user", "OBSERVATION {}")]
    packed = builder.build(
        make_input(
            memory_facts=facts(1),
            rolling_summary="earlier: asked about prices",
            recent_turns=pairs(1, 10),
            scratchpad=scratch,
        )
    )
    roles = [m.role for m in packed.messages]
    assert roles == ["system", "user", "assistant", "user", "assistant", "user"]
    assert [m.content for m in packed.messages[-2:]] == [s.content for s in scratch]
    system = packed.messages[0].content
    for label in ("TOOLS:", "STATE:", "MEMORY:", "SUMMARY:"):
        assert label in system
    assert "today: 2026-12-12 Saturday" in system
    assert packed.messages[3].content == "Book Bruno on Saturday"
    assert set(packed.segment_tokens) == {
        "system",
        "tools",
        "state",
        "memory",
        "summary",
        "recent",
        "scratchpad",
        "user",
    }
    assert packed.trim_actions == []


def test_state_text_shows_pending_action_and_missing_details():
    state = make_state()
    state.slots = {"pet_id": "P-1"}
    state.missing_slots = ["time_window"]
    state.pending_action = PendingAction("PA-1", "book_grooming", {}, "Book Bruno", "tok", "")
    text = format_state(state)
    assert "pet_id=P-1" in text and "still needed: time_window" in text
    assert "waiting for confirmation: Book Bruno" in text


def test_tool_line_marks_required_arguments():
    spec = next(s for s in TOOL_SPECS if s.name == "check_slots")
    line = format_tool(spec)
    assert line.startswith("- check_slots(date*:") and "[read]" in line and "groomer:" in line


def test_old_turns_are_cut_first_and_reported():
    counter = HeuristicCounter()
    builder = SimplePromptBuilder(counter, limit=900)
    packed = builder.build(make_input(recent_turns=pairs(10)))
    assert packed.prompt_tokens_est <= 900
    assert packed.trim_actions and packed.trim_actions[0]["segment"] == "recent"
    kept = [m for m in packed.messages[1:-1]]
    assert kept and kept[-1].content.startswith("a9")  # newest turns survive, oldest are gone


def test_cut_order_is_recent_then_memory_then_summary():
    builder = SimplePromptBuilder(HeuristicCounter(), limit=700)
    packed = builder.build(
        make_input(recent_turns=pairs(6), memory_facts=facts(12), rolling_summary="s" * 900)
    )
    segments = [a["segment"] for a in packed.trim_actions]
    assert segments == sorted(segments, key=["recent", "memory", "summary"].index)
    assert "recent" in segments and "memory" in segments
    assert packed.prompt_tokens_est <= 700
    assert all("dropped_fact_ids" in a for a in packed.trim_actions if a["segment"] == "memory")


def test_long_user_message_is_cut_head_and_tail_with_a_notice():
    builder = SimplePromptBuilder(HeuristicCounter(), limit=800)
    text = "start " + "word " * 1200 + "end"
    packed = builder.build(make_input(user_message=text))
    user = next(m for m in packed.messages if m.role == "user")
    assert user.content.startswith("start") and user.content.endswith("end")
    assert "[...cut...]" in user.content
    assert {"segment": "user", "action": "head_tail_truncate"} in packed.trim_actions


def test_scratchpad_observations_are_shortened_before_the_user_message():
    builder = SimplePromptBuilder(HeuristicCounter(), limit=700, observation_chars=200)
    scratch = [Message("assistant", "{}"), Message("user", "OBSERVATION " + "d" * 3000)]
    packed = builder.build(make_input(scratchpad=scratch))
    assert {"segment": "scratchpad", "action": "truncate_observations"} in packed.trim_actions
    assert len(packed.messages[-1].content) <= 210


def test_overflow_is_raised_when_nothing_is_left_to_cut():
    builder = SimplePromptBuilder(HeuristicCounter(), limit=50)
    with pytest.raises(BudgetOverflow) as info:
        builder.build(make_input())
    assert info.value.packed.prompt_tokens_est > 50 and info.value.packed.limit == 50


@pytest.mark.parametrize(
    "turns,fact_count,summary,user", [(30, 20, "s" * 1500, "u" * 3000), (3, 5, "", "hi")]
)
def test_packed_prompt_never_exceeds_the_limit(turns, fact_count, summary, user):
    builder = SimplePromptBuilder(HeuristicCounter(), limit=2500)
    packed = builder.build(
        make_input(
            recent_turns=pairs(turns, 300),
            memory_facts=facts(fact_count),
            rolling_summary=summary,
            user_message=user,
        )
    )
    assert packed.prompt_tokens_est <= 2500
