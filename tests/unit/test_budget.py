import json
import random

import pytest

from servicemate.core.budget import (
    SEGMENT_BUDGETS,
    USER_NOTICE,
    ContextBudgetManager,
    SummaryOnlyPacker,
    WindowPacker,
    clip_head,
    clip_tail,
    compress_observation,
    head_tail,
    make_packer,
)
from servicemate.core.prompt import BudgetOverflow, PromptInput
from servicemate.core.state import ConversationState, Mode, PendingAction
from servicemate.llm.client import Message
from servicemate.llm.tokens import HeuristicCounter
from servicemate.memory.store import Fact
from servicemate.tools.registry import specs_for_intent

COUNTER = HeuristicCounter()
LIMIT = 2500
PENDING = "Book Bruno's Full groom on Sat 12 Dec 2026 at 09:00 with Asha (INR 1100)"
# With the system text of 450 tokens, all tools, the default state and a short question the prompt has 799
# tokens; with short tool descriptions 703, with names only 603, and without the slots 568 (the minimum).


def tok(text):
    return COUNTER.count(text)


def text_of(tokens_wanted, seed="word"):
    """A text of about this many heuristic tokens."""
    words = " ".join(f"{seed}{i}" for i in range(tokens_wanted))
    return words[: int(tokens_wanted * 3.5)]


def system():
    return text_of(450, "rule")


def state(pending=False, slots=True):
    st = ConversationState(session_id="S1", customer_id="C-101", session_date="2026-12-07")
    if slots:
        st.slots = {"pet_id": "P-1", "service_type": "full_groom", "date": "2026-12-12"}
        st.missing_slots = ["time_window"]
        st.last_error = {"code": "SLOT_TAKEN"}
    if pending:
        st.pending_action = PendingAction(
            "PA-1", "book_grooming", {}, PENDING, "tok", "2026-12-07T09:10:00"
        )
        st.mode = Mode.AWAITING_CONFIRM
    return st


def facts(count, size=40):
    return [
        Fact(f"f{i}", "C-101", "semantic", f"note_{i}", text_of(size, f"v{i}x"), importance=0.5)
        for i in range(count)
    ]


def pairs(count, size=120):
    messages = []
    for i in range(count):
        messages.append(Message("user", f"turn {i} user: " + text_of(size, f"u{i}x")))
        messages.append(Message("assistant", f"turn {i} reply: " + text_of(size, f"a{i}x")))
    return messages


def observation(items, size=30):
    slots = [{"slot_id": f"S-{i}", "note": text_of(size)} for i in range(items)]
    body = {"tool": "check_slots", "status": "ok", "data": {"slots": slots}}
    return Message("user", "OBSERVATION " + json.dumps(body, separators=(",", ":")))


def make_input(**over):
    base = dict(
        purpose="react_step",
        system=system(),
        state=state(),
        user_message="Book Bruno's full groom on Saturday morning",
        tool_specs=specs_for_intent(None),
        memory_facts=[],
        rolling_summary="",
        recent_turns=[],
        scratchpad=[],
    )
    base.update(over)
    return PromptInput(**base)


def build(manager=None, **over):
    return (manager or ContextBudgetManager(COUNTER, LIMIT)).build(make_input(**over))


def manager(limit, cls=ContextBudgetManager, **kwargs):
    return cls(COUNTER, limit, **kwargs)


# -- no pressure ------------------------------------------------------------------------------------------
def test_a_prompt_under_the_target_is_left_alone():
    packed = build(memory_facts=facts(2), recent_turns=pairs(2, 20), rolling_summary="facts: Luna")
    assert packed.trim_actions == [] and packed.prompt_tokens_est <= LIMIT and packed.limit == LIMIT
    assert packed.prompt_tokens_est == COUNTER.count(packed.messages)
    assert packed.messages[0].role == "system" and packed.messages[-1].content.startswith("Book")
    head = packed.messages[0].content
    assert all(f"{name}:" in head for name in ("TOOLS", "STATE", "MEMORY", "SUMMARY"))
    assert set(packed.segment_tokens) == set(SEGMENT_BUDGETS)


def test_the_segment_table_adds_up_as_in_the_roadmap():
    assert sum(t for t, _ in SEGMENT_BUDGETS.values()) == 2500  # the planned prompt target
    assert sum(f for _, f in SEGMENT_BUDGETS.values()) == 900  # so cutting down is always possible


# -- the cut order -------------------------------------------------------------------------------------------
def test_the_scratchpad_is_compressed_before_anything_else_is_cut():
    scratch = [Message("assistant", '{"thought":"look"}'), observation(5, size=1500)]
    packed = build(scratchpad=scratch, memory_facts=facts(5), recent_turns=pairs(3, 60))
    assert [a["segment"] for a in packed.trim_actions] == ["scratchpad"]
    action = packed.trim_actions[0]
    assert action["action"] == "compress_observations"
    assert action["tokens_after"] < action["tokens_before"]
    assert len(packed.messages) == 1 + 6 + 1 + 2  # system, 3 pairs, user, scratchpad


def test_memory_is_reduced_from_5_to_3_to_1_lowest_score_first():
    many = facts(5, size=200)
    packed = build(manager(1400), memory_facts=many)
    memory = [a for a in packed.trim_actions if a["segment"] == "memory"]
    assert [(a["from"], a["to"]) for a in memory] == [(5, 3), (3, 1)]
    assert memory[0]["dropped_fact_ids"] == ["f3", "f4"]  # the last ones: ranked lowest
    assert memory[1]["dropped_fact_ids"] == ["f1", "f2"]
    assert all(a["tokens_after"] < a["tokens_before"] for a in memory)
    assert packed.prompt_tokens_est <= 1400
    assert many[0].value in packed.messages[0].content  # the best fact is the one that stays
    assert many[1].value not in packed.messages[0].content


def test_more_than_k_facts_are_capped_before_any_pressure():
    packed = build(memory_facts=facts(7, 5))
    assert packed.trim_actions == [
        {
            "segment": "memory",
            "action": "cap_k",
            "from": 7,
            "to": 5,
            "dropped_fact_ids": ["f5", "f6"],
        }
    ]


def test_the_oldest_pair_is_folded_into_the_summary_and_the_last_pair_stays():
    history = pairs(8, 130)
    history[0] = Message("user", "My cat Luna is the pet in the booking for 2026-12-12")
    packed = build(recent_turns=history)
    folds = [a for a in packed.trim_actions if a["action"] == "fold_into_summary"]
    assert folds and packed.prompt_tokens_est <= LIMIT
    kept = packed.messages[1:-1]
    assert kept[-2:] == history[-2:]  # the last pair is whole
    assert len(kept) < len(history) and kept == history[len(history) - len(kept) :]
    summary = packed.messages[0].content.split("SUMMARY:\n", 1)[1]
    assert "Luna" in summary and "2026-12-12" in summary  # the early fact survives the fold


def test_a_long_summary_is_shortened_then_dropped_when_it_still_does_not_fit():
    lines = "\n".join(f"- customer: {text_of(25, f'line{i}x')}" for i in range(12))
    summary = "facts: " + "; ".join(f"fact{i}" for i in range(60)) + "\n" + lines
    assert tok(summary) > 250
    base = dict(rolling_summary=summary, state=state(slots=False))
    packed = build(manager(1200), **base)
    steps = [a["action"] for a in packed.trim_actions if a["segment"] == "summary"]
    assert steps and steps[0] == "resummarise" and packed.prompt_tokens_est <= 1200
    packed = build(manager(780), **base)
    assert [a["action"] for a in packed.trim_actions if a["segment"] == "summary"][-1] == "drop"
    assert "SUMMARY:" not in packed.messages[0].content


def test_tool_schemas_are_shortened_to_short_descriptions_then_names():
    one = build(manager(780))
    assert [a["action"] for a in one.trim_actions] == ["short_descriptions"]
    both = build(manager(700))
    tools = [a for a in both.trim_actions if a["segment"] == "tools"]
    assert [a["action"] for a in tools] == ["short_descriptions", "names_descriptions"]
    assert all(a["tokens_after"] < a["tokens_before"] for a in tools)
    assert "list_pets" in both.messages[0].content and both.prompt_tokens_est <= 700


def test_state_slots_go_but_the_pending_action_stays_whole():
    packed = build(manager(610), state=state(pending=True))
    head = packed.messages[0].content
    assert PENDING in head and "known details" not in head and "last error" not in head
    assert [a["action"] for a in packed.trim_actions if a["segment"] == "state"] == ["drop_slots"]


def test_the_last_pair_is_clipped_only_as_far_as_needed_and_after_the_cheaper_cuts():
    giant = [Message("user", text_of(700, "gu")), Message("assistant", text_of(700, "ga"))]
    packed = build(manager(1300), recent_turns=giant)
    order = [a["action"] for a in packed.trim_actions]
    assert order == ["short_descriptions", "names_descriptions", "drop_slots", "clip_pair"]
    assert 1200 < packed.prompt_tokens_est <= 1300  # not clipped to the floor
    kept = packed.messages[1:-1]
    assert len(kept) == 2 and all(100 < tok(m.content) < 700 for m in kept)
    assert kept[0].content.startswith("gu0") and kept[1].content.endswith(giant[1].content[-5:])


def test_a_long_user_message_keeps_its_start_and_end_with_a_notice():
    long_text = "START " + text_of(600, "mid") + " END-OF-MESSAGE"
    packed = build(manager(1000), user_message=long_text)
    cut = [a for a in packed.trim_actions if a["segment"] == "user"]
    assert [a["action"] for a in cut] == ["head_tail_truncate"] and packed.prompt_tokens_est <= 1000
    user = packed.messages[-1].content
    assert user.startswith("START") and user.endswith("END-OF-MESSAGE") and USER_NOTICE in user
    assert tok(user) <= 400 + tok(USER_NOTICE) + 2
    assert [a["segment"] for a in packed.trim_actions][-1] == "user"  # the last resort


def test_a_user_message_up_to_400_tokens_is_never_cut():
    message = text_of(399, "keep")
    packed = build(manager(1000), user_message=message)
    assert packed.messages[-1].content == message


def test_the_system_text_and_the_pending_action_are_never_cut():
    packed = build(
        manager(1300),
        state=state(pending=True),
        memory_facts=facts(5, 150),
        rolling_summary="facts: a; b\n" + text_of(240, "s"),
        recent_turns=pairs(10, 200),
        scratchpad=[observation(8, 400)],
        user_message=text_of(900, "usr"),
    )
    head = packed.messages[0].content
    assert head.startswith(system()) and PENDING in head and packed.prompt_tokens_est <= 1300


def test_a_prompt_that_cannot_fit_raises_with_the_packed_prompt():
    with pytest.raises(BudgetOverflow) as caught:
        build(system=text_of(2600, "sys"))
    assert caught.value.packed.prompt_tokens_est > LIMIT and caught.value.packed.limit == LIMIT
    with pytest.raises(BudgetOverflow):
        build(manager(560))  # below the minimum of 568 tokens of this input


def test_the_trim_report_is_a_table_row():
    cut = manager(1200)
    packed = cut.build(make_input(memory_facts=facts(5, 200), user_message=text_of(700)))
    row = cut.trim_report(packed)
    assert row["prompt_tokens_est"] == packed.prompt_tokens_est and row["limit"] == 1200
    assert {"memory", "user"} <= set(row["cut_segments"]) and row["segments"]["system"] > 400
    json.dumps(row)  # the record can go into the JSON-lines log


def test_pack_is_another_name_for_build():
    cut = manager(LIMIT)
    inp = make_input()
    assert cut.pack(inp).messages == cut.build(inp).messages


# -- the alternatives ------------------------------------------------------------------------------------------
def early_fact_history():
    history = pairs(10, 80)
    history[0] = Message("user", "My cat Luna has sensitive skin")
    return history


def test_the_window_packer_forgets_everything_older_than_n_pairs():
    packed = build(
        manager(LIMIT, WindowPacker, pairs=3),
        recent_turns=early_fact_history(),
        rolling_summary="facts: Luna",
    )
    text = " ".join(m.content for m in packed.messages)
    assert "Luna" not in text and "SUMMARY:" not in text
    assert len([m for m in packed.messages if m.role == "assistant"]) == 3


def test_the_window_packer_drops_whole_pairs_when_pressed_even_the_last():
    packed = build(manager(1000, WindowPacker, pairs=4), recent_turns=pairs(4, 250))
    assert any(a["action"] == "drop_oldest_pair" for a in packed.trim_actions)
    assert packed.prompt_tokens_est <= 1000


def test_the_summary_only_packer_keeps_early_facts_in_the_summary():
    packed = build(manager(LIMIT, SummaryOnlyPacker), recent_turns=early_fact_history())
    assert [m.role for m in packed.messages] == ["system", "user"]  # no verbatim turns
    assert "Luna" in packed.messages[0].content
    assert packed.trim_actions[0]["action"] == "all_into_summary"


def test_the_priority_packer_keeps_the_early_fact_where_the_window_loses_it():
    history = early_fact_history()
    kept = build(manager(1300), recent_turns=history)
    lost = build(manager(1300, WindowPacker, pairs=10), recent_turns=history)
    assert "Luna" in " ".join(m.content for m in kept.messages)
    assert "Luna" not in " ".join(m.content for m in lost.messages)


def test_make_packer_knows_the_three_names():
    names = [make_packer(n, COUNTER, LIMIT).name for n in ("priority", "window", "summary_only")]
    assert names == ["priority", "window", "summary_only"]
    with pytest.raises(ValueError, match="budget.packer"):
        make_packer("magic", COUNTER, LIMIT)


# -- helpers ----------------------------------------------------------------------------------------------------
def test_clipping_by_tokens_takes_the_start_or_the_end():
    text = text_of(300)
    head, tail = clip_head(text, 50, COUNTER), clip_tail(text, 50, COUNTER)
    assert tok(head) <= 50 and text.startswith(head) and head
    assert tok(tail) <= 50 and text.endswith(tail) and tail
    assert clip_head("short", 50, COUNTER) == "short" and clip_head("x", 0, COUNTER) == ""
    assert head_tail("short text", 30, 10, COUNTER) == "short text"
    shortened = head_tail(text, 30, 10, COUNTER)
    assert USER_NOTICE in shortened and tok(shortened) <= tok(USER_NOTICE) + 42


def test_observations_keep_their_key_fields_when_compressed():
    original = observation(10, 100).content
    smaller = compress_observation(original, 3, 40)
    data = json.loads(smaller.removeprefix("OBSERVATION "))
    assert len(data["data"]["slots"]) == 4 and data["data"]["slots"][-1] == "(+7 more)"
    assert data["tool"] == "check_slots" and len(smaller) < len(original)
    assert compress_observation("plain note " * 100, 3, 40).endswith(" ...")
    assert compress_observation("OBSERVATION not json " * 50, 3, 10).startswith("OBSERVATION ")
    kept = compress_observation('OBSERVATION {"a":1}\nNOTE: hint', 3, 40)
    assert kept.endswith("\nNOTE: hint")


# -- the invariant, on random states ------------------------------------------------------------------------------
def random_input(rng):
    scratch = []
    if rng.random() < 0.7:
        scratch = [
            Message("assistant", '{"action":{"tool":"check_slots"}}'),
            observation(rng.choice([1, 5, 30]), rng.choice([10, 200, 600])),
        ]
    summary = ""
    if rng.random() < 0.6:
        names = "; ".join(f"f{i}" for i in range(rng.randint(1, 40)))
        summary = "facts: " + names + "\n" + text_of(rng.randint(10, 600), "s")
    return make_input(
        state=state(pending=rng.random() < 0.5, slots=rng.random() < 0.8),
        memory_facts=facts(rng.randint(0, 20), rng.choice([10, 60, 250])),
        rolling_summary=summary,
        recent_turns=pairs(rng.randint(0, 30), rng.choice([10, 80, 200, 400])),
        scratchpad=scratch,
        user_message=text_of(rng.choice([5, 60, 399, 400, 600, 3000, 9000]), "usr"),
    )


def test_for_1000_random_states_the_packed_prompt_stays_within_the_target():
    rng = random.Random(2026)
    cut = manager(LIMIT)
    cut_segments = set()
    for _ in range(1000):
        inp = random_input(rng)
        packed = cut.build(inp)  # never raises: the floors add up to 900 tokens
        assert packed.prompt_tokens_est <= LIMIT
        assert packed.prompt_tokens_est == COUNTER.count(packed.messages)
        head = packed.messages[0].content
        assert head.startswith(inp.system)
        if inp.state.pending_action:
            assert PENDING in head
        assert packed.messages[-1 - len(inp.scratchpad)].role == "user"
        for action in packed.trim_actions:
            assert action["segment"] in SEGMENT_BUDGETS and action["action"]
        cut_segments.update(a["segment"] for a in packed.trim_actions)
    assert {"memory", "recent", "summary", "user", "scratchpad", "tools", "state"} <= cut_segments


def test_the_alternatives_also_respect_the_target_on_random_states():
    rng = random.Random(7)
    for cut in (manager(LIMIT, WindowPacker, pairs=4), manager(LIMIT, SummaryOnlyPacker)):
        for _ in range(200):
            assert cut.build(random_input(rng)).prompt_tokens_est <= LIMIT
