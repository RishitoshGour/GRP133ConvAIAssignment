import json

from servicemate.agent.decision import extract_json_object, parse_decision, parse_plan


def test_valid_action_and_final_parse_without_repair():
    action = parse_decision('{"thought": "t", "action": {"tool": "list_pets", "args": {}}}')
    assert action.decision.action.tool == "list_pets" and action.decision.final is None
    assert action.repaired is False and action.errors == []
    final = parse_decision('{"thought": "t", "final": "Hello"}')
    assert final.decision.final == "Hello" and final.decision.action is None


def test_deterministic_repair_handles_fences_prose_and_trailing_commas():
    fenced = '```json\n{"final": "Hi",}\n```'
    outcome = parse_decision(fenced)
    assert outcome.decision.final == "Hi" and outcome.repaired is True
    prose = 'Sure, here you go: {"action": {"tool": "list_pets"}} hope that helps'
    outcome = parse_decision(prose)
    assert outcome.decision.action.tool == "list_pets" and outcome.decision.action.args == {}
    assert outcome.repaired is True


def test_name_and_arguments_aliases_are_accepted():
    outcome = parse_decision(
        '{"action": {"name": "check_slots", "arguments": {"date": "2026-12-12"}}}'
    )
    assert outcome.decision.action.tool == "check_slots"
    assert outcome.decision.action.args == {"date": "2026-12-12"}


def test_errors_name_the_problem():
    assert "not a JSON object" in parse_decision("just words").errors[0]
    assert parse_decision("[1, 2]").decision is None
    both = parse_decision('{"action": {"tool": "x"}, "final": "y"}')
    assert both.decision is None and any("not both" in e for e in both.errors)
    neither = parse_decision('{"thought": "hmm"}')
    assert neither.decision is None and any("required" in e for e in neither.errors)
    bad_args = parse_decision('{"action": {"tool": "x", "args": [1]}}')
    assert bad_args.decision is None and any("args" in e for e in bad_args.errors)
    bad_tool = parse_decision('{"action": {"args": {}}}')
    assert bad_tool.decision is None and any("tool" in e for e in bad_tool.errors)
    bad_final = parse_decision('{"final": 42}')
    assert bad_final.decision is None


def test_optional_keys_are_read_and_validated():
    text = json.dumps(
        {
            "final": "Which day?",
            "slots": {"pet_id": "P-1"},
            "missing": ["date"],
            "memory": {"key": "preferred_time", "value": "afternoon", "pet_id": ""},
        }
    )
    decision = parse_decision(text).decision
    assert decision.slots == {"pet_id": "P-1"} and decision.missing == ["date"]
    assert decision.memory == {
        "key": "preferred_time",
        "value": "afternoon",
        "kind": "semantic",
        "pet_id": None,
    }
    assert parse_decision('{"final": "x", "slots": "no"}').decision is None
    assert parse_decision('{"final": "x", "missing": [1]}').decision is None
    assert parse_decision('{"final": "x", "memory": {"key": "only"}}').decision is None


def test_signature_ignores_argument_order():
    a = parse_decision('{"action": {"tool": "t", "args": {"a": 1, "b": 2}}}').decision.action
    b = parse_decision('{"action": {"tool": "t", "args": {"b": 2, "a": 1}}}').decision.action
    assert a.signature == b.signature


def test_extract_json_object_returns_none_for_non_objects():
    assert extract_json_object("no braces here") == (None, False)
    assert extract_json_object('{"a": 1}') == ({"a": 1}, False)


def test_plan_parsing():
    text = json.dumps(
        {
            "steps": [
                {"id": "s1", "tool": "check_slots", "args": {"date": "2026-12-12"}},
                {"tool": "book_grooming", "args": {"slot_id": "$s1.slots.0.slot_id"}},
            ],
            "final": None,
        }
    )
    plan = parse_plan(text).plan
    assert [s.id for s in plan.steps] == ["s1", "s2"]
    assert plan.steps[1].args == {"slot_id": "$s1.slots.0.slot_id"}
    direct = parse_plan('{"steps": [], "final": "We open at nine."}').plan
    assert direct.steps == [] and direct.final == "We open at nine."
    assert parse_plan('{"steps": []}').plan is None
    assert parse_plan('{"steps": "x"}').plan is None
    assert parse_plan("nonsense").plan is None
