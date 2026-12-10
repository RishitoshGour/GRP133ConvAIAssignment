import json

import pytest

from servicemate.agent.decision import extract_json_object, parse_decision


def test_a_python_style_dict_is_read_as_a_repaired_object():
    text = "{'thought': 'ok', 'final': 'Hello', 'slots': {'date': '2026-12-12'}, 'missing': None}"
    obj, repaired = extract_json_object(text)
    assert repaired and obj["final"] == "Hello" and obj["missing"] is None
    outcome = parse_decision(text)
    assert outcome.decision is not None and outcome.decision.final == "Hello" and outcome.repaired


def test_python_booleans_and_trailing_commas_are_repaired_together():
    obj, repaired = extract_json_object("{'a': True, 'b': [1, 2,], }")
    assert repaired and obj == {"a": True, "b": [1, 2]}


def test_smart_quotes_around_keys_and_values_are_straightened():
    text = "{\u201cthought\u201d: \u201cok\u201d, \u201cfinal\u201d: \u201cHi there\u201d,}"
    outcome = parse_decision(text)
    assert (
        outcome.decision is not None and outcome.decision.final == "Hi there" and outcome.repaired
    )


def test_fences_prose_and_a_python_dict_in_one_reply():
    text = "Sure! Here you go:\n```python\n{'thought': 'x', 'final': 'Done'}\n```\nAnything else?"
    outcome = parse_decision(text)
    assert outcome.decision is not None and outcome.decision.final == "Done"


def test_valid_json_is_not_marked_as_repaired():
    obj, repaired = extract_json_object(json.dumps({"final": "x"}))
    assert obj == {"final": "x"} and repaired is False


@pytest.mark.parametrize(
    "text",
    [
        "I would like to help you",
        "{'final': 'unterminated",
        "{'final': __import__('os').getcwd()}",  # a call is not a literal: never evaluated
        "[1, 2, 3]",
        "{'final': 1 + 2}",
        "",
    ],
)
def test_text_that_cannot_be_repaired_is_refused_and_nothing_is_evaluated(text):
    obj, repaired = extract_json_object(text)
    assert obj is None and repaired is False


def test_a_huge_python_style_text_is_not_handed_to_the_literal_parser():
    text = "{'final': '" + "x" * 30000 + "'}"
    assert extract_json_object(text) == (None, False)


def test_the_stated_intent_is_read_and_must_be_text():
    ok = parse_decision('{"thought": "t", "final": "Hi", "intent": " book "}')
    assert ok.decision is not None and ok.decision.intent == "book"
    assert parse_decision('{"final": "Hi"}').decision.intent == ""
    bad = parse_decision('{"final": "Hi", "intent": 5}')
    assert bad.decision is None and '"intent" must be text' in bad.errors[0]
