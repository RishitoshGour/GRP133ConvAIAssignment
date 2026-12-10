import json
from pathlib import Path

import pytest

from servicemate.agent.decision import parse_decision
from servicemate.agent.protocol import (
    DEFAULT_PERSONA,
    REACT_PROTOCOL,
    build_system_text,
    load_fewshot,
    load_persona,
)
from servicemate.agent.schema import (
    ENTITY_KEYS,
    INTENTS,
    TurnUnderstanding,
    normalise_entities,
    understanding_errors,
)
from servicemate.config import load_settings
from servicemate.llm.tokens import HeuristicCounter

ROOT = Path(__file__).resolve().parents[2]
PROMPTS = ROOT / "prompts"


def test_prompt_v1_file_is_the_built_in_persona():
    assert (PROMPTS / "system_v1.txt").read_text(
        encoding="ascii"
    ).strip() == DEFAULT_PERSONA.strip()
    assert load_persona(PROMPTS / "system_v1.txt").strip() == DEFAULT_PERSONA.strip()


def test_prompt_v2_is_a_different_longer_text_with_numbered_rules():
    v1 = load_persona(PROMPTS / "system_v1.txt")
    v2 = load_persona(PROMPTS / "system_v2.txt")
    assert v2 != v1 and len(v2) > len(v1)
    assert all(f"{n}. " in v2 for n in range(1, 9))
    for needle in ("tool result of this turn", "INR", "at most three sentences", "next Saturday"):
        assert needle.lower() in v2.lower()
    v2.encode("ascii")  # plain ASCII


def test_the_prompt_files_are_found_by_the_settings_and_a_missing_file_falls_back():
    settings = load_settings(ROOT / "configs" / "settings.yaml")
    assert settings.prompt.persona_file == "" and settings.prompt.fewshot == 0
    assert (ROOT / settings.prompt.fewshot_file).is_file()
    assert load_persona(PROMPTS / "nope.txt") == DEFAULT_PERSONA
    assert load_persona(None) == DEFAULT_PERSONA


def test_zero_shot_adds_nothing_and_k_examples_are_the_first_k():
    assert load_fewshot(PROMPTS / "fewshot.json", 0) == ""
    assert load_fewshot(None, 3) == ""
    assert load_fewshot(PROMPTS / "missing.json", 3) == ""
    (PROMPTS / "fewshot.json").read_text()
    two = load_fewshot(PROMPTS / "fewshot.json", 2)
    three = load_fewshot(PROMPTS / "fewshot.json", 3)
    assert two.startswith("EXAMPLES") and two.count("Example (today is") == 2
    assert three.count("Example (today is") == 3 and three.startswith(two)
    assert load_fewshot(PROMPTS / "fewshot.json", 99).count("Example (today is") == 6


def test_a_broken_few_shot_file_means_zero_shot(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("not json")
    assert load_fewshot(bad, 3) == ""
    bad.write_text('["a list"]')
    assert load_fewshot(bad, 3) == ""


def test_the_system_text_puts_persona_protocol_and_examples_in_this_order():
    text = build_system_text("PERSONA", "PROTOCOL", "EXAMPLES here")
    assert text == "PERSONA\n\nPROTOCOL\n\nEXAMPLES here"
    assert build_system_text("PERSONA ", " PROTOCOL") == "PERSONA\n\nPROTOCOL"


def test_every_few_shot_reply_is_a_valid_step_with_a_valid_understanding():
    data = json.loads((PROMPTS / "fewshot.json").read_text())
    for example in data["examples"]:
        reply = example["reply"]
        outcome = parse_decision(json.dumps(reply))
        assert outcome.decision is not None, (example["id"], outcome.errors)
        decision = outcome.decision
        understood = TurnUnderstanding(
            decision.intent, normalise_entities(decision.slots), tuple(decision.missing or ())
        )
        assert understanding_errors(understood) == [], example["id"]
        assert decision.intent in INTENTS
        assert set(decision.slots) <= set(ENTITY_KEYS), example["id"]


def test_the_examples_do_not_use_the_dates_or_names_of_the_test_cases():
    text = (PROMPTS / "fewshot.json").read_text()
    for leaked in ("2026-12", "Bruno", "Luna", "Max", "Coco", "C-101", "C-102"):
        assert leaked not in text


def test_examples_cost_few_tokens_and_the_protocol_names_the_new_keys():
    counter = HeuristicCounter()
    three = counter.count(load_fewshot(PROMPTS / "fewshot.json", 3))
    six = counter.count(load_fewshot(PROMPTS / "fewshot.json", 6))
    assert 100 < three < 350 and three < six < 700
    for word in ('"intent"', '"slots"', '"missing"', '"memory"', "time_window", "pet_name"):
        assert word in REACT_PROTOCOL


@pytest.mark.parametrize("count", [0, 3, 6])
def test_the_prompt_variants_keep_the_system_text_small_enough_for_the_budget(count):
    persona = load_persona(PROMPTS / "system_v2.txt")
    text = build_system_text(persona, REACT_PROTOCOL, load_fewshot(PROMPTS / "fewshot.json", count))
    assert HeuristicCounter().count(text) < 1400  # leaves room for state, memory and the turn
