from pathlib import Path

from servicemate.app.bootstrap import build_offline_app
from servicemate.config import load_settings
from servicemate.testing.fakes import act, final

ROOT = Path(__file__).resolve().parents[2]


def first_system_prompt(app):
    return app.llm.calls[0]["messages"][0].content


def test_the_understanding_of_an_agent_turn_comes_from_the_first_step_of_the_model():
    script = [
        act(
            "list_pets",
            {},
            intent="book",
            slots={"pet_name": "bruno", "service_type": "Full groom", "colour": "red"},
            missing=["date", "time_window"],
        ),
        final("Which day, and morning or afternoon?", intent="cancel"),
    ]
    app = build_offline_app(script)
    result = app.manager.handle_turn("C-101", "s1", "Book Bruno for a full groom")
    understood = result.understanding
    assert understood.intent == "book"  # the first stated intent counts
    assert understood.entities == {"pet_name": "Bruno", "service_type": "full_groom"}
    assert understood.missing == ("date", "time_window")
    end = app.logger.of_type("turn_end")[0]
    assert end["understood_intent"] == "book" and end["entity_keys"] == ["pet_name", "service_type"]
    assert end["missing"] == ["date", "time_window"]
    assert "Bruno" not in str(end)  # the log gets the names of the entities, not their values


def test_an_agent_turn_without_a_stated_intent_falls_back_to_the_router_family():
    app = build_offline_app([final("Which pet and which day?")])
    result = app.manager.handle_turn("C-101", "s1", "I want to cancel my appointment")
    assert result.understanding.intent == "cancel" and result.understanding.entities == {}


def test_turns_that_the_router_handles_report_the_router_intent():
    app = build_offline_app([])
    price = app.manager.handle_turn("C-101", "s1", "How much is a bath?")
    assert price.route == "workflow" and price.understanding.intent == "price_or_hours"
    refusal = app.manager.handle_turn("C-101", "s1", "Which cream for my dog's rash?")
    assert refusal.route == "refuse" and refusal.understanding.intent == "out_of_scope"
    assert refusal.understanding.entities == {} and refusal.understanding.missing == ()


def test_the_prompt_file_and_the_number_of_examples_come_from_the_settings():
    plain = build_offline_app([final("Hello")])
    plain.manager.handle_turn("C-101", "s1", "I wonder about the bath for Bruno")
    text = first_system_prompt(plain)
    assert "Rules:" in text and "EXAMPLES" not in text  # v1, zero-shot

    settings = load_settings()
    settings.prompt.persona_file = str(ROOT / "prompts" / "system_v2.txt")
    settings.prompt.fewshot_file = str(ROOT / "prompts" / "fewshot.json")
    settings.prompt.fewshot = 3
    tuned = build_offline_app([final("Hello")], settings=settings)
    tuned.manager.handle_turn("C-101", "s1", "I wonder about the bath for Bruno")
    text = first_system_prompt(tuned)
    assert "How to work:" in text and text.count("Example (today is") == 3


def test_validators_are_on_by_default_and_a_setting_switches_them_off():
    bad_then_good = [
        final("A bath costs INR 123."),
        final("A bath costs INR 700 for a medium dog."),
    ]
    checked = build_offline_app(bad_then_good)
    reply = checked.manager.handle_turn("C-101", "s1", "I wonder about the bath for Bruno").reply
    assert "INR 700" in reply and len(checked.llm.calls) == 2

    settings = load_settings()
    settings.checks.validators = False
    loose = build_offline_app(bad_then_good, settings=settings)
    reply = loose.manager.handle_turn("C-101", "s1", "I wonder about the bath for Bruno").reply
    assert "INR 123" in reply and len(loose.llm.calls) == 1


def test_the_recovery_rungs_come_from_the_settings():
    settings = load_settings()
    settings.checks.recovery_rungs = 1
    app = build_offline_app(["not json", "not json"], settings=settings)
    app.manager.handle_turn("C-101", "s1", "I wonder about the bath for Bruno")
    assert len(app.llm.calls) == 1
    rungs = [(e["rung"], e["outcome"]) for e in app.logger.of_type("recovery")]
    assert rungs == [(2, "skipped"), (3, "skipped"), (4, "safe_reply")]
    assert load_settings().checks.recovery_rungs == 4
