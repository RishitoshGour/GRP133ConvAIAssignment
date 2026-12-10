import pytest

from servicemate.app.bootstrap import build_offline_app
from servicemate.config import ConfigError, load_settings
from servicemate.testing.fakes import final

CUSTOMER, SESSION = "C-101", "S1"


def app_with(script=(), **switches):
    settings = load_settings()
    for name, value in switches.items():
        setattr(settings.optimisations, name, value)
    return build_offline_app(script, settings=settings)


def say(app, text):
    return app.manager.handle_turn(CUSTOMER, SESSION, text)


def test_both_optimisations_are_on_by_default():
    settings = load_settings()
    assert settings.optimisations.fast_path and settings.optimisations.tool_pruning


def test_a_misspelt_switch_is_rejected(tmp_path):
    path = tmp_path / "settings.yaml"
    path.write_text("optimisations:\n  fast_pth: false\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="unknown setting optimisations.fast_pth"):
        load_settings(path)


def test_with_the_fast_path_hours_need_no_model_call():
    result = say(app_with(), "What are your opening hours?")
    assert result.route == "workflow" and result.llm_calls == 0


@pytest.mark.parametrize(
    "text",
    [
        "What are your opening hours?",
        "How much is a full groom for a medium dog?",
        "Which pets do I have?",
        "My dog has a rash. Which cream should I use?",
        "Is there a slot on Saturday morning for Bruno's bath?",
    ],
)
def test_without_the_fast_path_the_agent_answers_what_code_answered(text):
    app = app_with([final("Answer from the agent.")], fast_path=False)
    result = say(app, text)
    assert result.route == "agent" and result.llm_calls == 1
    assert result.reply == "Answer from the agent." and app.tools.calls == []


def test_without_the_fast_path_memory_and_confirmation_stay_in_code():
    app = app_with(fast_path=False)  # an empty script: any model call would raise
    app.memory.seed(CUSTOMER, "preferred_groomer", "Asha")
    assert "Preferred groomer: Asha" in say(app, "What do you remember about me?").reply
    assert "nothing waiting" in say(app, "yes").reply
    assert "forgotten" in say(app, "Forget my groomer preference").reply
    assert app.memory.list_all(CUSTOMER) == [] and app.llm.calls == []


def test_tool_pruning_decides_which_tools_the_agent_is_shown():
    pruned = app_with([final("ok")])
    say(pruned, "Cancel my Friday booking")
    shown = pruned.llm.calls[0]["messages"][0].content
    assert "cancel_booking" in shown and "book_grooming" not in shown

    everything = app_with([final("ok")], tool_pruning=False)
    say(everything, "Cancel my Friday booking")
    shown_all = everything.llm.calls[0]["messages"][0].content
    for tool in ("book_grooming", "cancel_booking", "reschedule_booking", "lookup_services"):
        assert tool in shown_all
    assert len(shown_all) > len(shown)
