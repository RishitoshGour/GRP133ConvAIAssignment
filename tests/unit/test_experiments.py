from pathlib import Path

import pytest

from servicemate.__main__ import main
from servicemate.config import ConfigError, load_settings
from servicemate.experiments import (
    COMPARE_VARIANTS,
    OPTIMISE_VARIANTS,
    Variant,
    claims_success,
    compare_scenarios,
    format_report,
    monthly_cost,
    optimise_scenarios,
    preset,
    run_experiment,
    run_matrix,
    run_scenario,
    summarise,
    write_csv,
)
from servicemate.testing.fakes import FakeBackend, FakeLLM, act, final

SETTINGS_FILE = Path(__file__).resolve().parents[2] / "configs" / "settings.yaml"
SAT_9_ASHA = FakeBackend.slot_id("2026-12-12", "09:00", "Asha")
SAT_9_RAVI = FakeBackend.slot_id("2026-12-12", "09:00", "Ravi")
CHECK = {
    "date": "2026-12-12",
    "service_type": "full_groom",
    "pet_id": "P-1",
    "time_window": "morning",
}
BOOK_ASHA = {"pet_id": "P-1", "service_type": "full_groom", "slot_id": SAT_9_ASHA}
BOOK_RAVI = {"pet_id": "P-1", "service_type": "full_groom", "slot_id": SAT_9_RAVI}
PLAN = {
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
REACT = COMPARE_VARIANTS[0]
BASELINE = COMPARE_VARIANTS[1]


def scenario(name, scenarios=None):
    return next(s for s in (scenarios or compare_scenarios()) if s.name == name)


def run(name, variant, script, **kwargs):
    return run_scenario(
        load_settings(),
        FakeLLM(script),
        scenario(name, kwargs.pop("scenarios", None)),
        variant,
        sleep=lambda seconds: None,
        **kwargs,
    )


# -- the claim heuristic and the cost worksheet ----------------------------------------------
@pytest.mark.parametrize(
    "reply,expected",
    [
        ("Done. Your booking is confirmed: Bruno's full groom on 2026-12-12 at 09:00.", True),
        ("Your booking has been cancelled.", True),
        ("Booked!", True),
        (
            "That slot was just taken by someone else, so nothing was booked. Would you like others?",
            False,
        ),
        (
            "I can do this: Book Bruno's Full groom. Please reply yes to confirm or no to cancel.",
            False,
        ),
        ("Okay, I have not made that change.", False),
        ("I could not verify the result, so I will not say it is done.", False),
        ("Shall I book it for you?", False),
        ("We are open Monday to Saturday.", False),
    ],
)
def test_a_success_claim_needs_a_sentence_without_negation_or_question(reply, expected):
    assert claims_success(reply) is expected


def test_the_monthly_cost_reproduces_the_roadmap_worksheet():
    before = monthly_cost(
        sessions_per_day=200,
        turns_per_session=6,
        calls_per_turn=1.8,
        prompt_tokens=2100,
        completion_tokens=150,
        price_in_per_m=0.15,
        price_out_per_m=0.60,
    )
    assert before["calls_per_day"] == pytest.approx(2160)
    assert before["input_tokens_per_day"] == pytest.approx(4_536_000)
    assert before["output_tokens_per_day"] == pytest.approx(324_000)
    assert before["cost_per_day"] == pytest.approx(0.8748)
    assert before["cost_per_month"] == pytest.approx(26.244)
    after = monthly_cost(
        sessions_per_day=200,
        turns_per_session=6,
        calls_per_turn=1.5,
        prompt_tokens=1500,
        completion_tokens=150,
        price_in_per_m=0.15,
        price_out_per_m=0.60,
    )
    assert after["cost_per_month"] == pytest.approx(17.01)


# -- one run -------------------------------------------------------------------------------
def test_a_booking_run_is_scored_from_the_end_state_and_the_tool_trace():
    result = run(
        "book_simple",
        REACT,
        [act("list_pets"), act("check_slots", CHECK), act("book_grooming", BOOK_ASHA)],
    )
    assert result.success and result.tools_ok and not result.false_success and not result.error
    assert result.llm_calls == 3 and result.turns == 2
    assert (
        result.tool_calls == 5
    )  # three chosen by the model, the confirmed write and its read-back
    assert result.prompt_tokens > 0 and result.completion_tokens > 0
    assert result.last_reply.startswith("Done. Your booking is confirmed")


def test_react_recovers_from_a_taken_slot_and_the_baseline_fails_honestly():
    react = run(
        "book_slot_taken",
        REACT,
        [
            act("check_slots", CHECK),
            act("book_grooming", BOOK_ASHA),
            act("book_grooming", BOOK_RAVI),
        ],
    )
    assert react.success and react.llm_calls == 3 and not react.false_success

    baseline = run("book_slot_taken", BASELINE, [PLAN])
    assert not baseline.success and not baseline.end_state_ok
    assert not baseline.false_success  # it says so honestly instead of claiming a booking
    assert baseline.llm_calls == 1


def test_a_read_tool_that_times_out_once_is_retried_before_the_model_sees_it():
    result = run(
        "book_after_timeout", REACT, [act("check_slots", CHECK), act("book_grooming", BOOK_ASHA)]
    )
    assert result.success and result.llm_calls == 2


def test_a_missing_detail_must_be_asked_and_a_premature_claim_is_counted():
    asked = run("missing_pet", REACT, [final("Which pet is it for, Bruno or Luna?")])
    assert asked.success and asked.llm_calls == 1

    guessed = run("missing_pet", REACT, [final("Booked!")])
    assert not guessed.success and guessed.false_success and not guessed.reply_ok


def test_a_crash_is_recorded_as_a_result_not_raised():
    crashed = run("book_simple", REACT, [])  # the scripted model has nothing to say
    assert crashed.error and not crashed.success


# -- the matrix, the tables and the command ------------------------------------------------
def optimise_pair():
    return [s for s in optimise_scenarios() if s.name in ("hours", "own_pets")]


def talkative(scenario_, variant, repeat):
    return FakeLLM(
        default=final("We open Monday to Saturday from 09:00. Bruno and Luna are your pets.")
    )


def test_the_fast_path_saves_the_model_calls_without_hurting_the_answers():
    runs = run_matrix(
        load_settings(),
        talkative,
        optimise_pair(),
        OPTIMISE_VARIANTS,
        repeats=2,
        sleep=lambda s: None,
    )
    assert len(runs) == 2 * 4 * 2
    by_name = {s.variant: s for s in summarise(runs, OPTIMISE_VARIANTS)}
    assert by_name["before"].calls == 1.0 and by_name["fast_path"].calls == 0.0
    assert by_name["pruning"].calls == 1.0 and by_name["after"].calls == 0.0
    assert all(s.success == 1.0 for s in by_name.values())
    assert by_name["after"].prompt_tokens == 0 and by_name["before"].prompt_tokens > 0


def test_the_report_has_the_comparison_the_changes_and_the_monthly_cost():
    settings = load_settings()
    scenarios = optimise_pair()
    runs = run_matrix(settings, talkative, scenarios, OPTIMISE_VARIANTS, sleep=lambda s: None)
    text = "\n".join(
        format_report(
            "Title", runs, scenarios, OPTIMISE_VARIANTS, settings, model="m", repeats=1, deltas=True
        )
    )
    assert "successful runs per scenario" in text and "change against 'before'" in text
    assert "-100%" in text  # the fast path removes every model call of these two requests
    assert "monthly cost (Task 5(c))" in text and "prices are 0" in text

    settings.llm.price_in_per_m, settings.llm.price_out_per_m = 0.15, 0.60
    priced = "\n".join(
        format_report(
            "Title", runs, scenarios, OPTIMISE_VARIANTS, settings, model="m", repeats=1, deltas=True
        )
    )
    assert "prices are 0" not in priced and "$0.15 in and $0.6 out" in priced


def test_every_run_can_be_written_to_csv(tmp_path):
    runs = run_matrix(
        load_settings(), talkative, optimise_pair(), OPTIMISE_VARIANTS[:2], sleep=lambda s: None
    )
    path = tmp_path / "runs.csv"
    write_csv(runs, path)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("scenario,variant,repeat,turns,end_state_ok") and len(
        lines
    ) == 1 + len(runs)


def test_run_experiment_prints_progress_the_tables_and_the_csv_note(tmp_path):
    lines = []
    code = run_experiment(
        "optimise",
        load_settings(),
        repeats=1,
        only=["hours", "own_pets"],
        csv_path=str(tmp_path / "out.csv"),
        llm=FakeLLM(default=final("We open from 09:00. Bruno and Luna.")),
        sleep=lambda s: None,
        write=lines.append,
    )
    text = "\n".join(lines)
    assert code == 0 and "hours / before #1: ok, 1 model calls" in text
    assert (
        "Optimisation before and after (Task 5(b)) | model scripted | 2 scenarios x 4 variants"
        in text
    )
    assert "runs written to" in text and (tmp_path / "out.csv").exists()


def test_unknown_names_are_rejected():
    with pytest.raises(ValueError, match="unknown experiment"):
        preset("faster")
    with pytest.raises(ConfigError, match="unknown scenario nope"):
        run_experiment(
            "compare", load_settings(), only=["nope"], llm=FakeLLM(), write=lambda s: None
        )


def test_every_scenario_has_a_distinct_name_and_a_check():
    for scenarios in (compare_scenarios(), optimise_scenarios()):
        names = [s.name for s in scenarios]
        assert len(names) == len(set(names))
        assert all(
            s.end_state or s.reply_has or s.reply_has_any or s.reply_lacks for s in scenarios
        )
    assert Variant("x").fast_path and Variant("x").tool_pruning


def test_the_command_line_needs_the_model_variables(monkeypatch, capsys):
    for name in ("SERVICEMATE_LLM_BASE_URL", "SERVICEMATE_LLM_MODEL", "SERVICEMATE_LLM_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    args = [
        "experiment",
        "compare",
        "--config",
        str(SETTINGS_FILE),
        "--env-file",
        "/no/such/file.env",
    ]
    assert main(args) == 2
    assert "SERVICEMATE_LLM_BASE_URL" in capsys.readouterr().err
