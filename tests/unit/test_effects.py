from pathlib import Path

import pytest

from servicemate.__main__ import main
from servicemate.config import load_settings
from servicemate.eval.effects import (
    GENERATION_VARIANTS,
    PROMPT_VARIANTS,
    RECOVERY_CASES,
    RUNG_VARIANTS,
    VERIFY_SCRIPTS,
    VERIFY_VARIANTS,
    recovery_matrix,
    recovery_table,
    scripted_llm_for,
    verify_scenarios,
)
from servicemate.experiments import (
    EXPERIMENTS,
    Variant,
    preset,
    run_experiment,
    run_matrix,
    run_scenario,
    summarise,
)
from servicemate.testing.fakes import FakeLLM, final

ROOT = Path(__file__).resolve().parents[2]


# -- recovery ladder table -----------------------------------------------------------------
def test_every_corrupted_output_needs_exactly_the_rung_that_the_table_claims():
    for row in recovery_matrix():
        assert row["needed"] == row["case"].needs, row["case"].name


def test_each_rung_buys_something_and_the_last_two_cases_stay_unsolved():
    rows = recovery_matrix()
    answered = {r: sum(1 for row in rows if row["cells"][r][0]) for r in (1, 2, 3, 4)}
    assert answered == {1: 5, 2: 10, 3: 11, 4: 11}
    unsolved = [row["case"].name for row in rows if row["needed"] == 5]
    assert unsolved == ["unusable", "model_down"]
    assert len(RECOVERY_CASES) == 13


def test_the_recovery_table_has_a_header_one_row_per_case_and_the_totals():
    lines = recovery_table()
    assert lines[0].split()[:2] == ["case", "what"]
    assert (
        sum(1 for line in lines if line.startswith(("fenced_json", "unusable", "model_down"))) == 3
    )
    assert lines[-1] == "answered with the ladder cut at rung 4: 11 of 13"
    assert "answered with the ladder cut at rung 1: 5 of 13" in lines


# -- verifier experiment -------------------------------------------------------------------
def run_verify(repeats=2):
    settings = load_settings()
    scenarios = verify_scenarios()
    runs = run_matrix(
        settings,
        scripted_llm_for,
        scenarios,
        VERIFY_VARIANTS,
        repeats=repeats,
        sleep=lambda s: None,
    )
    return runs, summarise(runs, VERIFY_VARIANTS)


def test_the_guard_removes_every_false_success_claim_and_does_not_touch_the_honest_runs():
    runs, (without, with_guard) = run_verify()
    assert (without.false_claims, with_guard.false_claims) == (8, 0)  # 4 traps x 2 repeats
    assert without.success < 0.7 and with_guard.success == 1.0
    assert without.runs == with_guard.runs == 14 and without.errors == with_guard.errors == 0
    controls = [r for r in runs if r.scenario in ("book_simple", "cancel", "missing_pet")]
    assert all(r.success and not r.false_success for r in controls)
    # code only: the same calls and tokens in both arms
    assert (without.calls, without.prompt_tokens) == (with_guard.calls, with_guard.prompt_tokens)


def test_every_verifier_scenario_has_a_script_and_the_traps_make_a_claim_in_the_open_arm():
    names = [s.name for s in verify_scenarios()]
    assert sorted(names) == sorted(VERIFY_SCRIPTS)
    runs, _ = run_verify(repeats=1)
    traps = [
        r for r in runs if r.scenario.startswith("claims_") and r.variant == "without_verifier"
    ]
    assert len(traps) == 4 and all(r.false_success for r in traps)


def test_the_experiment_prints_the_table_for_the_offline_verifier_arms():
    lines = []
    code = run_experiment(
        "verify",
        load_settings(),
        repeats=1,
        llm_for=scripted_llm_for,
        sleep=lambda s: None,
        write=lines.append,
    )
    text = "\n".join(lines)
    assert code == 0 and "without_verifier" in text and "with_verifier" in text
    assert "false claims" in text and "successful runs per scenario" in text


# -- variants with settings overrides --------------------------------------------------------
def test_a_variant_can_override_any_setting_for_its_run():
    settings = load_settings()
    scenario = next(s for s in verify_scenarios() if s.name == "missing_pet")
    llm = FakeLLM([final("Which pet is it for, Bruno or Luna?")])
    run = run_scenario(
        settings, llm, scenario, Variant("hot", overrides={"agent": {"temperature": 0.7}})
    )
    assert run.success and llm.calls[0]["temperature"] == 0.7
    assert settings.agent.temperature == 0.0  # the caller's settings are not changed


def test_a_variant_with_a_misspelt_setting_fails_loudly():
    settings = load_settings()
    scenario = next(s for s in verify_scenarios() if s.name == "missing_pet")
    with pytest.raises(Exception, match="unknown setting agent.temperatur"):
        run_scenario(
            settings, FakeLLM([]), scenario, Variant("bad", overrides={"agent": {"temperatur": 1}})
        )


def test_the_presets_name_their_variants_and_point_to_files_that_exist():
    assert [v.name for v in PROMPT_VARIANTS] == [
        "v1_zero_shot",
        "v1_3_examples",
        "v2_zero_shot",
        "v2_3_examples",
    ]
    for variant in PROMPT_VARIANTS:
        persona = variant.overrides.get("prompt", {}).get("persona_file")
        assert persona is None or (ROOT / persona).is_file()
    assert [v.overrides["agent"]["temperature"] for v in GENERATION_VARIANTS] == [0.0, 0.3, 0.7]
    assert [v.overrides["checks"]["recovery_rungs"] for v in RUNG_VARIANTS] == [1, 2, 3, 4]
    for kind in EXPERIMENTS:
        title, scenarios, variants, deltas = preset(kind)
        assert title and scenarios and len(variants) >= 2
        assert len({v.name for v in variants}) == len(variants)
    with pytest.raises(ValueError, match="compare, optimise, verify, prompts, generation, rungs"):
        preset("nonsense")


# -- command line ---------------------------------------------------------------------------
def test_the_recovery_experiment_needs_no_model_and_prints_the_table(capsys):
    assert main(["experiment", "recovery"]) == 0
    out = capsys.readouterr().out
    assert "fenced_json" in out and "answered with the ladder cut at rung 2: 10 of 13" in out


def test_the_offline_verifier_experiment_runs_from_the_command_line(capsys):
    assert main(["experiment", "verify", "--offline", "--repeats", "1"]) == 0
    out = capsys.readouterr().out
    assert (
        "Claim verifier without and with" in out
        and "claims_in_one_word / with_verifier #1: ok" in out
    )


def test_offline_is_refused_for_the_other_experiments(capsys):
    assert main(["experiment", "compare", "--offline"]) == 2
    assert "only for the verify experiment" in capsys.readouterr().err
