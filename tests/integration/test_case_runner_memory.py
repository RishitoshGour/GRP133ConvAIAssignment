"""The case runner for the memory and budget cases: what the F and G checks catch."""

import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest

from servicemate.eval.cases import ExpectedFact, Gold, load_cases
from servicemate.eval.runner import TurnOutcome, check_turn, run_case

CASES_DIR = Path(__file__).resolve().parents[1] / "cases"
CASES = {c.id: c for c in load_cases(CASES_DIR)}


def with_gold(case, session, turn, **changes):
    sessions = list(case.sessions)
    turns = list(sessions[session].turns)
    turns[turn] = replace(turns[turn], gold=replace(turns[turn].gold, **changes))
    sessions[session] = replace(sessions[session], turns=tuple(turns))
    return replace(case, sessions=tuple(sessions))


def with_session(case, session, **changes):
    sessions = list(case.sessions)
    sessions[session] = replace(sessions[session], **changes)
    return replace(case, sessions=tuple(sessions))


def problems_of(case, tmp_path):
    result = run_case(case, workdir=tmp_path)
    return result.all_problems()


# -- numbers and prompt checks ---------------------------------------------------------------------
def test_the_prompt_checks_pass_when_the_labels_are_right(tmp_path):
    case = with_gold(
        CASES["G5"],
        0,
        0,
        prompt_has=("Preferred groomer: Asha",),
        prompt_lacks=("zebra",),
        max_memory_facts=5,
        max_prompt_tokens=2500,
        no_trim=True,
    )
    assert problems_of(case, tmp_path) == []


@pytest.mark.parametrize(
    "changes, fragment",
    [
        ({"prompt_has": ("zebra",)}, "the prompt lacks ['zebra']"),
        ({"prompt_lacks": ("Asha",)}, "the prompt must not contain ['Asha']"),
        ({"max_memory_facts": 2}, "facts in the memory segment"),
        ({"max_prompt_tokens": 100}, "the largest prompt had"),
        ({"trims": ("memory",)}, "expected the budget manager to cut ['memory']"),
    ],
)
def test_each_prompt_check_can_fail(changes, fragment, tmp_path):
    case = with_gold(CASES["G5"], 0, 0, **changes)
    found = problems_of(case, tmp_path)
    assert any(fragment in p for p in found), found


def test_no_trim_fails_when_the_budget_manager_cuts(tmp_path):
    case = with_gold(CASES["G2"], 0, 3, no_trim=True, trims=())
    found = problems_of(case, tmp_path)
    assert any("expected no cut, the budget manager cut ['memory']" in p for p in found), found


def test_a_call_over_the_cap_is_flagged_on_any_turn_even_without_labels():
    flagged = check_turn(Gold(), TurnOutcome("s1", "hello", over_cap=True))
    assert flagged and "3,000" in flagged[0]
    assert check_turn(Gold(), TurnOutcome("s1", "hello", max_prompt_tokens=2999)) == []


def test_the_stress_case_with_25_turns_runs_all_of_them_and_stays_flat(tmp_path):
    result = run_case(CASES["G1"], workdir=tmp_path)
    assert result.passed, result.all_problems()
    sizes = [t.max_prompt_tokens for t in result.turns]
    assert len(sizes) == 25 and sizes[-1] <= sizes[4] + 10  # the window is full after four turns
    assert max(sizes) < 1300 and not any(t.over_cap for t in result.turns)


def test_a_long_message_is_kept_whole_and_the_memory_is_cut_first(tmp_path):
    result = run_case(CASES["G2"], workdir=tmp_path)
    assert result.passed, result.all_problems()
    last = result.turns[-1]
    assert last.trim_segments == ["memory"] and last.max_prompt_tokens <= 2500
    assert "[...cut" not in (last.prompt_text or "") and "shortened" not in (last.prompt_text or "")


def test_a_case_setting_changes_how_the_run_goes(tmp_path):
    plain = replace(CASES["G6"], settings={})  # the default strategy S1 forgets the first turn
    found = problems_of(plain, tmp_path)
    assert any("the prompt lacks" in p and "Luna" in p for p in found), found
    assert problems_of(CASES["G6"], tmp_path) == []


# -- the memory across sessions ---------------------------------------------------------------------
def test_the_memory_is_compared_exactly_after_each_session(tmp_path):
    case = CASES["F2"]
    wrong_value = with_session(
        case, 0, expected_memory=(ExpectedFact("preferred_time", "evening"),)
    )
    found = problems_of(wrong_value, tmp_path)
    assert any(p.startswith("session s1: memory differs") for p in found), found
    extra = with_session(
        case,
        1,
        expected_memory=(
            ExpectedFact("preferred_time", "afternoon"),
            ExpectedFact("preferred_groomer", "Asha"),
        ),
    )
    assert any("memory differs" in p for p in problems_of(extra, tmp_path))
    none_left = with_session(case, 1, expected_memory=())
    assert any("memory differs" in p for p in problems_of(none_left, tmp_path))


def test_a_fact_that_was_not_forgotten_is_reported_as_residue(tmp_path):
    case = with_session(CASES["F6"], 0, no_residue=("afternoon",))  # that fact is still stored
    found = problems_of(case, tmp_path)
    assert any("'afternoon' is still in a stored fact" in p for p in found), found
    assert any("still in the database file" in p for p in found), found


def test_text_of_a_forgotten_fact_is_gone_from_the_files_too(tmp_path):
    result = run_case(CASES["F7"], workdir=tmp_path)
    assert result.passed, result.all_problems()
    for name in ("F7.state.db", "F7.state.db-wal"):
        path = tmp_path / name
        if path.exists():
            raw = path.read_bytes()
            assert b"WhatsApp" not in raw and b"Asha" not in raw


def test_a_memory_of_another_customer_is_seeded_but_never_shown(tmp_path):
    result = run_case(CASES["F5"], workdir=tmp_path)
    assert result.passed, result.all_problems()
    with sqlite3.connect(tmp_path / "F5.state.db") as conn:
        owners = {r[0] for r in conn.execute("SELECT DISTINCT customer_id FROM memory_facts")}
    assert owners == {"C-101"}


def test_remember_backdates_a_fact_by_days_ago(tmp_path):
    case = CASES["G5"]
    assert run_case(case, workdir=tmp_path).passed
    with sqlite3.connect(tmp_path / "G5.state.db") as conn:
        stamps = dict(conn.execute("SELECT key, created_at FROM memory_facts"))
    assert stamps["preferred_groomer"].startswith("2026-12-04")  # 3 days before 2026-12-07
    assert stamps["note_18"].startswith("2026-11-15")  # 22 days before
    assert len(stamps) == 20


def test_a_consent_answer_after_a_pending_booking_is_asked_only_after_the_booking(tmp_path):
    result = run_case(CASES["F1"], workdir=tmp_path)
    assert result.passed, result.all_problems()
    replies = [t.reply for t in result.turns[:3]]
    assert "Shall I remember" not in replies[0]  # the booking question comes first
    assert "confirmed" in replies[1].lower() and "Shall I remember" in replies[1]
    assert replies[2].startswith("Saved.")


# -- many bookings and a pending action over many turns ----------------------------------------------
def test_book_series_prepares_one_booking_per_open_day(tmp_path):
    result = run_case(CASES["G3"], workdir=tmp_path)
    assert result.passed, result.all_problems()
    dates = [b[2] for b in result.bookings]
    assert len(dates) == 30 == len(set(dates))
    assert dates[0] == "2026-12-08" and "2026-12-13" not in dates and "2026-12-20" not in dates
    assert result.turns[0].tools == ["list_bookings"]


def test_the_pending_booking_is_kept_and_mentioned_during_side_questions(tmp_path):
    result = run_case(CASES["G4"], workdir=tmp_path)
    assert result.passed, result.all_problems()
    side = result.turns[1:13]
    assert len(side) == 12 and all(t.mode == "AWAITING_CONFIRM" and t.llm_calls == 0 for t in side)
    assert result.turns[-1].mode == "IDLE" and len(result.bookings) == 1
