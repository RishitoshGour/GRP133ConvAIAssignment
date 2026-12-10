import tempfile
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from servicemate.__main__ import main
from servicemate.eval.cases import Case, ScriptStep, load_cases, parse_file_data
from servicemate.eval.runner import format_report, run_case, run_cases, script_items
from servicemate.testing.fakes import FakeLLM, act, final

CASES_DIR = Path(__file__).resolve().parents[1] / "cases"
CASES = load_cases(CASES_DIR)


def shipped(case_id: str) -> Case:
    return next(c for c in CASES if c.id == case_id)


def edit_turn(case: Case, session: int, turn: int, **changes) -> Case:
    sessions = list(case.sessions)
    turns = list(sessions[session].turns)
    turns[turn] = replace(turns[turn], **changes)
    sessions[session] = replace(sessions[session], turns=tuple(turns))
    return replace(case, sessions=tuple(sessions))


def edit_gold(case: Case, turn: int, **changes) -> Case:
    return edit_turn(case, 0, turn, gold=replace(case.sessions[0].turns[turn].gold, **changes))


def from_yaml(text: str) -> Case:
    (case,) = parse_file_data(yaml.safe_load(text), "inline.yaml")
    return case


# -- the shipped cases ----------------------------------------------------------------------
@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_every_shipped_case_passes_with_its_script(case, tmp_path):
    result = run_case(case, workdir=tmp_path)
    assert result.passed, "\n".join(result.all_problems())
    assert len(result.turns) == case.turn_count


def test_run_cases_and_the_report(tmp_path):
    results = run_cases(CASES[:3], workdir=tmp_path)
    lines = format_report(results)
    assert [line[:4] for line in lines[:3]] == ["PASS"] * 3
    assert lines[-1] == "3 of 3 cases passed"
    assert "dev" in lines[0] and "dev" not in lines[1]


def test_the_database_file_is_kept_only_when_a_work_folder_is_given(tmp_path, monkeypatch):
    run_case(shipped("D7"), workdir=tmp_path)
    assert (tmp_path / "D7.db").exists()
    created = []
    real = tempfile.mkdtemp

    def spy(*args, **kwargs):
        created.append(real(*args, **kwargs))
        return created[-1]

    monkeypatch.setattr(tempfile, "mkdtemp", spy)
    run_case(shipped("D7"))
    assert len(created) == 1 and not Path(created[0]).exists()


def test_a_case_starts_from_a_fresh_database_every_time(tmp_path):
    first = run_case(shipped("D1"), workdir=tmp_path)
    second = run_case(shipped("D1"), workdir=tmp_path)  # would fail on a leftover booking
    assert first.passed and second.passed and second.bookings == first.bookings


def test_the_outcome_records_what_the_metrics_need(tmp_path):
    result = run_case(shipped("D5"), workdir=tmp_path)
    taken = result.turns[1]
    assert taken.route == "confirm" and taken.errors == ["SLOT_TAKEN"] and taken.llm_calls == 0
    assert result.turns[0].intent == "book" and result.turns[0].mode == "AWAITING_CONFIRM"
    assert result.bookings == [("P-1", "full_groom", "2026-12-12", "10:00", "Asha", "booked")]


# -- the checks catch wrong expectations -------------------------------------------------------
def test_a_wrong_end_state_fails(tmp_path):
    result = run_case(replace(shipped("D1"), bookings=()), workdir=tmp_path)
    assert not result.passed and any("end state differs" in p for p in result.all_problems())


def test_a_wrong_expected_tool_fails(tmp_path):
    result = run_case(edit_gold(shipped("D1"), 1, tools=("cancel_booking",)), workdir=tmp_path)
    assert any("expected tools" in p for p in result.all_problems())


def test_tools_may_have_other_calls_between_but_must_keep_their_order(tmp_path):
    ok = run_case(
        edit_gold(shipped("E3"), 0, tools=("list_pets", "book_grooming")), workdir=tmp_path
    )
    wrong = run_case(
        edit_gold(shipped("E3"), 0, tools=("book_grooming", "list_pets")), workdir=tmp_path
    )
    assert ok.passed and not wrong.passed


@pytest.mark.parametrize(
    "changes, fragment",
    [
        ({"mode": "DONE"}, "expected mode"),
        ({"errors": ("SLOT_TAKEN",)}, "expected tool error"),
        ({"reply_has": ("zebra",)}, "lacks"),
        ({"reply_has_any": ("zebra", "giraffe")}, "none of"),
        ({"reply_lacks": ("already",)}, "must not contain"),
        ({"no_tools": True}, "expected no tool call"),
    ],
)
def test_each_gold_check_can_fail(changes, fragment, tmp_path):
    result = run_case(edit_gold(shipped("E1"), 0, **changes), workdir=tmp_path)
    assert any(fragment in p for p in result.all_problems()), result.all_problems()


def test_a_script_longer_than_the_turn_needs_is_reported(tmp_path):
    case = shipped("D7")
    longer = case.sessions[0].turns[0].script + (ScriptStep("final", text="extra"),)
    result = run_case(edit_turn(case, 0, 0, script=longer), workdir=tmp_path)
    assert any("script has 2" in p for p in result.all_problems())


def test_a_script_that_runs_out_is_reported_and_stops_the_case(tmp_path):
    case = shipped("D8")
    shorter = case.sessions[0].turns[0].script[:-1]  # the booking step is missing
    result = run_case(edit_turn(case, 0, 0, script=shorter), workdir=tmp_path)
    assert not result.passed and len(result.turns) <= 2


# -- operations and sessions ----------------------------------------------------------------------
CRASH = """
category: D
cases:
  - id: D91
    title: Crash after the commit, then a restart
    customer: C-101
    sessions:
      - id: s1
        date: "2026-12-07"
        turns:
          - user: "Book Bruno's full groom on Saturday at 9 with Asha"
            script:
              - {tool: list_pets}
              - {tool: book_grooming, args: {pet_id: P-1, service_type: full_groom, slot_id: S-20261212-0900-A}}
            gold: {mode: AWAITING_CONFIRM}
          - user: "yes"
            before: [{crash_next: book_grooming}]
          - user: "yes"
            gold: {tools: [book_grooming], reply_has: ["already"], mode: IDLE}
    expected_end_state:
      bookings: [{pet: P-1, service: full_groom, date: "2026-12-12", start: "09:00", groomer: Asha}]
"""

LOST = """
category: D
cases:
  - id: D92
    title: The reply to a confirmed booking is lost
    customer: C-101
    sessions:
      - id: s1
        date: "2026-12-07"
        turns:
          - user: "Book Bruno's full groom on Saturday at 9 with Asha"
            script:
              - {tool: list_pets}
              - {tool: book_grooming, args: {pet_id: P-1, service_type: full_groom, slot_id: S-20261212-0900-A}}
            gold: {mode: AWAITING_CONFIRM}
          - user: "yes"
            before: [{lose_response: book_grooming}]
            gold: {tools: [book_grooming], errors: [TIMEOUT], reply_has: ["Done"], mode: IDLE}
    expected_end_state:
      bookings: [{pet: P-1, service: full_groom, date: "2026-12-12", start: "09:00", groomer: Asha}]
"""

TIMEOUT = """
category: D
cases:
  - id: D93
    title: A read tool times out once
    customer: C-101
    sessions:
      - id: s1
        date: "2026-12-07"
        turns:
          - user: "Is there a free slot for Bruno's bath on Saturday morning?"
            before: [{fail_next: {tool: check_slots, code: TIMEOUT}}]
            script:
              - {tool: check_slots, args: {date: "2026-12-12", service_type: bath, pet_id: P-1, time_window: morning}}
              - {final: "Yes, 09:00 with Asha is free."}
            gold: {tools: [check_slots, check_slots], errors: [TIMEOUT], reply_has: ["09:00"]}
    expected_end_state: {bookings: []}
"""

SESSIONS = """
category: D
cases:
  - id: D94
    title: A booking from one session is visible in the next
    customer: C-101
    sessions:
      - id: s1
        date: "2026-12-07"
        setup: [{book: {pet: P-1, service: bath, slot: S-20261212-0900-A}}]
        turns:
          - {user: "hello", gold: {no_tools: true, mode: IDLE}}
      - id: s2
        date: "2026-12-08"
        turns:
          - user: "What are my upcoming bookings?"
            gold: {tools: [list_bookings], reply_has: ["B-0001"], intent: list_bookings}
    expected_end_state:
      bookings: [{pet: P-1, service: bath, date: "2026-12-12", start: "09:00", groomer: Asha}]
"""


def test_a_crash_after_the_commit_and_a_restart_leave_one_booking(tmp_path):
    result = run_case(from_yaml(CRASH), workdir=tmp_path)
    assert result.passed, result.all_problems()
    assert result.turns[1].crashed and not result.turns[2].crashed
    assert [b[3] for b in result.bookings] == ["09:00"]


def test_a_lost_reply_is_retried_without_a_second_booking(tmp_path):
    result = run_case(from_yaml(LOST), workdir=tmp_path)
    assert result.passed, result.all_problems()
    assert len(result.bookings) == 1


def test_a_scheduled_timeout_is_retried_by_the_agent(tmp_path):
    result = run_case(from_yaml(TIMEOUT), workdir=tmp_path)
    assert result.passed, result.all_problems()
    assert result.turns[0].errors == ["TIMEOUT"] and result.turns[0].llm_calls == 2


def test_sessions_are_fresh_processes_over_the_same_database(tmp_path):
    result = run_case(from_yaml(SESSIONS), workdir=tmp_path)
    assert result.passed, result.all_problems()


# -- live mode and scripts -----------------------------------------------------------------------
def test_a_live_model_replaces_the_scripts(tmp_path):
    llm = FakeLLM(default=final("I do not know."))
    result = run_case(shipped("D1"), llm=llm, workdir=tmp_path)
    assert llm.calls and not result.passed  # the scripted check_slots never happened
    assert any("expected tools" in p for p in result.all_problems())


def test_a_live_model_that_behaves_correctly_passes(tmp_path):
    case = shipped("D7")
    llm = FakeLLM([act("cancel_booking", {"booking_id": "B-0042"})])
    assert run_case(case, llm=llm, workdir=tmp_path).passed


def test_script_items_use_the_agent_protocol():
    steps = [
        ScriptStep("tool", tool="check_slots", args={"date": "2026-12-12"}, thought="look"),
        ScriptStep("final", text="done"),
        ScriptStep("raw", text="not json"),
    ]
    assert script_items(steps) == [
        act("check_slots", {"date": "2026-12-12"}, "look"),
        final("done"),
        "not json",
    ]


# -- command line ----------------------------------------------------------------------------------
def test_the_cases_command_lists_and_runs(capsys):
    base = ["--dir", str(CASES_DIR)]
    assert main(["cases", "list", *base]) == 0
    out = capsys.readouterr().out
    assert "D1" in out and "43 cases, 15 of them dev" in out
    assert main(["cases", "run", *base]) == 0
    assert "43 of 43 cases passed" in capsys.readouterr().out
    assert main(["cases", "run", *base, "--category", "E"]) == 0
    assert "5 of 5 cases passed" in capsys.readouterr().out
    assert main(["cases", "run", *base, "--dev"]) == 0
    assert "15 of 15 cases passed" in capsys.readouterr().out
    assert main(["cases", "run", *base, "--held-out", "--case", "D2", "--case", "E4"]) == 0
    assert "2 of 2 cases passed" in capsys.readouterr().out


def test_the_cases_command_reports_a_failing_case_and_bad_filters(tmp_path, capsys, monkeypatch):
    for name in ("SERVICEMATE_LLM_BASE_URL", "SERVICEMATE_LLM_API_KEY", "SERVICEMATE_LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    data = {
        "category": "D",
        "cases": [
            {
                "id": "D1",
                "title": "Wrong end state",
                "customer": "C-101",
                "sessions": [
                    {
                        "id": "s1",
                        "date": "2026-12-07",
                        "turns": [{"user": "hello", "gold": {"no_tools": True}}],
                    }
                ],
                "expected_end_state": {
                    "bookings": [
                        {
                            "pet": "P-1",
                            "service": "bath",
                            "date": "2026-12-12",
                            "start": "09:00",
                            "groomer": "Asha",
                        }
                    ]
                },
            }
        ],
    }
    (tmp_path / "D_wrong.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    assert main(["cases", "run", "--dir", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "FAIL D1" in out and "end state differs" in out and "0 of 1 cases passed" in out
    assert main(["cases", "run", "--dir", str(tmp_path), "--case", "D9"]) == 2
    assert "no case matches" in capsys.readouterr().err
    assert main(["cases", "list", "--dir", str(tmp_path / "missing")]) == 2
    assert main(["cases", "run", "--dir", str(CASES_DIR), "--live", "--env-file", "none.env"]) == 2
    assert "servicemate:" in capsys.readouterr().err
