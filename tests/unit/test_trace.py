import json

import pytest

from servicemate.__main__ import main
from servicemate.app.bootstrap import build_offline_app
from servicemate.testing.fakes import FakeBackend, act
from servicemate.trace import Step, lifecycle, pick_turn, read_jsonl, to_markdown

SLOT = FakeBackend.slot_id("2026-12-12", "09:00", "Asha")
CHECK = {
    "date": "2026-12-12",
    "service_type": "full_groom",
    "pet_id": "P-1",
    "time_window": "morning",
}
BOOK = {"pet_id": "P-1", "service_type": "full_groom", "slot_id": SLOT}


def booking_events():
    app = build_offline_app(
        [
            act("list_pets", thought="find Bruno"),
            act("check_slots", CHECK),
            act("book_grooming", BOOK),
        ]
    )
    app.manager.handle_turn("C-101", "S1", "Book Bruno's full groom on Saturday morning")
    app.manager.handle_turn("C-101", "S1", "yes")
    return app.logger.events


def test_the_booking_lifecycle_lists_understand_plan_act_observe_respond_with_tokens():
    events = booking_events()
    rows = lifecycle(events, session_id="S1", turn_id=1)
    assert [r.step for r in rows] == [
        "understand",
        "plan and act",
        "observe",
        "plan and act",
        "observe",
        "plan and act",
        "observe",
        "respond",
        "total",
    ]
    assert rows[0].output.startswith("route agent, intent book")
    assert rows[1].output == "find Bruno | call list_pets({})"
    assert rows[2].output == "list_pets({}) -> ok"
    assert rows[6].output.endswith("-> pending_confirmation")
    assert rows[7].output.startswith("reply: I can do this: Book Bruno's Full groom")

    calls = [e for e in events if e["event_type"] == "llm_call" and e["turn_id"] == 1]
    assert [r.prompt_tokens for r in rows if r.step == "plan and act"] == [
        e["prompt_tokens_api"] for e in calls
    ]
    total = rows[-1]
    assert total.output == "3 model calls"
    assert total.prompt_tokens == sum(e["prompt_tokens_api"] for e in calls)
    assert total.completion_tokens == sum(e["completion_tokens"] for e in calls)


def test_the_confirmation_turn_shows_the_write_and_its_read_back_without_model_calls():
    rows = lifecycle(booking_events(), session_id="S1", turn_id=2)
    steps = [r.step for r in rows]
    assert steps == ["understand", "execute (confirmed)", "verify (read-back)", "respond", "total"]
    assert rows[-1].output == "0 model calls" and rows[-1].prompt_tokens == 0


def test_the_turn_with_the_most_model_calls_is_picked_by_default():
    assert pick_turn(booking_events()) == ("S1", 1)
    assert pick_turn([]) is None
    assert lifecycle(booking_events(), session_id="S1", turn_id=99) == []


def test_the_markdown_table_has_the_columns_of_the_roadmap_and_escapes_pipes():
    rows = lifecycle(booking_events(), session_id="S1", turn_id=1)
    lines = to_markdown(rows)
    assert lines[0] == "| Step | Output | Prompt tokens | Completion tokens |"
    assert lines[-1].startswith("| total | 3 model calls | ")
    assert to_markdown([Step("a", "x|y", None, None)])[2] == "| a | x\\|y |  |  |"


def test_a_json_lines_log_gives_the_same_table(tmp_path):
    events = booking_events()
    path = tmp_path / "run.jsonl"
    path.write_text("\n".join(json.dumps(e) for e in events) + "\n\n", encoding="utf-8")
    assert lifecycle(read_jsonl(path), session_id="S1", turn_id=1) == lifecycle(
        events, session_id="S1", turn_id=1
    )


def test_a_broken_line_names_the_file_and_line(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"event_type": "llm_call"}\nnot json\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"bad.jsonl:2 is not JSON"):
        read_jsonl(path)


def test_the_baseline_plan_and_reply_calls_are_described():
    events = [
        {
            "event_type": "llm_call",
            "session_id": "S",
            "turn_id": 1,
            "purpose": "baseline_plan",
            "prompt_tokens_api": 500,
            "completion_tokens": 40,
            "text": json.dumps(
                {"steps": [{"id": "s1", "tool": "list_pets", "args": {}}], "final": None}
            ),
        },
        {
            "event_type": "llm_call",
            "session_id": "S",
            "turn_id": 1,
            "purpose": "baseline_reply",
            "prompt_tokens_api": 300,
            "completion_tokens": 20,
            "text": json.dumps({"final": "You have Bruno."}),
        },
    ]
    rows = lifecycle(events, session_id="S", turn_id=1)
    assert [(r.step, r.output) for r in rows[:2]] == [
        ("plan", "plan: list_pets"),
        ("respond", "final: You have Bruno."),
    ]
    assert rows[-1].prompt_tokens == 800 and rows[-1].completion_tokens == 60


def test_a_case_filter_separates_cases_that_reuse_the_session_id(tmp_path, capsys):
    one = [{**e, "run_id": "F1/S1"} for e in booking_events()]
    other = [{**e, "run_id": "D2/S1"} for e in booking_events()[:6]]
    path = tmp_path / "many.jsonl"
    path.write_text("\n".join(json.dumps(e) for e in [*other, *one]) + "\n", encoding="utf-8")
    assert (
        main(["trace", "--log", str(path), "--case", "F1", "--session", "S1", "--turn", "1"]) == 0
    )
    out = capsys.readouterr().out
    assert "Lifecycle of case F1, session S1, turn 1" in out and "| total | 3 model calls |" in out
    assert main(["trace", "--log", str(path), "--case", "D9"]) == 1  # a case that is not in the log
    assert "no events for session ''" in capsys.readouterr().err


def test_the_command_line_prints_the_table_or_explains_the_problem(tmp_path, capsys):
    path = tmp_path / "run.jsonl"
    path.write_text("\n".join(json.dumps(e) for e in booking_events()) + "\n", encoding="utf-8")
    assert main(["trace", "--log", str(path)]) == 0
    out = capsys.readouterr().out
    assert "Lifecycle of session S1, turn 1" in out and "| total | 3 model calls |" in out

    assert main(["trace", "--log", str(path), "--turn", "7"]) == 1
    assert "no events for session 'S1' turn 7" in capsys.readouterr().err
    assert main(["trace", "--log", str(tmp_path / "missing.jsonl")]) == 2
    assert "missing.jsonl" in capsys.readouterr().err
