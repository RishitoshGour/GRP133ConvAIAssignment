from pathlib import Path

import pytest
import yaml

from servicemate.eval.cases import (
    TOOL_NAMES,
    CaseError,
    Gold,
    load_cases,
    load_file,
    parse_file_data,
)

CASES_DIR = Path(__file__).resolve().parents[1] / "cases"


def valid_case(**over):
    case = {
        "id": "D1",
        "title": "A case",
        "customer": "C-101",
        "sessions": [{"id": "s1", "date": "2026-12-07", "turns": [{"user": "hello"}]}],
        "expected_end_state": {"bookings": []},
    }
    case.update(over)
    return case


def file_with(case=None, category="D", **top):
    data = {"category": category, "cases": [case or valid_case()]}
    data.update(top)
    return data


def with_turn(**turn):
    return valid_case(
        sessions=[{"id": "s1", "date": "2026-12-07", "turns": [{"user": "hello", **turn}]}]
    )


# -- the shipped files -------------------------------------------------------------------------
def test_the_shipped_cases_have_the_planned_counts():
    cases = load_cases(CASES_DIR)
    by_category = {c: [x for x in cases if x.category == c] for c in "ABCDEFG"}
    assert [len(by_category[c]) for c in "ABCDEFG"] == [6, 5, 5, 8, 5, 8, 6]
    assert [sum(x.dev for x in by_category[c]) for c in "ABCDEFG"] == [2, 2, 2, 3, 2, 2, 2]
    assert len(cases) == 43 and sum(x.dev for x in cases) == 15  # the roadmap: 15 dev, 28 held out
    assert [x.id for x in cases] == [
        f"{c}{i}" for c, n in zip("ABCDEFG", [6, 5, 5, 8, 5, 8, 6]) for i in range(1, n + 1)
    ]


def test_every_turn_has_gold_labels_and_every_case_an_end_state():
    for case in load_cases(CASES_DIR):
        for session in case.sessions:
            for turn in session.turns:
                assert turn.gold != Gold(), f"{case.id}: '{turn.user}' has no gold labels"
                assert turn.gold.intent, f"{case.id}: '{turn.user}' has no gold intent"


def test_the_cases_cover_every_tool_and_the_rule_error_codes():
    tools, errors = set(), set()
    for case in load_cases(CASES_DIR):
        for session in case.sessions:
            for turn in session.turns:
                tools.update(s.tool for s in turn.script if s.kind == "tool")
                tools.update(turn.gold.tools)
                errors.update(turn.gold.errors)
    assert tools == TOOL_NAMES
    assert {
        "SLOT_TAKEN",
        "BOOKING_NOT_FOUND",
        "PAST_DATE",
        "CLOSED_DAY",
        "ONE_BOOKING_PER_PET_DAY",
        "DURATION_MISMATCH",
        "VACCINATION_REQUIRED",
    } <= errors


def test_the_rule_cases_end_without_new_bookings():
    for case in load_cases(CASES_DIR, category="E"):
        assert all(b.status == "booked" for b in case.bookings)
        assert len(case.bookings) <= 1  # at most the booking that the setup made


def test_filters_pick_category_and_dev_subset():
    assert len(load_cases(CASES_DIR, category="E")) == 5
    assert [c.id for c in load_cases(CASES_DIR, category="D", dev=True)] == ["D1", "D5", "D7"]
    assert len(load_cases(CASES_DIR, dev=False)) == 28


# -- validation ----------------------------------------------------------------------------
@pytest.mark.parametrize(
    "data, message",
    [
        (file_with(category="Z"), "category"),
        (file_with(valid_case(id="E1")), "must be D"),
        (file_with(valid_case(id="D")), "must be D"),
        (file_with(valid_case(customer="101")), "C-101"),
        (file_with(valid_case(dev="yes")), "true or false"),
        (file_with(valid_case(nope=1)), "unknown key"),
        (file_with(valid_case(sessions=[])), "non-empty"),
        (
            file_with(
                valid_case(sessions=[{"id": "s1", "date": "07-12-2026", "turns": [{"user": "x"}]}])
            ),
            "YYYY-MM-DD",
        ),
        (
            file_with(valid_case(sessions=[{"id": "s1", "date": "2026-12-07", "turns": []}])),
            "non-empty",
        ),
        (file_with(with_turn(gold={"intent": "dance"})), "intent"),
        (file_with(with_turn(gold={"entities": {"colour": "red"}})), "entities"),
        (file_with(with_turn(gold={"tools": ["fly"]})), "unknown value"),
        (file_with(with_turn(gold={"errors": ["OOPS"]})), "unknown value"),
        (file_with(with_turn(gold={"mode": "SLEEPING"})), "mode"),
        (file_with(with_turn(gold={"tools": ["list_pets"], "no_tools": True})), "contradict"),
        (file_with(with_turn(script=[{"tool": "list_pets", "final": "x"}])), "exactly one"),
        (file_with(with_turn(script=[{"tool": "fly"}])), "unknown tool"),
        (file_with(with_turn(script=[{"args": {}}])), "exactly one"),
        (file_with(with_turn(before=[{"teleport": "x"}])), "unknown operation"),
        (file_with(with_turn(before=[{"take_slot": "slot-1"}])), "S-20261212"),
        (
            file_with(with_turn(before=[{"fail_next": {"tool": "list_pets", "code": "NOPE"}}])),
            "known tool",
        ),
        (file_with(with_turn(before=[{"crash_next": "fly"}])), "unknown tool"),
        (file_with(with_turn(before=[{"book": {"pet": "P-1", "service": "bath"}}])), "missing"),
        (
            file_with(
                valid_case(
                    expected_end_state={
                        "bookings": [
                            {
                                "pet": "P-1",
                                "service": "bath",
                                "date": "2026-12-12",
                                "start": "9:00",
                                "groomer": "Asha",
                            }
                        ]
                    }
                )
            ),
            "09:00",
        ),
        (
            file_with(
                valid_case(
                    expected_end_state={
                        "bookings": [
                            {
                                "pet": "P-1",
                                "service": "bath",
                                "date": "2026-12-12",
                                "start": "09:00",
                                "groomer": "Asha",
                                "status": "gone",
                            }
                        ]
                    }
                )
            ),
            "status",
        ),
        (file_with(valid_case(expected_end_state={})), "missing"),
        ({"category": "D", "cases": [valid_case(), valid_case()]}, "duplicate"),
        ({"category": "D"}, "missing"),
        ({"category": "D", "cases": []}, "non-empty"),
    ],
)
def test_a_malformed_case_is_rejected_with_a_clear_message(data, message):
    with pytest.raises(CaseError, match=message):
        parse_file_data(data, "test.yaml")


def test_the_message_names_the_file_and_the_place():
    data = file_with(with_turn(gold={"intent": "dance"}))
    with pytest.raises(CaseError, match=r"test.yaml: cases\[0\]\.sessions\[0\]\.turns\[0\]\.gold"):
        parse_file_data(data, "test.yaml")


def test_a_valid_minimal_case_loads_with_defaults():
    (case,) = parse_file_data(file_with())
    assert case.dev is False and case.turn_count == 1 and case.bookings == ()
    assert case.sessions[0].turns[0].gold == Gold()


def test_unquoted_dates_and_times_are_caught(tmp_path):
    path = tmp_path / "D_bad.yaml"
    path.write_text(
        "category: D\ncases:\n  - id: D1\n    title: t\n    customer: C-101\n"
        "    sessions:\n      - id: s1\n        date: 2026-12-07\n        turns: [{user: hi}]\n"
        "    expected_end_state: {bookings: []}\n",
        encoding="utf-8",
    )
    with pytest.raises(CaseError, match="non-empty string"):
        load_file(path)


def test_files_and_folders_are_checked(tmp_path):
    with pytest.raises(CaseError, match="cannot read"):
        load_file(tmp_path / "missing.yaml")
    (tmp_path / "broken.yaml").write_text("category: [D", encoding="utf-8")
    with pytest.raises(CaseError, match="not valid YAML"):
        load_file(tmp_path / "broken.yaml")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(CaseError, match="no case files"):
        load_cases(empty)


def test_a_case_id_used_in_two_files_is_rejected(tmp_path):
    for name in ("D_one.yaml", "D_two.yaml"):
        (tmp_path / name).write_text(yaml.safe_dump(file_with()), encoding="utf-8")
    with pytest.raises(CaseError, match="more than one file"):
        load_cases(tmp_path)
