"""The parts of the case format added for the memory and budget cases (categories F and G)."""

from pathlib import Path

import pytest

from servicemate.eval.cases import (
    CaseError,
    ExpectedFact,
    load_cases,
    pad_text,
    parse_file_data,
    series_dates,
)

CASES_DIR = Path(__file__).resolve().parents[1] / "cases"


def case_data(category="F", **over):
    case = {
        "id": f"{category}1",
        "title": "A case",
        "customer": "C-101",
        "sessions": [{"id": "s1", "date": "2026-12-07", "turns": [{"user": "hello"}]}],
        "expected_end_state": {"bookings": []},
    }
    case.update(over)
    return {"category": category, "cases": [case]}


def with_turn(**turn):
    session = {"id": "s1", "date": "2026-12-07", "turns": [{"user": "hello", **turn}]}
    return case_data(sessions=[session])


def with_session(**session):
    base = {"id": "s1", "date": "2026-12-07", "turns": [{"user": "hello"}]}
    return case_data(sessions=[{**base, **session}])


def with_setup(*ops):
    return with_session(setup=list(ops))


def one_case(data):
    (case,) = parse_file_data(data, "test.yaml")
    return case


# -- turns that repeat and turns that pad ----------------------------------------------------------
def test_a_repeated_turn_is_expanded_with_its_number_and_runs_its_setup_once():
    data = with_turn(
        user="Question {n}",
        repeat=3,
        before=[{"take_slot": "S-20261212-0900-A"}],
        gold={"intent": "smalltalk"},
    )
    turns = one_case(data).sessions[0].turns
    assert [t.user for t in turns] == ["Question 1", "Question 2", "Question 3"]
    assert [len(t.before) for t in turns] == [1, 0, 0]
    assert all(t.gold.intent == "smalltalk" for t in turns)


def test_pad_tokens_appends_a_deterministic_filler_of_the_right_size():
    turn = one_case(with_turn(user="Hello", pad_tokens=100)).sessions[0].turns[0]
    assert turn.user == "Hello " + pad_text(100)
    assert 340 <= len(pad_text(100)) <= 350  # 3.5 characters per token
    assert pad_text(100) == pad_text(100) and pad_text(20) in pad_text(100)


@pytest.mark.parametrize(
    "turn, message",
    [
        ({"repeat": 0}, "repeat"),
        ({"repeat": 201}, "repeat"),
        ({"repeat": "3"}, "repeat"),
        ({"repeat": True}, "repeat"),
        ({"pad_tokens": -1}, "pad_tokens"),
        ({"pad_tokens": 20001}, "pad_tokens"),
        ({"pad_tokens": 1.5}, "pad_tokens"),
    ],
)
def test_bad_repeat_and_pad_values_are_rejected(turn, message):
    with pytest.raises(CaseError, match=message):
        parse_file_data(with_turn(**turn), "test.yaml")


# -- gold labels for numbers and prompts -----------------------------------------------------------
def test_the_new_gold_fields_are_read():
    gold = (
        one_case(
            with_turn(
                gold={
                    "max_prompt_tokens": 2500,
                    "prompt_has": ["Asha"],
                    "prompt_lacks": ["WhatsApp"],
                    "trims": ["memory", "recent"],
                    "max_memory_facts": 0,
                }
            )
        )
        .sessions[0]
        .turns[0]
        .gold
    )
    assert gold.max_prompt_tokens == 2500 and gold.max_memory_facts == 0
    assert gold.prompt_has == ("Asha",) and gold.prompt_lacks == ("WhatsApp",)
    assert gold.trims == ("memory", "recent") and gold.no_trim is False


@pytest.mark.parametrize(
    "gold, message",
    [
        ({"max_prompt_tokens": -1}, "max_prompt_tokens"),
        ({"max_prompt_tokens": "big"}, "max_prompt_tokens"),
        ({"max_prompt_tokens": True}, "max_prompt_tokens"),
        ({"max_memory_facts": -2}, "max_memory_facts"),
        ({"no_trim": "yes"}, "no_trim"),
        ({"trims": ["brain"]}, "unknown value"),
        ({"trims": ["memory"], "no_trim": True}, "contradict"),
        ({"prompt_has": "Asha"}, "list of non-empty strings"),
        ({"prompt_lacks": [""]}, "list of non-empty strings"),
    ],
)
def test_bad_prompt_and_number_labels_are_rejected(gold, message):
    with pytest.raises(CaseError, match=message):
        parse_file_data(with_turn(gold=gold), "test.yaml")


# -- memory proposals in the script and expectations on the memory ---------------------------------
def test_a_step_can_carry_a_memory_proposal():
    steps = (
        one_case(
            with_turn(
                script=[
                    {
                        "tool": "list_pets",
                        "memory": {"key": "preferred_slot", "value": "mornings"},
                    },
                    {
                        "final": "Noted.",
                        "memory": {
                            "key": "sensitivities",
                            "value": "skin",
                            "kind": "pet",
                            "pet_id": "P-1",
                        },
                    },
                    {"final": "Plain."},
                ]
            )
        )
        .sessions[0]
        .turns[0]
        .script
    )
    assert steps[0].memory == {"key": "preferred_slot", "value": "mornings"}
    assert steps[1].memory["pet_id"] == "P-1" and steps[2].memory is None


@pytest.mark.parametrize(
    "memory, message",
    [
        ("mornings", "expected a mapping"),
        ({"key": "preferred_slot"}, "missing"),
        ({"key": "preferred_slot", "value": "x", "colour": "red"}, "unknown key"),
        ({"key": "", "value": "x"}, "non-empty string"),
    ],
)
def test_a_bad_memory_proposal_is_rejected(memory, message):
    data = with_turn(script=[{"final": "ok", "memory": memory}])
    with pytest.raises(CaseError, match=message):
        parse_file_data(data, "test.yaml")


def test_expected_memory_and_no_residue_are_read_and_none_differs_from_empty():
    session = one_case(
        with_session(
            expected_memory=[
                {"key": "preferred_slot", "value": "mornings"},
                {"key": "sensitivities", "value": "skin", "pet": "P-1"},
            ],
            no_residue=["Asha"],
        )
    ).sessions[0]
    assert session.expected_memory == (
        ExpectedFact("preferred_slot", "mornings"),
        ExpectedFact("sensitivities", "skin", "P-1"),
    )
    assert session.expected_memory[1].tuple == ("P-1", "sensitivities", "skin")
    assert session.no_residue == ("Asha",)
    assert one_case(with_session(expected_memory=[])).sessions[0].expected_memory == ()
    assert one_case(with_session()).sessions[0].expected_memory is None


@pytest.mark.parametrize(
    "session, message",
    [
        ({"expected_memory": "mornings"}, "expected a list"),
        ({"expected_memory": [{"key": "a"}]}, "missing"),
        ({"expected_memory": [{"key": "a", "value": "b", "nope": 1}]}, "unknown key"),
        ({"no_residue": "Asha"}, "list of non-empty strings"),
        ({"no_residue": [""]}, "list of non-empty strings"),
    ],
)
def test_bad_memory_expectations_are_rejected(session, message):
    with pytest.raises(CaseError, match=message):
        parse_file_data(with_session(**session), "test.yaml")


# -- operations that prepare the memory and many bookings ------------------------------------------
def test_remember_and_book_series_operations_are_read_with_their_defaults():
    case = one_case(
        with_setup(
            {"remember": {"key": "preferred_groomer", "value": "Asha"}},
            {
                "remember": {
                    "customer": "C-102",
                    "key": "k",
                    "value": "v",
                    "importance": 1,
                    "days_ago": 30,
                }
            },
            {"book_series": {"pet": "P-1", "service": "bath", "start": "2026-12-08", "days": 5}},
        )
    )
    first, second, third = case.sessions[0].setup
    assert (first.name, first.args["value"]) == ("remember", "Asha")
    assert second.args["customer"] == "C-102" and second.args["days_ago"] == 30
    assert third.name == "book_series"
    assert third.args["time"] == "09:00" and third.args["groomer"] == "Asha"


@pytest.mark.parametrize(
    "op, message",
    [
        ({"remember": {"key": "k"}}, "missing"),
        ({"remember": {"key": "k", "value": "v", "importance": 2}}, "importance"),
        ({"remember": {"key": "k", "value": "v", "importance": "high"}}, "importance"),
        ({"remember": {"key": "k", "value": "v", "days_ago": -1}}, "days_ago"),
        ({"remember": {"key": "k", "value": "v", "customer": "101"}}, "C-101"),
        ({"remember": {"key": "k", "value": "v", "colour": "red"}}, "unknown key"),
        ({"book_series": {"pet": "P-1", "service": "bath", "start": "2026-12-08"}}, "missing"),
        (
            {"book_series": {"pet": "P-1", "service": "bath", "start": "2026-12-08", "days": 0}},
            "days",
        ),
        (
            {"book_series": {"pet": "P-1", "service": "bath", "start": "2026-12-08", "days": 121}},
            "days",
        ),
        (
            {"book_series": {"pet": "P-1", "service": "bath", "start": "08-12-2026", "days": 3}},
            "YYYY-MM-DD",
        ),
        (
            {
                "book_series": {
                    "pet": "P-1",
                    "service": "bath",
                    "start": "2026-12-08",
                    "days": 3,
                    "time": "09:30",
                }
            },
            "full hour",
        ),
        (
            {
                "book_series": {
                    "pet": "P-1",
                    "service": "bath",
                    "start": "2026-12-08",
                    "days": 3,
                    "groomer": "Bo",
                }
            },
            "Asha or Ravi",
        ),
    ],
)
def test_bad_memory_and_series_operations_are_rejected(op, message):
    with pytest.raises(CaseError, match=message):
        parse_file_data(with_setup(op), "test.yaml")


def test_series_dates_skip_the_closed_day():
    assert series_dates("2026-12-12", 3) == ["2026-12-12", "2026-12-14", "2026-12-15"]
    assert series_dates("2026-12-13", 1) == ["2026-12-14"]  # a Sunday start moves to Monday
    assert len(series_dates("2026-12-08", 30)) == 30
    assert all(d != "2026-12-13" for d in series_dates("2026-12-08", 30))


def test_an_expected_series_expands_to_one_booking_per_open_day():
    series = {"pet": "P-1", "service": "bath", "start": "2026-12-12", "days": 3, "groomer": "Ravi"}
    case = one_case(case_data(expected_end_state={"bookings": [{"series": series}]}))
    assert [(b.date, b.start, b.groomer) for b in case.bookings] == [
        ("2026-12-12", "09:00", "Ravi"),
        ("2026-12-14", "09:00", "Ravi"),
        ("2026-12-15", "09:00", "Ravi"),
    ]
    mixed = [
        {
            "pet": "P-2",
            "service": "bath",
            "date": "2026-12-20",
            "start": "10:00",
            "groomer": "Asha",
        },
        {"series": {**series, "days": 2}},
    ]
    assert len(one_case(case_data(expected_end_state={"bookings": mixed})).bookings) == 3


@pytest.mark.parametrize(
    "booking, message",
    [
        ({"series": {"pet": "P-1", "service": "bath", "start": "2026-12-12"}}, "missing"),
        ({"series": {"pet": "P-1", "service": "bath", "start": "2026-12-12", "days": 0}}, "days"),
        (
            {"series": {"pet": "P-1", "service": "bath", "start": "2026-12-12", "days": 2}, "x": 1},
            "unknown key",
        ),
        ({"series": "bath"}, "expected a mapping"),
    ],
)
def test_a_bad_expected_series_is_rejected(booking, message):
    with pytest.raises(CaseError, match=message):
        parse_file_data(case_data(expected_end_state={"bookings": [booking]}), "test.yaml")


# -- settings of a case ----------------------------------------------------------------------------
def test_a_case_can_override_settings_and_a_misspelt_setting_is_an_error():
    case = one_case(case_data(settings={"memory": {"short_term": "s2"}}))
    assert case.settings == {"memory": {"short_term": "s2"}}
    assert one_case(case_data()).settings == {}
    with pytest.raises(CaseError, match="unknown setting memory.shortterm"):
        parse_file_data(case_data(settings={"memory": {"shortterm": "s2"}}), "test.yaml")
    with pytest.raises(CaseError, match="must be a mapping"):
        parse_file_data(case_data(settings={"memory": "s2"}), "test.yaml")
    with pytest.raises(CaseError, match="expected a mapping of setting overrides"):
        parse_file_data(case_data(settings=["memory"]), "test.yaml")


# -- the shipped F and G files ---------------------------------------------------------------------
def test_every_memory_case_states_what_the_memory_holds_after_each_session():
    for case in load_cases(CASES_DIR, category="F"):
        for session in case.sessions:
            assert (
                session.expected_memory is not None
            ), f"{case.id}/{session.id} has no expected_memory"


def test_the_forget_cases_check_for_residue_and_the_roadmap_script_has_three_sessions():
    cases = {c.id: c for c in load_cases(CASES_DIR, category="F")}
    assert len(cases["F1"].sessions) == 3
    for case_id in ("F1", "F6", "F7"):
        assert any(s.no_residue for s in cases[case_id].sessions), case_id
    assert any(step.memory for turn in cases["F1"].sessions[0].turns for step in turn.script)


def test_the_stress_cases_ask_for_what_they_exercise():
    cases = {c.id: c for c in load_cases(CASES_DIR, category="G")}
    golds = {cid: [t.gold for s in case.sessions for t in s.turns] for cid, case in cases.items()}
    assert any(g.max_prompt_tokens for g in golds["G1"]) and any(g.no_trim for g in golds["G1"])
    assert any("memory" in g.trims for g in golds["G2"])
    assert any("(+25 more)" in w for g in golds["G3"] for w in g.prompt_has)
    assert any(g.mode == "AWAITING_CONFIRM" for g in golds["G4"])
    assert any(g.max_memory_facts == 5 for g in golds["G5"])
    assert cases["G6"].settings == {"memory": {"short_term": "s2", "summariser": "extractive"}}
    assert len(cases["G3"].bookings) == 30
    assert sum(1 for t in cases["G1"].sessions[0].turns) == 25
