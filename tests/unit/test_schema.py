from datetime import date

import pytest

from servicemate.agent.schema import (
    ENTITY_KEYS,
    INTENTS,
    UNDERSTANDING_PROTOCOL,
    TurnUnderstanding,
    normalise_entities,
    normalise_entity,
    parse_understanding,
    understanding_errors,
)
from servicemate.eval.cases import ENTITY_KEYS as CASE_ENTITY_KEYS
from servicemate.eval.cases import INTENTS as CASE_INTENTS


def test_the_test_cases_and_the_schema_share_one_vocabulary():
    assert CASE_INTENTS == frozenset(INTENTS) and len(INTENTS) == 13
    assert CASE_ENTITY_KEYS == frozenset(ENTITY_KEYS) and len(ENTITY_KEYS) == 8


@pytest.mark.parametrize(
    "key, raw, expected",
    [
        ("service_type", "Full groom", "full_groom"),
        ("service_type", "full_groom", "full_groom"),
        ("service_type", "Bath and dry", "bath"),
        ("service_type", "nails", "nail_trim"),
        ("service_type", "De-shedding", "de_shedding"),
        ("service_type", "de shedding", "de_shedding"),
        ("service_type", "hair dye", "hair_dye"),
        ("species", " Dog ", "dog"),
        ("size", "LARGE", "large"),
        ("time_window", "Morning", "morning"),
        ("groomer", "asha", "Asha"),
        ("pet_name", "bruno", "Bruno"),
        ("booking_id", "b-0007", "B-0007"),
        ("date", "2026-12-12", "2026-12-12"),
    ],
)
def test_entity_values_are_written_in_one_canonical_form(key, raw, expected):
    assert normalise_entity(key, raw) == expected


def test_only_known_entities_with_a_value_are_kept_in_vocabulary_order():
    raw = {"date": "2026-12-12", "colour": "red", "pet_name": "bruno", "size": "", "groomer": None}
    assert normalise_entities(raw) == {"pet_name": "Bruno", "date": "2026-12-12"}
    assert list(normalise_entities(raw)) == ["pet_name", "date"]
    assert normalise_entities(None) == {} and normalise_entities({}) == {}


def test_a_well_formed_understanding_is_read_and_slots_are_accepted_as_entities():
    value, errors = parse_understanding(
        {"intent": "book", "slots": {"pet_name": "bruno"}, "missing": ["date"], "ask": " When? "}
    )
    assert errors == [] and value == TurnUnderstanding(
        "book", {"pet_name": "Bruno"}, ("date",), "When?"
    )
    assert value.needs_clarification and value.to_dict() == {
        "intent": "book",
        "entities": {"pet_name": "Bruno"},
        "missing": ["date"],
        "ask": "When?",
    }
    assert not TurnUnderstanding("book").needs_clarification


@pytest.mark.parametrize(
    "obj, fragment",
    [
        ({"intent": 3}, '"intent" must be text'),
        ({"entities": "Bruno"}, '"entities" must be an object'),
        ({"missing": "date"}, '"missing" must be a list'),
        ({"missing": [1]}, '"missing" must be a list'),
    ],
)
def test_wrong_types_are_format_errors(obj, fragment):
    value, errors = parse_understanding(obj)
    assert value is None and fragment in errors[0]


@pytest.mark.parametrize(
    "understanding, fragment",
    [
        (TurnUnderstanding("dance"), "intent"),
        (TurnUnderstanding("book", {"date": "tomorrow"}), "YYYY-MM-DD"),
        (TurnUnderstanding("book", {"date": "2026-02-30"}), "YYYY-MM-DD"),
        (TurnUnderstanding("book", {"time_window": "evening"}), "morning or afternoon"),
        (TurnUnderstanding("book", {"service_type": "hair_dye"}), "service_type"),
        (TurnUnderstanding("book", {"species": "bird"}), "dog or cat"),
        (TurnUnderstanding("book", {"size": "huge"}), "small, medium or large"),
        (TurnUnderstanding("book", {"groomer": "Bob"}), "Asha or Ravi"),
        (TurnUnderstanding("cancel", {"booking_id": "42"}), "B-0001"),
        (TurnUnderstanding("book", missing=("colour",)), "missing names"),
    ],
)
def test_values_outside_the_vocabulary_are_reported(understanding, fragment):
    assert any(fragment in p for p in understanding_errors(understanding))


def test_a_good_understanding_has_no_errors_and_an_empty_intent_is_allowed():
    good = TurnUnderstanding(
        "book",
        {
            "pet_name": "Bruno",
            "species": "dog",
            "size": "medium",
            "service_type": "full_groom",
            "date": date(2026, 12, 12).isoformat(),
            "time_window": "morning",
            "groomer": "Asha",
            "booking_id": "B-0001",
        },
        ("time_window",),
    )
    assert understanding_errors(good) == [] and understanding_errors(TurnUnderstanding()) == []


def test_the_probe_protocol_names_every_label_and_entity():
    for word in (*INTENTS, *ENTITY_KEYS):
        assert word in UNDERSTANDING_PROTOCOL
