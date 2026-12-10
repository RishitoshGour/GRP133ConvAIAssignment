"""The structured output of a turn (Task 2(b)): what the assistant understood from the customer's message.

TurnUnderstanding has an intent (one of the 12 labels below), the entities the customer gave in a fixed
vocabulary, and the names of the details that are still missing. The model writes it as optional keys of its
first step (`intent`, `slots`, `missing`; see agent/protocol.py), or as a stand-alone JSON object in the
understanding probe of the evaluation (eval/understanding.py); both are read by `parse_understanding` and
checked by `checks/validators.py`. The gold labels of the test cases use the same vocabulary, so intent
accuracy, slot F1 and clarification precision and recall are computed on the same words.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from typing import Any

INTENTS = (
    "check_slots",
    "book",
    "cancel",
    "reschedule",
    "list_bookings",
    "list_pets",
    "price_or_hours",
    "memory_read",
    "memory_forget",
    "confirm_yes",
    "confirm_no",
    "smalltalk",
    "out_of_scope",
)
# labels of the router that are the same intent under another name; an unclear yes or no is small talk
_ROUTER_LABELS = {
    "consent_yes": "confirm_yes",
    "consent_no": "confirm_no",
    "confirm_ambiguous": "smalltalk",
    "consent_ambiguous": "smalltalk",
}
ENTITY_KEYS = (
    "pet_name",
    "species",
    "size",
    "service_type",
    "date",
    "time_window",
    "booking_id",
    "groomer",
)
SPECIES = ("dog", "cat")
SIZES = ("small", "medium", "large")
TIME_WINDOWS = ("morning", "afternoon")
GROOMERS = ("Asha", "Ravi")
SERVICES = ("bath", "full_groom", "nail_trim", "de_shedding")

SERVICE_ALIASES = {
    "bath": "bath",
    "bath and dry": "bath",
    "wash": "bath",
    "full groom": "full_groom",
    "full_groom": "full_groom",
    "groom": "full_groom",
    "grooming": "full_groom",
    "haircut": "full_groom",
    "nail trim": "nail_trim",
    "nail_trim": "nail_trim",
    "nails": "nail_trim",
    "nail clipping": "nail_trim",
    "de-shedding": "de_shedding",
    "de_shedding": "de_shedding",
    "deshedding": "de_shedding",
    "de shedding": "de_shedding",
}
_BOOKING_ID = re.compile(r"^B-\d{3,}$")


@dataclass(frozen=True)
class TurnUnderstanding:
    intent: str = ""
    entities: dict[str, str] = field(default_factory=dict)
    missing: tuple[str, ...] = ()
    ask: str = ""  # the question to the customer when details are missing (probe only)

    @property
    def needs_clarification(self) -> bool:
        return bool(self.missing)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"intent": self.intent, "entities": dict(self.entities)}
        out["missing"] = list(self.missing)
        if self.ask:
            out["ask"] = self.ask
        return out


def canonical_intent(label: str) -> str:
    """The label of INTENTS for a label of the router (consent_yes is confirm_yes, and so on)."""
    return _ROUTER_LABELS.get(label, label)


def normalise_entity(key: str, value: Any) -> str:
    """The canonical text of one entity value, so that model output and gold labels compare equal."""
    text = " ".join(str(value).split())
    if key == "service_type":
        lowered = text.lower()
        return SERVICE_ALIASES.get(
            lowered, SERVICE_ALIASES.get(lowered.replace("-", " "), lowered.replace(" ", "_"))
        )
    if key in ("species", "size", "time_window"):
        return text.lower()
    if key == "groomer":
        return text.capitalize()
    if key == "pet_name":
        return text.capitalize()
    if key == "booking_id":
        return text.upper()
    return text


def normalise_entities(raw: Mapping[str, Any] | None) -> dict[str, str]:
    """Keep the entities of the vocabulary with a value, in canonical form; drop the rest."""
    if not raw:
        return {}
    return {
        key: normalise_entity(key, raw[key])
        for key in ENTITY_KEYS
        if key in raw and raw[key] not in (None, "", [], {})
    }


def parse_understanding(obj: Mapping[str, Any]) -> tuple[TurnUnderstanding | None, list[str]]:
    """Read {"intent", "entities" (or "slots"), "missing", "ask"}; return (value, format errors)."""
    errors: list[str] = []
    intent = obj.get("intent", "")
    if not isinstance(intent, str):
        errors.append('"intent" must be text')
        intent = ""
    raw_entities = obj.get("entities", obj.get("slots"))
    if raw_entities is not None and not isinstance(raw_entities, Mapping):
        errors.append('"entities" must be an object')
        raw_entities = None
    raw_missing = obj.get("missing", [])
    missing: list[str] = []
    if isinstance(raw_missing, list) and all(isinstance(m, str) for m in raw_missing):
        missing = [m for m in raw_missing if m]
    elif raw_missing not in (None, ""):
        errors.append('"missing" must be a list of names')
    ask = obj.get("ask", "")
    if errors:
        return None, errors
    return (
        TurnUnderstanding(
            intent=intent.strip(),
            entities=normalise_entities(
                raw_entities if isinstance(raw_entities, Mapping) else None
            ),
            missing=tuple(missing),
            ask=ask.strip() if isinstance(ask, str) else "",
        ),
        [],
    )


def understanding_errors(u: TurnUnderstanding) -> list[str]:
    """Value problems of an understanding (the vocabulary and the forms of the values)."""
    problems = []
    if u.intent and u.intent not in INTENTS:
        problems.append(f'intent "{u.intent}" is not one of: {", ".join(INTENTS)}')
    for key, value in u.entities.items():
        if key == "date":
            try:
                date.fromisoformat(value)
            except ValueError:
                problems.append(f'date "{value}" must be YYYY-MM-DD')
        elif key == "time_window" and value not in TIME_WINDOWS:
            problems.append(f'time_window "{value}" must be morning or afternoon')
        elif key == "service_type" and value not in SERVICES:
            problems.append(f'service_type "{value}" must be one of: {", ".join(SERVICES)}')
        elif key == "species" and value not in SPECIES:
            problems.append(f'species "{value}" must be dog or cat')
        elif key == "size" and value not in SIZES:
            problems.append(f'size "{value}" must be small, medium or large')
        elif key == "groomer" and value not in GROOMERS:
            problems.append(f'groomer "{value}" must be Asha or Ravi')
        elif key == "booking_id" and not _BOOKING_ID.match(value):
            problems.append(f'booking_id "{value}" must look like B-0001')
    unknown = [m for m in u.missing if m not in ENTITY_KEYS]
    if unknown:
        problems.append(f'missing names {unknown} are not in: {", ".join(ENTITY_KEYS)}')
    return problems


UNDERSTANDING_PROTOCOL = (
    "Read the customer's message and reply with ONE JSON object and nothing else:\n"
    '{"intent": "<one of: ' + "|".join(INTENTS) + '>", '
    '"entities": {<only details the customer gave: ' + ", ".join(ENTITY_KEYS) + ">}, "
    '"missing": [<names of details still needed to do the request>], '
    '"ask": "<one short question for the customer, or empty>"}\n'
    "Dates are YYYY-MM-DD (work them out from today's date), time_window is morning or afternoon, "
    "service_type is one of "
    + ", ".join(SERVICES)
    + ". Do not guess a detail the customer did not give."
)
