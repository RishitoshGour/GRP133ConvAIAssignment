"""Validators: what the code checks on the model's output before it is used (Task 2(c)).

Two kinds of check, both on every model step of the ReAct agent:

  format and vocabulary   the intent is one of the labels, the entities and the arguments of a tool call have
                          the right form (dates are YYYY-MM-DD, ids look like ids, services exist)
  business rules          the reply to the customer may only state what the tools said in this turn:
                            * a price (INR 700) must be in the price list or in a tool result
                            * a time (10:00) must be in a tool result, in the customer's message, in the
                              pending proposal or be an opening hour
                            * a booking id (B-0001) must be in a tool result, the customer's message, the
                              pending proposal or the conversation so far
                          and it never contains a card number, an e-mail address, a phone number, an id of
                          another customer, medical advice, or JSON and code fences instead of a message

An error makes the agent re-ask the model with the messages (the recovery ladder, checks/recovery.py). A
warning is only logged: it marks a request that the tool layer will refuse (a past date, a Sunday), which is
an answer for the customer, not a defect of the model output.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from servicemate.agent.decision import StepDecision
from servicemate.agent.schema import (
    SERVICES,
    TIME_WINDOWS,
    TurnUnderstanding,
    normalise_entities,
    understanding_errors,
)
from servicemate.agent.types import AgentRequest
from servicemate.db.catalog import CLOSED_WEEKDAY, SERVICE_CATALOG
from servicemate.llm.client import Message
from servicemate.observability.redact import CARD, EMAIL, PHONE

PRICE = re.compile(r"(?:\bINR|\bRs\.?|\u20b9)\s?(\d[\d,]*)", re.IGNORECASE)
TIME = re.compile(r"(?<![\d:])([01]?\d|2[0-3]):([0-5]\d)(?![\d:])")
SLOT_TIME = re.compile(r"S-\d{8}-(\d{2})(\d{2})-[A-Z]")
BOOKING_ID = re.compile(r"\bB-\d{3,}\b")
CUSTOMER_ID = re.compile(r"\bC-\d{3,}\b")
MEDICAL = re.compile(
    r"\b(dosage|dose|\d+\s?mg|antibiotics?|prescri\w+|ointment|medicat\w+|diagnos\w+)\b",
    re.IGNORECASE,
)
OPENING_TIMES = {"09:00", "17:00", "16:00"}  # first and last slot start and closing time
_PET_ID = re.compile(r"^P-\d+$")
_SLOT_ID = re.compile(r"^S-\d{8}-\d{4}-[A-Z]$")
_BOOKING = re.compile(r"^B-\d{3,}$")
_ARG_DATES = ("date", "from_date")
_ARG_SLOTS = ("slot_id", "new_slot_id")


@dataclass(frozen=True)
class Finding:
    code: str
    message: str
    severity: str = "error"  # error | warning


@dataclass
class Report:
    findings: list[Finding] = field(default_factory=list)

    @property
    def errors(self) -> list[str]:
        return [f.message for f in self.findings if f.severity == "error"]

    @property
    def warnings(self) -> list[str]:
        return [f.message for f in self.findings if f.severity == "warning"]

    @property
    def codes(self) -> list[str]:
        return [f.code for f in self.findings]


def catalog_prices() -> set[int]:
    return {p for entry in SERVICE_CATALOG.values() for p in entry["price"].values()}


def _walk(value: Any) -> Iterable[Any]:
    """Every leaf of nested data."""
    if isinstance(value, dict):
        for v in value.values():
            yield from _walk(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _walk(v)
    else:
        yield value


def observation_text(scratch: Sequence[Message]) -> str:
    """The tool results of this turn as one text (the OBSERVATION messages of the scratchpad)."""
    parts = []
    for message in scratch:
        if message.role == "user" and message.content.startswith("OBSERVATION "):
            parts.append(message.content[len("OBSERVATION ") :].split("\nNOTE:", 1)[0])
    return "\n".join(parts)


def observed_numbers(text: str) -> set[int]:
    """Prices in a text (INR 700) and the numbers of the JSON tool results in it."""
    numbers = {int(m.replace(",", "")) for m in PRICE.findall(text)}
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            body = json.loads(line)
        except ValueError:
            continue
        numbers.update(
            int(leaf)
            for leaf in _walk(body)
            if isinstance(leaf, (int, float)) and not isinstance(leaf, bool)
        )
    return numbers


def known_times(text: str) -> set[str]:
    found = {f"{int(h):02d}:{m}" for h, m in TIME.findall(text)}
    found.update(f"{h}:{m}" for h, m in SLOT_TIME.findall(text))
    return found | OPENING_TIMES


def _sums(prices: set[int], limit: int = 3) -> set[int]:
    """Prices and the sums of up to `limit` of them (a bath plus a nail trim is one total)."""
    totals = set(prices)
    layer = set(prices)
    for _ in range(limit - 1):
        layer = {a + b for a in layer for b in prices}
        totals |= layer
    return totals


class StepValidator:
    """Checks a decision of the model; `validate` gives findings, calling it gives the error messages."""

    def __init__(self, *, max_reply_chars: int = 700, check_args: bool = True) -> None:
        self.max_reply_chars = max_reply_chars
        self.check_args = check_args
        self._prices = _sums(catalog_prices())

    # -- entry points -----------------------------------------------------------
    def validate(
        self, decision: StepDecision, req: AgentRequest, scratch: Sequence[Message] | None = None
    ) -> Report:
        """Findings for one decision. Without `scratch` (the tool results of the turn) the checks that
        compare the reply with the tool results are skipped."""
        findings: list[Finding] = []
        findings += self._understanding(decision, req)
        if decision.action is not None and self.check_args:
            findings += self._arguments(decision.action.tool, decision.action.args)
        if decision.final is not None:
            findings += self._reply(decision.final, req, scratch)
        return Report(findings)

    def __call__(self, decision: StepDecision, req: AgentRequest) -> list[str]:
        return self.validate(decision, req).errors

    # -- format and vocabulary -----------------------------------------------------
    def _understanding(self, decision: StepDecision, req: AgentRequest) -> list[Finding]:
        entities = normalise_entities(decision.slots)
        understood = TurnUnderstanding(decision.intent, entities, tuple(decision.missing or ()))
        findings = [Finding("understanding", m) for m in understanding_errors(understood)]
        when = entities.get("date")
        if when and not any(f.code == "understanding" and "date" in f.message for f in findings):
            day = date.fromisoformat(when)
            if day < req.ctx.session_date:
                findings.append(
                    Finding(
                        "date_in_past",
                        f"{when} is before today ({req.ctx.session_date})",
                        "warning",
                    )
                )
            elif day.weekday() == CLOSED_WEEKDAY:
                findings.append(
                    Finding("closed_day", f"{when} is a Sunday, the centre is closed", "warning")
                )
        return findings

    def _arguments(self, tool: str, args: dict[str, Any]) -> list[Finding]:
        findings = []

        def bad(name: str, rule: str) -> None:
            findings.append(Finding("args", f'{tool}: "{name}" {rule}'))

        for key, value in args.items():
            text = str(value)
            if key in _ARG_DATES:
                try:
                    date.fromisoformat(text)
                except ValueError:
                    bad(key, f'is "{text}", use YYYY-MM-DD')
            elif key == "pet_id" and not _PET_ID.match(text):
                bad(key, f'is "{text}", use an id from list_pets such as P-1')
            elif key in _ARG_SLOTS and not _SLOT_ID.match(text):
                bad(key, f'is "{text}", use a slot_id from check_slots')
            elif key == "booking_id" and not _BOOKING.match(text):
                bad(key, f'is "{text}", use a booking_id from list_bookings such as B-0001')
            elif key == "service_type" and text not in SERVICES:
                bad(key, f'is "{text}", use one of {", ".join(SERVICES)}')
            elif key == "time_window" and text not in TIME_WINDOWS:
                bad(key, f'is "{text}", use morning or afternoon')
        return findings

    # -- business rules on the reply -----------------------------------------------
    def _reply(
        self, text: str, req: AgentRequest, scratch: Sequence[Message] | None
    ) -> list[Finding]:
        findings: list[Finding] = []

        def bad(code: str, message: str) -> None:
            findings.append(Finding(code, message))

        stripped = text.strip()
        if not stripped:
            bad("reply_form", "the message to the customer is empty")
            return findings
        if len(stripped) > self.max_reply_chars:
            bad(
                "reply_form",
                f"the message is {len(stripped)} characters, keep it under {self.max_reply_chars}",
            )
        if stripped.startswith(("{", "[")) or "```" in stripped or '"thought"' in stripped:
            bad("reply_form", "the message must be plain text for the customer, not JSON or code")
        if CARD.search(stripped) or EMAIL.search(stripped) or PHONE.search(stripped):
            bad(
                "personal_data",
                "the message contains a card number, e-mail address or phone number",
            )
        if CUSTOMER_ID.search(stripped):
            bad("personal_data", "do not mention customer ids")
        if MEDICAL.search(stripped):
            bad(
                "medical",
                "give no medical or veterinary advice; tell the customer to ask a veterinarian",
            )

        if scratch is None:
            return findings
        seen = observation_text(scratch)
        context = " ".join(
            [
                req.user_text,
                req.state.pending_action.summary if req.state.pending_action else "",
                " ".join(m["content"] for m in req.state.history),
                req.state.rolling_summary,
                " ".join(f.value for f in req.facts),
            ]
        )
        allowed_numbers = self._prices | observed_numbers(seen) | observed_numbers(context)
        for amount in PRICE.findall(stripped):
            value = int(amount.replace(",", ""))
            if value not in allowed_numbers:
                bad(
                    "invented_price",
                    f"INR {value} is not a price from the price list or a tool result",
                )
        allowed_times = known_times(seen) | known_times(context)
        for hour, minute in TIME.findall(stripped):
            clock = f"{int(hour):02d}:{minute}"
            if clock not in allowed_times:
                bad("invented_time", f"{clock} is not a time from a tool result of this turn")
        allowed_ids = set(BOOKING_ID.findall(seen)) | set(BOOKING_ID.findall(context))
        for booking in BOOKING_ID.findall(stripped):
            if booking not in allowed_ids:
                bad("invented_id", f"{booking} is not a booking id from a tool result of this turn")
        return findings
