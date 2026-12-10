"""The recovery ladder for model output that fails the checks (Task 2(c)).

  rung 1  repair in code, no model call: strip code fences and prose around the JSON, remove trailing commas,
          straighten smart quotes, read a Python-style dict (agent/decision.py)
  rung 2  re-ask once at temperature 0 and say what was wrong (the messages of the validators)
  rung 3  plain-text rescue: ask for the message to the customer in plain words, without JSON; the text becomes
          a final reply (no tool call) and goes through the reply checks like any other
  rung 4  safe reply: a fixed honest message; nothing else happens

`checks.recovery_rungs` stops the ladder at a rung, so the experiment can compare what each rung buys.
Every rung writes a `recovery` event with its number and outcome (fixed, failed, skipped), which is where the
report takes the recovery rates from.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from typing import Any

from servicemate.agent.decision import StepDecision

RUNG_NAMES = {1: "repair", 2: "re-ask", 3: "plain-text rescue", 4: "safe reply"}
MAX_PLAIN_CHARS = 700

_FENCE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$")
_SPEAKER = re.compile(r"^(?:assistant|servicemate|bot|you)\s*:\s*", re.IGNORECASE)


def reask_note(errors: Sequence[str]) -> str:
    """Rung 2: what the model gets as its next message."""
    return (
        "Your last reply was not valid: "
        + "; ".join(errors)
        + ". Reply again with ONE valid JSON object as specified."
    )


def rescue_note(errors: Sequence[str]) -> str:
    """Rung 3: ask for plain words."""
    return (
        "Your last two replies were not valid ("
        + "; ".join(errors)
        + "). Now write ONLY the message for the customer in plain words, without JSON, code or quotes."
    )


def plain_text_decision(text: str) -> StepDecision | None:
    """A final reply from the plain text of rung 3; None when the text is unusable."""
    cleaned = _FENCE.sub("", text.strip()).strip()
    if cleaned.startswith("{"):  # the model answered in JSON again: take its message if it has one
        try:
            obj = json.loads(cleaned)
        except ValueError:
            return None
        message = obj.get("final") if isinstance(obj, dict) else None
        cleaned = message.strip() if isinstance(message, str) else ""
    cleaned = _SPEAKER.sub("", cleaned).strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in "\"'":
        cleaned = cleaned[1:-1].strip()
    if not cleaned or cleaned.startswith(("{", "[")) or len(cleaned) > MAX_PLAIN_CHARS:
        return None
    return StepDecision(thought="plain-text rescue", final=cleaned)


def recovery_summary(events: Iterable[dict[str, Any]]) -> dict[int, dict[str, int]]:
    """Per rung: how often it ran and how often it fixed the output, from `recovery` events."""
    table: dict[int, dict[str, int]] = {
        rung: {"ran": 0, "fixed": 0, "failed": 0, "skipped": 0} for rung in RUNG_NAMES
    }
    for event in events:
        if event.get("event_type") != "recovery" or "rung" not in event:
            continue
        row = table.get(int(event["rung"]))
        if row is None:
            continue
        outcome = event.get("outcome", "")
        if outcome == "skipped":
            row["skipped"] += 1
            continue
        row["ran"] += 1
        if outcome == "fixed":
            row["fixed"] += 1
        elif outcome in ("failed", "llm_error", "budget_overflow"):
            row["failed"] += 1
    return table
