"""Parsing of model output into decisions and plans (recovery rung 1: deterministic repair).

Step format of the ReAct loop (part of contract C5):
  {"thought": "...", "action": {"tool": "check_slots", "args": {...}}}   or
  {"thought": "...", "final": "message to the customer"}
Optional keys: "slots" (details learned), "missing" (details still needed), "memory" (a lasting
preference the customer stated: {"key", "value", "kind", "pet_id"}).
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field
from typing import Any

from servicemate.agent.types import ToolCall

_FENCE_START = re.compile(r"^```[a-zA-Z]*\s*")
_FENCE_END = re.compile(r"\s*```$")
_TRAILING_COMMA = re.compile(r",\s*([}\]])")
_SMART_QUOTES = str.maketrans({"\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'"})
_MAX_REPAIR_CHARS = 20000


def extract_json_object(text: str) -> tuple[dict[str, Any] | None, bool]:
    """Return (object, repaired). Repairs: code fences, prose around the object, trailing commas, smart
    quotes, and a Python-style dict (single quotes, True/False/None)."""
    stripped = text.strip()
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            return obj, False
    except ValueError:
        pass
    candidate = _FENCE_END.sub("", _FENCE_START.sub("", stripped))
    pieces = [candidate]
    start, end = candidate.find("{"), candidate.rfind("}")
    if start != -1 and end > start:
        pieces.append(candidate[start : end + 1])
    for piece in pieces:
        straight = piece.translate(_SMART_QUOTES)
        for attempt in (
            piece,
            _TRAILING_COMMA.sub(r"\1", piece),
            _TRAILING_COMMA.sub(r"\1", straight),
        ):
            try:
                obj = json.loads(attempt)
            except ValueError:
                continue
            if isinstance(obj, dict):
                return obj, True
        if len(straight) <= _MAX_REPAIR_CHARS:
            try:
                obj = ast.literal_eval(_TRAILING_COMMA.sub(r"\1", straight))
            except (ValueError, SyntaxError, MemoryError, RecursionError):
                continue
            if isinstance(obj, dict):
                return obj, True
    return None, False


@dataclass
class StepDecision:
    thought: str = ""
    action: ToolCall | None = None
    final: str | None = None
    slots: dict[str, Any] = field(default_factory=dict)
    missing: list[str] | None = None
    memory: dict[str, Any] | None = None
    intent: str = ""  # one of agent.schema.INTENTS, when the model stated it
    later: str = ""  # what the customer still wants after this step (several asks in one message)


@dataclass
class ParseOutcome:
    decision: StepDecision | None
    errors: list[str]
    repaired: bool = False


def _extras(
    obj: dict[str, Any], errors: list[str]
) -> tuple[dict[str, Any], list[str] | None, dict[str, Any] | None]:
    slots: dict[str, Any] = {}
    raw_slots = obj.get("slots")
    if isinstance(raw_slots, dict):
        slots = dict(raw_slots)
    elif raw_slots not in (None, ""):
        errors.append('"slots" must be an object')
    missing: list[str] | None = None
    raw_missing = obj.get("missing")
    if isinstance(raw_missing, list) and all(isinstance(m, str) for m in raw_missing):
        missing = list(raw_missing)
    elif raw_missing not in (None, ""):
        errors.append('"missing" must be a list of names')
    memory: dict[str, Any] | None = None
    raw_memory = obj.get("memory")
    if isinstance(raw_memory, dict) and raw_memory.get("key") and raw_memory.get("value"):
        memory = {
            "key": str(raw_memory["key"]),
            "value": str(raw_memory["value"]),
            "kind": str(raw_memory.get("kind") or "semantic"),
            "pet_id": raw_memory.get("pet_id") or None,
        }
    elif raw_memory not in (None, "", {}):
        errors.append('"memory" needs "key" and "value"')
    return slots, missing, memory


MAX_LATER_CHARS = 200


def _later(obj: dict[str, Any], errors: list[str]) -> str:
    raw = obj.get("later")
    if raw in (None, ""):
        return ""
    if not isinstance(raw, str):
        errors.append('"later" must be text')
        return ""
    return " ".join(raw.split())[:MAX_LATER_CHARS]


def _intent(obj: dict[str, Any], errors: list[str]) -> str:
    raw = obj.get("intent")
    if raw in (None, ""):
        return ""
    if not isinstance(raw, str):
        errors.append('"intent" must be text')
        return ""
    return raw.strip()


def _read_call(raw: Any, errors: list[str], where: str) -> ToolCall | None:
    if not isinstance(raw, dict):
        errors.append(f'"{where}" must be an object with "tool" and "args"')
        return None
    tool = raw.get("tool") or raw.get("name")
    args = raw.get("args", raw.get("arguments", {}))
    if args is None:
        args = {}
    if not isinstance(tool, str) or not tool.strip():
        errors.append(f'"{where}.tool" must be a tool name')
        return None
    if not isinstance(args, dict):
        errors.append(f'"{where}.args" must be an object')
        return None
    return ToolCall(tool.strip(), dict(args))


def parse_decision(text: str) -> ParseOutcome:
    obj, repaired = extract_json_object(text)
    if obj is None:
        return ParseOutcome(None, ["the reply is not a JSON object"])
    errors: list[str] = []
    action: ToolCall | None = None
    raw_action = obj.get("action")
    if raw_action not in (None, ""):
        action = _read_call(raw_action, errors, "action")
    raw_final = obj.get("final")
    final: str | None = None
    if isinstance(raw_final, str):
        final = raw_final.strip() or None
    elif raw_final not in (None, ""):
        errors.append('"final" must be text')
    if action is not None and final is not None:
        errors.append('give either "action" or "final", not both')
    if action is None and final is None and not errors:
        errors.append('one of "action" or "final" is required')
    slots, missing, memory = _extras(obj, errors)
    intent = _intent(obj, errors)
    later = _later(obj, errors)
    thought = obj.get("thought")
    if errors:
        return ParseOutcome(None, errors, repaired)
    decision = StepDecision(
        thought=thought if isinstance(thought, str) else "",
        action=action,
        final=final,
        slots=slots,
        missing=missing,
        memory=memory,
        intent=intent,
        later=later,
    )
    return ParseOutcome(decision, [], repaired)


@dataclass
class PlanStep:
    id: str
    tool: str
    args: dict[str, Any]


@dataclass
class Plan:
    steps: list[PlanStep]
    final: str | None = None
    slots: dict[str, Any] = field(default_factory=dict)
    missing: list[str] | None = None
    memory: dict[str, Any] | None = None


@dataclass
class PlanOutcome:
    plan: Plan | None
    errors: list[str]
    repaired: bool = False


def parse_plan(text: str) -> PlanOutcome:
    """Baseline output: {"steps": [{"id", "tool", "args"}, ...], "final": null | "text"}."""
    obj, repaired = extract_json_object(text)
    if obj is None:
        return PlanOutcome(None, ["the reply is not a JSON object"])
    errors: list[str] = []
    raw_steps = obj.get("steps", [])
    steps: list[PlanStep] = []
    if not isinstance(raw_steps, list):
        errors.append('"steps" must be a list')
        raw_steps = []
    for index, raw in enumerate(raw_steps, start=1):
        call = _read_call(raw, errors, f"steps[{index}]")
        if call is None:
            continue
        step_id = raw.get("id") if isinstance(raw.get("id"), str) and raw.get("id") else f"s{index}"
        steps.append(PlanStep(step_id, call.tool, call.args))
    raw_final = obj.get("final")
    final = raw_final.strip() if isinstance(raw_final, str) and raw_final.strip() else None
    if not steps and final is None and not errors:
        errors.append('give "steps" or "final"')
    slots, missing, memory = _extras(obj, errors)
    if errors:
        return PlanOutcome(None, errors, repaired)
    return PlanOutcome(Plan(steps, final, slots, missing, memory), [], repaired)
