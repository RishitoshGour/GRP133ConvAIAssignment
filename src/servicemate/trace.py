"""Lifecycle trace for Task 1(d): one request from the log as Step | Output | Prompt tokens | Completion tokens.

The numbers are copied from the log events by script, so they match the log. It works on the events of a
ListLogger and on a JSON-lines file with the same event fields (contract C3).

    python -m servicemate trace --log logs/final_run.jsonl --session S1 --turn 1
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from servicemate.agent.decision import parse_decision

SOURCE_LABELS = {
    "model": "observe",
    "adaptation": "observe (error adapter)",
    "workflow": "tool (workflow)",
    "confirmation": "execute (confirmed)",
    "read_back": "verify (read-back)",
}


@dataclass
class Step:
    step: str
    output: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                events.append(json.loads(line))
            except ValueError as exc:
                raise ValueError(f"{path}:{number} is not JSON ({exc})") from exc
    return events


def pick_turn(events: Iterable[Mapping[str, Any]]) -> tuple[str, int] | None:
    """The turn with the most model calls: the multi-step request is the one worth showing."""
    counts: dict[tuple[str, int], int] = {}
    for event in events:
        if event.get("event_type") == "llm_call":
            key = (str(event.get("session_id", "")), int(event.get("turn_id", 0)))
            counts[key] = counts.get(key, 0) + 1
    return max(counts, key=lambda key: counts[key]) if counts else None


def _short(text: object, limit: int = 110) -> str:
    one_line = " ".join(str(text).split())
    return one_line if len(one_line) <= limit else one_line[: limit - 3] + "..."


def _model_output(purpose: str, text: str) -> tuple[str, str]:
    """Label and readable output of one model call, from the logged text."""
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    if isinstance(data, dict) and "steps" in data:
        tools = ", ".join(str(s.get("tool")) for s in data["steps"] if isinstance(s, dict))
        return "plan", f"plan: {tools or 'no tool'}"
    decision = parse_decision(text).decision
    if decision is not None and decision.action is not None:
        args = json.dumps(decision.action.args, sort_keys=True)
        thought = f"{decision.thought} | " if decision.thought else ""
        return "plan and act", _short(f"{thought}call {decision.action.tool}({args})")
    if decision is not None and decision.final:
        return "respond", _short(f"final: {decision.final}")
    if isinstance(data, dict) and data.get("final"):
        return "respond", _short(f"final: {data['final']}")
    return "model call", f"({purpose}: text not logged or not a valid step)"


def lifecycle(events: Sequence[Mapping[str, Any]], *, session_id: str, turn_id: int) -> list[Step]:
    rows: list[Step] = []
    calls = prompt_total = completion_total = 0
    for event in events:
        if str(event.get("session_id", "")) != session_id or event.get("turn_id") != turn_id:
            continue
        kind = event.get("event_type")
        if kind == "route_decision":
            reason = f" ({event['reason']})" if event.get("reason") else ""
            rows.append(
                Step(
                    "understand",
                    f"route {event.get('route')}, intent {event.get('intent') or '-'}{reason}",
                )
            )
        elif kind == "llm_call":
            prompt = int(event.get("prompt_tokens_api") or event.get("prompt_tokens_est") or 0)
            completion = int(event.get("completion_tokens") or 0)
            calls += 1
            prompt_total += prompt
            completion_total += completion
            label, output = _model_output(
                str(event.get("purpose", "")), str(event.get("text") or "")
            )
            rows.append(Step(label, output, prompt, completion))
        elif kind == "tool_call":
            label = SOURCE_LABELS.get(str(event.get("source", "model")), "observe")
            args = _short(json.dumps(event.get("tool_args") or {}, sort_keys=True), 60)
            code = f" {event['error_code']}" if event.get("error_code") else ""
            rows.append(
                Step(label, f"{event.get('tool_name')}({args}) -> {event.get('tool_status')}{code}")
            )
        elif kind == "turn_end":
            rows.append(Step("respond", _short(f"reply: {event.get('reply', '')}")))
    if rows:
        rows.append(Step("total", f"{calls} model calls", prompt_total, completion_total))
    return rows


def to_markdown(rows: Sequence[Step]) -> list[str]:
    def cell(value: object) -> str:
        return "" if value is None else str(value).replace("|", "\\|")

    lines = ["| Step | Output | Prompt tokens | Completion tokens |", "|---|---|---:|---:|"]
    for row in rows:
        lines.append(
            f"| {cell(row.step)} | {cell(row.output)} | {cell(row.prompt_tokens)} | {cell(row.completion_tokens)} |"
        )
    return lines
