"""What a valid log looks like (Appendix B of the roadmap, contract C3) and a checker for finished logs.

`check_log` is what CI and `python -m servicemate log check FILE` run over a log: every record has its required
fields, the sequence numbers and the wall-clock times only go forward, the raw customer id is nowhere, and the
personal-detail patterns of `observability/redact.py` find nothing in the free-text fields.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from servicemate.observability.jsonl import read_records
from servicemate.observability.logger import EVENT_TYPES
from servicemate.observability.redact import Redactor

BASE_FIELDS = ("seq", "ts_wall", "ts_sim", "event_type")
TURN_FIELDS = ("run_id", "session_id", "turn_id", "customer_hash")  # every event of a turn
NO_TURN = ("run_start", "run_end", "eval_case")

REQUIRED: dict[str, tuple[str, ...]] = {
    "run_start": ("batch",),
    "run_end": ("batch",),
    "llm_call": (
        "purpose",
        "model_id",
        "prompt_tokens_api",
        "completion_tokens",
        "latency_ms",
        "cost_usd",
        "within_cap",
    ),
    "tool_call": ("tool_name", "tool_status", "kind", "source"),
    "trim_event": ("purpose", "prompt_tokens_est", "limit", "segments", "actions"),
    "state_change": ("from_mode", "to_mode", "reason"),
    "memory_op": ("op",),
    "validation": ("ok", "errors"),
    "recovery": (),
    "claim_check": ("ok", "claims", "unsupported", "action"),
    "forget_audit": ("ok", "removed"),
    "error": ("kind",),
    "route_decision": ("route", "intent", "reason"),
    "eval_turn": (
        "case_id",
        "category",
        "gold_intent",
        "pred_intent",
        "ent_tp",
        "ent_fp",
        "ent_fn",
        "gold_clarify",
        "pred_clarify",
        "tools_ok",
        "refusal_expected",
        "refused",
    ),
    "eval_case": (
        "case_id",
        "category",
        "passed",
        "end_state_ok",
        "residue",
        "leaks",
        "duplicates",
    ),
    "turn_end": (
        "route",
        "stop_reason",
        "mode",
        "llm_calls",
        "tool_calls",
        "prompt_tokens",
        "completion_tokens",
        "reply",
    ),
}
# values that are not free text: never scanned for personal details
NOT_SCANNED = frozenset(
    {"seq", "ts_wall", "ts_sim", "customer_hash", "config_hash", "git_commit", "batch", "model_id"}
)
_RAW_ID = re.compile(r"^C-\d{3,}$")


def validate_record(record: dict[str, Any]) -> list[str]:
    """Problems of one record (empty when it is valid)."""
    problems = [f"missing {name}" for name in BASE_FIELDS if name not in record]
    kind = record.get("event_type")
    if kind not in EVENT_TYPES:
        return [*problems, f"unknown event_type {kind!r}"]
    needed = REQUIRED[kind] + (() if kind in NO_TURN else TURN_FIELDS)
    problems += [f"{kind}: missing {name}" for name in needed if name not in record]
    if kind == "recovery" and "rung" not in record and "kind" not in record:
        problems.append("recovery: needs rung or kind")
    if "customer_id" in record:
        problems.append("the raw customer_id must never be written")
    return problems


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, (list, tuple)):
        return [s for v in value for s in _strings(v)]
    return []


@dataclass
class LogCheck:
    path: str
    records: int = 0
    problems: list[str] = field(default_factory=list)  # schema and ordering
    personal: list[str] = field(default_factory=list)  # personal details found in free text

    @property
    def ok(self) -> bool:
        return not self.problems and not self.personal


def check_log(path: str | Path, redactor: Redactor | None = None) -> LogCheck:
    """Validate a finished log file: schema, order, hashed ids, and no personal details in the text."""
    redactor = redactor or Redactor.default()
    result = LogCheck(str(path))
    try:
        records = read_records(path)
    except (OSError, ValueError) as exc:
        result.problems.append(str(exc))
        return result
    result.records = len(records)
    last_wall = ""
    for index, record in enumerate(records):
        where = f"record {index}"
        if record.get("seq") != index:
            result.problems.append(f"{where}: seq is {record.get('seq')!r}, expected {index}")
        wall = str(record.get("ts_wall", ""))
        if wall < last_wall:
            result.problems.append(f"{where}: ts_wall goes back in time")
        last_wall = max(last_wall, wall)
        result.problems += [f"{where}: {p}" for p in validate_record(record)]
        for key, value in record.items():
            if key in NOT_SCANNED:
                continue
            for text in _strings(value):
                if _RAW_ID.match(text.strip()):
                    result.personal.append(f"{where}: {key}: a raw customer id")
                    continue
                kinds = redactor.scan(text)
                if kinds:
                    result.personal.append(f"{where}: {key}: {', '.join(kinds)}")
    return result
