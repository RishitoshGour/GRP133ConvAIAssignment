"""Audit log contract (C3). The JSONL writer with redaction and hashing is observability/jsonl.py.

Every module emits events through AuditLogger.event(event_type, **fields). Implementations must
  * add ts_wall (wall clock) and ts_sim (simulated date) to each record,
  * replace customer_id by customer_hash (salted hash) and never write the raw id,
  * redact personal details in the fields listed in REDACTED_FIELDS before writing.
Fields used by M1: run_id, session_id, turn_id, step_id, purpose, model_id, temperature, max_tokens,
prompt_tokens_api, prompt_tokens_est, completion_tokens, latency_ms, cost_usd, within_cap, attempts
(llm_call); tool_name, tool_args, tool_status, error_code, kind (tool_call); prompt_tokens_est, limit,
segments, actions (trim_event); route, intent, reason (route_decision); from_mode, to_mode (state_change).
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

EVENT_TYPES = (
    "run_start",
    "run_end",
    "llm_call",
    "tool_call",
    "trim_event",
    "state_change",
    "memory_op",
    "validation",
    "recovery",
    "claim_check",
    "forget_audit",
    "error",
    "route_decision",
    "turn_end",
    "eval_turn",
    "eval_case",
)

# every field that can carry text written by the customer or by the model (a memory key and a validator
# message both repeat what the customer said, including a pet name)
REDACTED_FIELDS = (
    "text",
    "reply",
    "user_text",
    "tool_args",
    "thought",
    "drafted",
    "key",
    "keys",
    "errors",
    "warnings",
)


@runtime_checkable
class AuditLogger(Protocol):
    def event(self, event_type: str, **fields: Any) -> None: ...


class NullLogger:
    def event(self, event_type: str, **fields: Any) -> None:
        return None


class ListLogger:
    """Keeps events in memory (tests and the offline demo)."""

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def event(self, event_type: str, **fields: Any) -> None:
        self.events.append({"event_type": event_type, **fields})

    def of_type(self, event_type: str) -> list[dict[str, Any]]:
        return [e for e in self.events if e["event_type"] == event_type]


class BoundLogger:
    """Adds fixed fields (run_id, session_id, turn_id, ...) to every event."""

    def __init__(self, logger: AuditLogger, **fixed: Any) -> None:
        self._logger = logger
        self._fixed = fixed

    def event(self, event_type: str, **fields: Any) -> None:
        self._logger.event(event_type, **{**self._fixed, **fields})

    def bind(self, **more: Any) -> BoundLogger:
        return BoundLogger(self._logger, **{**self._fixed, **more})
