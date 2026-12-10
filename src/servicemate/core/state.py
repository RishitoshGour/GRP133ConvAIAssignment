"""Conversation state (C4) and its state machine. The state lives outside the LLM and is persisted
after every step. The SQLite StateStore is M3's; InMemoryStateStore in testing.fakes is the fake.

Modes follow the roadmap table (IDLE, COLLECTING, READY, AWAITING_CONFIRM, EXECUTING, DONE, ERROR)
with three additions: COLLECTING -> IDLE (customer abandons), READY -> COLLECTING and READY -> IDLE.
"""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Protocol, runtime_checkable

from servicemate.tools.registry import ToolResult, args_hash


class Mode(str, Enum):
    IDLE = "IDLE"
    COLLECTING = "COLLECTING"
    READY = "READY"
    AWAITING_CONFIRM = "AWAITING_CONFIRM"
    EXECUTING = "EXECUTING"
    DONE = "DONE"
    ERROR = "ERROR"


ALLOWED_TRANSITIONS: dict[Mode, frozenset[Mode]] = {
    Mode.IDLE: frozenset({Mode.COLLECTING}),
    Mode.COLLECTING: frozenset({Mode.READY, Mode.IDLE}),
    Mode.READY: frozenset({Mode.AWAITING_CONFIRM, Mode.COLLECTING, Mode.IDLE}),
    Mode.AWAITING_CONFIRM: frozenset({Mode.EXECUTING, Mode.COLLECTING, Mode.IDLE}),
    Mode.EXECUTING: frozenset({Mode.DONE, Mode.ERROR}),
    Mode.DONE: frozenset({Mode.IDLE}),
    Mode.ERROR: frozenset({Mode.IDLE}),
}


class IllegalTransition(ValueError):
    pass


@dataclass
class PendingAction:
    id: str
    tool: str
    args: dict[str, Any]
    summary: str
    token: str
    expires_at: str  # ISO datetime from the tool layer's clock
    status: str = (
        "awaiting"  # awaiting | cancelled | expired | invalidated | confirmed | done | failed
    )

    @property
    def args_hash(self) -> str:
        return args_hash(self.args)

    @property
    def is_awaiting(self) -> bool:
        return self.status == "awaiting"

    def is_expired(self, now: datetime) -> bool:
        if not self.expires_at:
            return False
        return datetime.fromisoformat(self.expires_at) <= now

    @classmethod
    def from_result(cls, result: ToolResult) -> PendingAction | None:
        """Build from a pending_confirmation tool result; None when the result is incomplete."""
        data = result.data
        if (
            not data.get("pending_action_id")
            or not data.get("confirm_token")
            or not data.get("tool")
        ):
            return None
        return cls(
            id=str(data["pending_action_id"]),
            tool=str(data["tool"]),
            args=dict(data.get("args") or {}),
            summary=str(data.get("summary") or result.message),
            token=str(data["confirm_token"]),
            expires_at=str(data.get("expires_at") or ""),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "tool": self.tool,
            "args": self.args,
            "args_hash": self.args_hash,
            "summary": self.summary,
            "token": self.token,
            "expires_at": self.expires_at,
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PendingAction:
        return cls(
            id=data["id"],
            tool=data["tool"],
            args=dict(data.get("args") or {}),
            summary=data.get("summary", ""),
            token=data.get("token", ""),
            expires_at=data.get("expires_at", ""),
            status=data.get("status", "awaiting"),
        )


@dataclass
class ConversationState:
    session_id: str
    customer_id: str
    session_date: str = ""  # simulated date, 'YYYY-MM-DD'
    turn_index: int = 0
    mode: Mode = Mode.IDLE
    intent: str = ""
    slots: dict[str, Any] = field(default_factory=dict)  # pet_id, service_type, date, ...
    missing_slots: list[str] = field(default_factory=list)
    pending_action: PendingAction | None = None
    completed_actions: list[dict[str, Any]] = field(default_factory=list)
    last_error: dict[str, Any] | None = None
    memory_candidates: list[dict[str, Any]] = field(default_factory=list)
    rolling_summary: str = ""
    history: list[dict[str, str]] = field(default_factory=list)  # verbatim {"role", "content"}
    token_ledger: list[dict[str, Any]] = field(default_factory=list)
    summarised_messages: int = 0  # how many history messages the rolling summary already covers
    later: str = ""  # what the customer still wants after the change that waits for the yes

    def transition(self, target: Mode) -> None:
        if target == self.mode:
            return
        if target not in ALLOWED_TRANSITIONS[self.mode]:
            raise IllegalTransition(f"{self.mode.value} -> {target.value} is not allowed")
        self.mode = target

    def advance(self, target: Mode) -> list[tuple[Mode, Mode]]:
        """Move to target along the shortest legal path; return the steps taken."""
        if target == self.mode:
            return []
        previous: dict[Mode, Mode | None] = {self.mode: None}
        queue = deque([self.mode])
        while queue and target not in previous:
            node = queue.popleft()
            for nxt in sorted(ALLOWED_TRANSITIONS[node], key=lambda m: m.value):
                if nxt not in previous:
                    previous[nxt] = node
                    queue.append(nxt)
        if target not in previous:
            raise IllegalTransition(f"no legal path from {self.mode.value} to {target.value}")
        path = [target]
        while previous[path[-1]] is not None:
            path.append(previous[path[-1]])  # type: ignore[arg-type]
        path.reverse()
        steps = list(zip(path[:-1], path[1:]))
        for _, step_target in steps:
            self.transition(step_target)
        return steps

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "customer_id": self.customer_id,
            "session_date": self.session_date,
            "turn_index": self.turn_index,
            "mode": self.mode.value,
            "intent": self.intent,
            "slots": self.slots,
            "missing_slots": self.missing_slots,
            "pending_action": self.pending_action.to_dict() if self.pending_action else None,
            "completed_actions": self.completed_actions,
            "last_error": self.last_error,
            "memory_candidates": self.memory_candidates,
            "rolling_summary": self.rolling_summary,
            "history": self.history,
            "token_ledger": self.token_ledger,
            "summarised_messages": self.summarised_messages,
            "later": self.later,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ConversationState:
        pending = data.get("pending_action")
        return cls(
            session_id=data["session_id"],
            customer_id=data["customer_id"],
            session_date=data.get("session_date", ""),
            turn_index=int(data.get("turn_index", 0)),
            mode=Mode(data.get("mode", "IDLE")),
            intent=data.get("intent", ""),
            slots=dict(data.get("slots") or {}),
            missing_slots=list(data.get("missing_slots") or []),
            pending_action=PendingAction.from_dict(pending) if pending else None,
            completed_actions=list(data.get("completed_actions") or []),
            last_error=data.get("last_error"),
            memory_candidates=list(data.get("memory_candidates") or []),
            rolling_summary=data.get("rolling_summary", ""),
            history=list(data.get("history") or []),
            token_ledger=list(data.get("token_ledger") or []),
            summarised_messages=int(data.get("summarised_messages", 0)),
            later=str(data.get("later", "")),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> ConversationState:
        return cls.from_dict(json.loads(text))


@runtime_checkable
class StateStore(Protocol):
    def load(self, customer_id: str, session_id: str) -> ConversationState: ...

    def save(self, state: ConversationState) -> None: ...

    def scrub_customer(self, customer_id: str, needles: Sequence[str]) -> int:
        """Remove every copy of the needles from the customer's saved sessions (forget pipeline).

        Returns the number of sessions that changed.
        """
        ...


def _matcher(needles: Sequence[str]) -> Callable[[object], bool] | None:
    words = [n.lower() for n in needles if n and n.strip()]
    if not words:
        return None

    def hit(value: object) -> bool:
        lowered = str(value).lower()
        return any(w in lowered for w in words)

    return hit


def find_mentions(state: ConversationState, needles: Sequence[str]) -> list[str]:
    """Where the needles still appear in the copies that the forget pipeline must clean."""
    hit = _matcher(needles)
    if hit is None:
        return []
    found = [f"history[{i}]" for i, h in enumerate(state.history) if hit(h.get("content", ""))]
    if state.rolling_summary and hit(state.rolling_summary):
        found.append("rolling_summary")
    found += [f"slots.{k}" for k, v in state.slots.items() if hit(v)]
    if state.later and hit(state.later):
        found.append("later")
    found += [
        f"memory_candidates[{i}]"
        for i, c in enumerate(state.memory_candidates)
        if hit((c.get("fact") or {}).get("value", ""))
    ]
    return found


def scrub_state(state: ConversationState, needles: Sequence[str]) -> bool:
    """Remove the needles from transcript lines, rolling summary, slots and memory proposals."""
    hit = _matcher(needles)
    if hit is None:
        return False
    changed = False
    history = [h for h in state.history if not hit(h.get("content", ""))]
    if len(history) != len(state.history):
        state.history, changed = history, True
        state.summarised_messages = min(state.summarised_messages, len(history))
    if state.rolling_summary and hit(state.rolling_summary):
        state.rolling_summary, changed = "", True  # rebuilt later from the remaining transcript
        state.summarised_messages = 0
    slots = {k: v for k, v in state.slots.items() if not hit(v)}
    if len(slots) != len(state.slots):
        state.slots, changed = slots, True
    if state.later and hit(state.later):
        state.later, changed = "", True
    proposals = [
        c for c in state.memory_candidates if not hit((c.get("fact") or {}).get("value", ""))
    ]
    if len(proposals) != len(state.memory_candidates):
        state.memory_candidates, changed = proposals, True
    return changed
