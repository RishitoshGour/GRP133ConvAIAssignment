"""Tool contract (C1): specifications, results, error codes and the registry protocol.

Implemented for real by M2 (db/ and tools/grooming.py); tests use testing.fakes.FakeToolRegistry.
Rules every implementation follows:

* customer_id never comes from model output. The registry uses CallContext.customer_id and answers
  NOT_OWNED when a record belongs to someone else.
* Write tools are two-phase. A call without confirm_token only creates a pending action and returns
  status "pending_confirmation"; a call with the matching confirm_token executes it exactly once.
  Presenting the same token again returns status "already_done" with the stored result.
* Datetimes are naive local datetimes; dates are 'YYYY-MM-DD' strings.

Data shapes of successful results (data field):
  lookup_services -> {"services": [{"service_type", "name", "pet_size", "price", "currency",
                      "duration_minutes"}], "opening_hours": str}
  list_pets       -> {"pets": [{"pet_id", "name", "species", "breed", "size", "vaccinated"}]}
  check_slots     -> {"date", "slots": [{"slot_id", "date", "start", "end", "groomer"}]}  (max 5)
  list_bookings   -> {"bookings": [{"booking_id", "pet_id", "pet_name", "service_type", "date",
                      "start", "groomer", "status"}]}
  book_grooming / reschedule_booking / cancel_booking -> {"booking": {... same keys ...}}
Pending result data: {"pending_action_id", "confirm_token", "tool", "args", "summary", "expires_at"}.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace
from datetime import date
from enum import Enum
from typing import Any, Protocol, runtime_checkable


class ToolKind(str, Enum):
    READ = "read"
    WRITE = "write"


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    kind: ToolKind
    params: dict[str, str]  # argument name -> short meaning shown to the model
    required: tuple[str, ...] = ()


class ErrorCode(str, Enum):
    SLOT_TAKEN = "SLOT_TAKEN"
    PET_NOT_FOUND = "PET_NOT_FOUND"
    NOT_OWNED = "NOT_OWNED"
    PAST_DATE = "PAST_DATE"
    CLOSED_DAY = "CLOSED_DAY"
    ONE_BOOKING_PER_PET_DAY = "ONE_BOOKING_PER_PET_DAY"
    VACCINATION_REQUIRED = "VACCINATION_REQUIRED"
    DURATION_MISMATCH = "DURATION_MISMATCH"
    BOOKING_NOT_FOUND = "BOOKING_NOT_FOUND"
    NOT_UPCOMING = "NOT_UPCOMING"
    INVALID_ARGS = "INVALID_ARGS"
    UNKNOWN_TOOL = "UNKNOWN_TOOL"
    CONFIRM_INVALID = "CONFIRM_INVALID"
    CONFIRM_EXPIRED = "CONFIRM_EXPIRED"
    TIMEOUT = "TIMEOUT"
    DB_LOCKED = "DB_LOCKED"
    INTERNAL = "INTERNAL"


STATUS_OK = "ok"
STATUS_ERROR = "error"
STATUS_PENDING = "pending_confirmation"
STATUS_ALREADY_DONE = "already_done"


@dataclass
class ToolResult:
    status: str
    data: dict[str, Any] = field(default_factory=dict)
    error_code: str = ""
    message: str = ""

    @classmethod
    def ok(cls, data: dict[str, Any] | None = None, message: str = "") -> ToolResult:
        return cls(STATUS_OK, dict(data or {}), message=message)

    @classmethod
    def error(cls, code: ErrorCode | str, message: str = "") -> ToolResult:
        value = code.value if isinstance(code, ErrorCode) else str(code)
        return cls(STATUS_ERROR, error_code=value, message=message)

    @classmethod
    def pending(
        cls,
        *,
        pending_action_id: str,
        confirm_token: str,
        tool: str,
        args: dict[str, Any],
        summary: str,
        expires_at: str,
    ) -> ToolResult:
        data = {
            "pending_action_id": pending_action_id,
            "confirm_token": confirm_token,
            "tool": tool,
            "args": dict(args),
            "summary": summary,
            "expires_at": expires_at,
        }
        return cls(STATUS_PENDING, data, message=summary)

    @classmethod
    def already_done(cls, data: dict[str, Any] | None = None, message: str = "") -> ToolResult:
        return cls(STATUS_ALREADY_DONE, dict(data or {}), message=message)

    @property
    def is_ok(self) -> bool:
        return self.status == STATUS_OK

    @property
    def is_error(self) -> bool:
        return self.status == STATUS_ERROR

    @property
    def is_pending(self) -> bool:
        return self.status == STATUS_PENDING

    @property
    def is_already_done(self) -> bool:
        return self.status == STATUS_ALREADY_DONE


@dataclass(frozen=True)
class CallContext:
    customer_id: str
    session_id: str
    session_date: date
    turn_id: int = 0
    step_id: int = 0
    run_id: str = ""

    def with_step(self, step_id: int) -> CallContext:
        return replace(self, step_id=step_id)


@runtime_checkable
class ToolRegistry(Protocol):
    def specs(self, intent: str | None = None) -> list[ToolSpec]: ...

    def call(self, name: str, args: dict[str, Any], ctx: CallContext) -> ToolResult: ...


def canonical_args(args: dict[str, Any]) -> str:
    """Stable JSON text of tool arguments; the basis of idempotency keys and confirm tokens."""
    return json.dumps(args, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)


def args_hash(args: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_args(args).encode("utf-8")).hexdigest()[:12]


SERVICE_TYPES = ("bath", "full_groom", "nail_trim", "de_shedding")
PET_SIZES = ("small", "medium", "large")
TIME_WINDOWS = ("morning", "afternoon")
BOOKING_STATUSES = ("upcoming", "past", "cancelled", "all")

_SERVICE_HINT = "|".join(SERVICE_TYPES)

TOOL_SPECS: tuple[ToolSpec, ...] = (
    ToolSpec(
        "lookup_services",
        "price list, durations and opening hours",
        ToolKind.READ,
        {"species": "dog|cat", "size": "|".join(PET_SIZES)},
    ),
    ToolSpec(
        "list_pets",
        "the current customer's own pets",
        ToolKind.READ,
        {},
    ),
    ToolSpec(
        "check_slots",
        "free slots on one day (max 5)",
        ToolKind.READ,
        {
            "date": "YYYY-MM-DD",
            "service_type": _SERVICE_HINT,
            "pet_id": "id from list_pets",
            "groomer": "name",
            "time_window": "|".join(TIME_WINDOWS),
        },
        required=("date", "service_type"),
    ),
    ToolSpec(
        "list_bookings",
        "the customer's own bookings",
        ToolKind.READ,
        {"status": "|".join(BOOKING_STATUSES) + " (default upcoming)", "from_date": "YYYY-MM-DD"},
    ),
    ToolSpec(
        "book_grooming",
        "propose a booking; the customer must confirm",
        ToolKind.WRITE,
        {
            "pet_id": "id from list_pets",
            "service_type": _SERVICE_HINT,
            "slot_id": "from check_slots",
        },
        required=("pet_id", "service_type", "slot_id"),
    ),
    ToolSpec(
        "cancel_booking",
        "propose cancelling an upcoming booking; the customer must confirm",
        ToolKind.WRITE,
        {"booking_id": "id from list_bookings"},
        required=("booking_id",),
    ),
    ToolSpec(
        "reschedule_booking",
        "propose moving a booking to another slot; the customer must confirm",
        ToolKind.WRITE,
        {"booking_id": "id from list_bookings", "new_slot_id": "from check_slots"},
        required=("booking_id", "new_slot_id"),
    ),
)

INTENT_TOOLS: dict[str, tuple[str, ...]] = {
    "price_or_hours": ("lookup_services",),
    "check_slots": ("list_pets", "lookup_services", "check_slots"),
    "book": ("list_pets", "lookup_services", "check_slots", "book_grooming"),
    "list_bookings": ("list_bookings",),
    "cancel": ("list_bookings", "cancel_booking"),
    "reschedule": ("list_bookings", "check_slots", "reschedule_booking"),
}


def spec_by_name(name: str) -> ToolSpec | None:
    for spec in TOOL_SPECS:
        if spec.name == name:
            return spec
    return None


def specs_for_intent(intent: str | None) -> list[ToolSpec]:
    """Tools needed for an intent (smaller prompt); unknown or empty intent returns all tools."""
    names = INTENT_TOOLS.get(intent or "")
    if not names:
        return list(TOOL_SPECS)
    return [spec for spec in TOOL_SPECS if spec.name in names]
