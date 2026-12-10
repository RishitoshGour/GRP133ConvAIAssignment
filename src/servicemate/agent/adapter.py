"""Error adaptation: what the ReAct loop does after a tool error instead of repeating the call.

Table from the roadmap (Task 3(b)). Adaptations are one of:
  hint       put guidance into the next observation and let the model choose the next step
  auto_call  run a read tool in code (for example check_slots again) and show its result
  retry      repeat the same call once after a short wait (safe for writes: same token, idempotent)
  stop       end the turn with a truthful message
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from servicemate.agent.messages import honest_failure
from servicemate.agent.types import ToolCall, ToolCallRecord
from servicemate.tools.registry import STATUS_OK, ErrorCode


@dataclass
class Adaptation:
    action: str  # hint | auto_call | retry | stop
    hint: str = ""
    auto_call: ToolCall | None = None
    wait_s: float = 0.0
    reply: str = ""


class ErrorAdapter:
    def __init__(self, retry_wait_s: float = 0.5) -> None:
        self.retry_wait_s = retry_wait_s

    def adapt(
        self,
        code: str,
        call: ToolCall,
        history: Sequence[ToolCallRecord],
        *,
        message: str = "",
        retried: bool = False,
        corrections: int = 0,
    ) -> Adaptation:
        if code == ErrorCode.SLOT_TAKEN:
            earlier = next(
                (r for r in reversed(history) if r.tool == "check_slots" and r.status == STATUS_OK),
                None,
            )
            hint = "That slot is no longer free. Offer the customer two of the new slots and ask which one."
            if earlier is not None:
                return Adaptation("auto_call", hint, ToolCall("check_slots", dict(earlier.args)))
            return Adaptation(
                "hint", hint + " First call check_slots for the same day to get fresh slots."
            )
        if code in (ErrorCode.PET_NOT_FOUND, ErrorCode.NOT_OWNED):
            return Adaptation(
                "auto_call",
                "Ask which of the customer's own pets is meant. Never guess a pet id.",
                ToolCall("list_pets", {}),
            )
        if code in (ErrorCode.PAST_DATE, ErrorCode.CLOSED_DAY):
            return Adaptation(
                "hint",
                "Explain the rule (no past dates, the centre has closed days) and ask for a new date.",
            )
        if code == ErrorCode.ONE_BOOKING_PER_PET_DAY:
            return Adaptation(
                "auto_call",
                "Show the existing booking and offer to reschedule it.",
                ToolCall("list_bookings", {"status": "upcoming"}),
            )
        if code == ErrorCode.VACCINATION_REQUIRED:
            return Adaptation(
                "hint",
                "Explain that the centre needs a valid vaccination record and refer the customer to "
                "centre staff. Give no veterinary advice.",
            )
        if code in (ErrorCode.TIMEOUT, ErrorCode.DB_LOCKED):
            if not retried:
                return Adaptation("retry", wait_s=self.retry_wait_s)
            return Adaptation("stop", reply=honest_failure(code, message))
        if code == ErrorCode.INVALID_ARGS:
            if corrections < 1:
                return Adaptation(
                    "hint",
                    f"The arguments were rejected: {message}. Fix them once; if a detail is missing, ask the customer.",
                )
            return Adaptation("stop", reply=honest_failure(code, message))
        if code == ErrorCode.UNKNOWN_TOOL:
            return Adaptation("hint", "Use only the tools listed above.")
        return Adaptation("stop", reply=honest_failure(code, message))
