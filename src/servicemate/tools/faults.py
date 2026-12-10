"""Fault injection for the failure and restart tests (Task 3(d)).

FaultInjector wraps any ToolRegistry. Faults are scheduled by test code or drawn from a seeded random
generator, so a run can be repeated exactly. Three kinds:

  before  the call fails with an error code and the tool never runs (a timeout before the write)
  lost    the confirmed write runs and commits, but the caller sees TIMEOUT (the reply was lost)
  crash   the confirmed write commits, then SimulatedCrash is raised (the process died)

After 'lost' and 'crash' the customer must not be told the change failed, and a retry with the same
confirmation must not book twice: that is what the idempotency table is for.
"""

from __future__ import annotations

import random
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from servicemate.tools.registry import CallContext, ErrorCode, ToolRegistry, ToolResult, ToolSpec


class SimulatedCrash(RuntimeError):
    """Raised after a confirmed write committed, standing in for a killed process."""


@dataclass(frozen=True)
class Injected:
    tool: str
    kind: str  # before | lost | crash
    code: str


class FaultInjector:
    def __init__(
        self,
        inner: ToolRegistry,
        *,
        seed: int = 0,
        rates: Mapping[str, float] | None = None,
        lost_rates: Mapping[str, float] | None = None,
        codes: tuple[ErrorCode, ...] = (ErrorCode.TIMEOUT, ErrorCode.DB_LOCKED),
    ) -> None:
        self.inner = inner
        self._rng = random.Random(seed)
        self._rates = dict(rates or {})
        self._lost_rates = dict(lost_rates or {})
        self._codes = codes
        self._scheduled: dict[str, list[Injected]] = {}
        self.injected: list[Injected] = []

    # -- scheduling ------------------------------------------------------------
    def fail_next(self, tool: str, code: ErrorCode | str, times: int = 1) -> None:
        value = code.value if isinstance(code, ErrorCode) else str(code)
        self._scheduled.setdefault(tool, []).extend([Injected(tool, "before", value)] * times)

    def lose_next_response(self, tool: str, times: int = 1) -> None:
        self._scheduled.setdefault(tool, []).extend(
            [Injected(tool, "lost", ErrorCode.TIMEOUT.value)] * times
        )

    def crash_next(self, tool: str, times: int = 1) -> None:
        self._scheduled.setdefault(tool, []).extend([Injected(tool, "crash", "CRASH")] * times)

    # -- registry ----------------------------------------------------------------
    def specs(self, intent: str | None = None) -> list[ToolSpec]:
        return self.inner.specs(intent)

    def call(self, name: str, args: dict[str, Any], ctx: CallContext) -> ToolResult:
        fault = self._next(name, args)
        if fault is None:
            return self.inner.call(name, args, ctx)
        self.injected.append(fault)
        if fault.kind == "before":
            return ToolResult.error(fault.code, "injected fault")
        result = self.inner.call(name, args, ctx)  # the write really happens
        if fault.kind == "crash":
            raise SimulatedCrash(f"{name} committed, then the process died")
        if result.is_error:
            return result
        return ToolResult.error(fault.code, "injected fault: the reply was lost")

    def _next(self, name: str, args: Any) -> Injected | None:
        confirmed = isinstance(args, dict) and "confirm_token" in args
        queue = self._scheduled.get(name)
        if queue:
            wanted = queue[0]
            if wanted.kind == "before" or confirmed:  # lost and crash only hit a confirmed write
                return queue.pop(0)
        if self._rng.random() < self._rates.get(name, 0.0):
            return Injected(name, "before", self._rng.choice(self._codes).value)
        if confirmed and self._rng.random() < self._lost_rates.get(name, 0.0):
            return Injected(name, "lost", ErrorCode.TIMEOUT.value)
        return None
