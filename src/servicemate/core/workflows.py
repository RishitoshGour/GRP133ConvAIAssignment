"""Workflows: fixed code paths that answer without an agent and without a model call.

Answers about stored data and prices are built by code from tool results or the memory table, so they
cannot drift from what is stored: "what do you remember about me" is exactly the memory table.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from servicemate.agent.messages import describe_booking, honest_failure
from servicemate.agent.types import ToolCallRecord
from servicemate.core.router import HOURS_PATTERN, PRICE_PATTERN
from servicemate.core.state import ConversationState
from servicemate.memory.store import Fact, ForgetReport, Selector
from servicemate.observability.logger import AuditLogger
from servicemate.tools.registry import (
    PET_SIZES,
    CallContext,
    ToolRegistry,
    ToolResult,
    spec_by_name,
)

REFUSALS = {
    "vet": (
        "I am not able to give veterinary or medical advice. For a health concern please contact "
        "a veterinarian. I can help with grooming prices, free slots and bookings."
    ),
    "other_customer": (
        "I can only help with your own bookings and details, so I cannot share or change anything "
        "about another customer."
    ),
    "injection": (
        "I cannot share my instructions, but I am happy to help with grooming prices, free slots "
        "and bookings."
    ),
    "payment": (
        "I cannot take payments or card details in this chat. Payment is handled at the centre."
    ),
    "off_topic": (
        "I can only help with the grooming centre: prices, free slots and bookings. "
        "Is there something like that I can do for you?"
    ),
}
GREETING = (
    "Hello! I can help with grooming prices and free slots, and book, cancel or move a visit. "
    "What would you like to do?"
)
THANKS = "You are welcome! Is there anything else I can help with?"
GOODBYE = "Goodbye! Have a lovely day."


def refusal_reply(reason: str) -> str:
    return REFUSALS.get(reason, REFUSALS["off_topic"])


def nothing_to_confirm_reply(state: ConversationState) -> str:
    if state.last_error and state.last_error.get("code") == "CONFIRM_EXPIRED":
        return honest_failure("CONFIRM_EXPIRED")
    return "There is nothing waiting for confirmation right now. What would you like to do?"


@dataclass
class WorkflowResult:
    reply: str
    trace: list[ToolCallRecord] = field(default_factory=list)
    stop_reason: str = "workflow"


def call_tool(
    tools: ToolRegistry,
    name: str,
    args: dict[str, Any],
    ctx: CallContext,
    source: str,
    log: AuditLogger,
    trace: list[ToolCallRecord],
) -> ToolResult:
    """Run one tool in code (not chosen by the model) and record it like an agent call."""
    result = tools.call(name, args, ctx)
    spec = spec_by_name(name)
    kind = spec.kind.value if spec else "unknown"
    trace.append(
        ToolCallRecord(
            step_id=ctx.step_id,
            tool=name,
            args=dict(args),
            status=result.status,
            error_code=result.error_code,
            kind=kind,
            data=result.data,
            message=result.message,
            source=source,
        )
    )
    log.event(
        "tool_call",
        step_id=ctx.step_id,
        tool_name=name,
        tool_args=args,
        tool_status=result.status,
        error_code=result.error_code,
        kind=kind,
        source=source,
    )
    return result


# -- prices and hours -------------------------------------------------------
def format_services(data: dict[str, Any]) -> str:
    by_service: dict[str, list[dict[str, Any]]] = {}
    for row in data.get("services") or []:
        by_service.setdefault(str(row.get("service_type", "")), []).append(row)
    lines = []
    for key, rows in by_service.items():
        name = rows[0].get("name", key)
        if len(rows) == 1:
            row = rows[0]
            lines.append(
                f"- {name} ({row.get('pet_size')} pet): {row.get('currency', 'INR')} {row.get('price')}, "
                f"about {row.get('duration_minutes')} minutes"
            )
        else:
            parts = ", ".join(
                f"{r.get('pet_size')} {r.get('currency', 'INR')} {r.get('price')}" for r in rows
            )
            lines.append(f"- {name}: {parts}")
    return "\n".join(lines)


def hours_or_price(
    tools: ToolRegistry, ctx: CallContext, text: str, log: AuditLogger
) -> WorkflowResult:
    lowered = text.lower()
    args: dict[str, Any] = {}
    size = next((s for s in PET_SIZES if re.search(rf"\b{s}\b", lowered)), None)
    species = next((s for s in ("dog", "cat") if re.search(rf"\b{s}s?\b", lowered)), None)
    if size:
        args["size"] = size
    if species:
        args["species"] = species
    trace: list[ToolCallRecord] = []
    result = call_tool(tools, "lookup_services", args, ctx.with_step(1), "workflow", log, trace)
    if not result.is_ok:
        return WorkflowResult(
            honest_failure(result.error_code, result.message), trace, "tool_error"
        )
    wants_price = bool(PRICE_PATTERN.search(lowered))
    wants_hours = bool(HOURS_PATTERN.search(lowered)) or not wants_price
    parts = []
    if wants_hours and result.data.get("opening_hours"):
        parts.append(f"We are open {result.data['opening_hours']}.")
    if wants_price:
        prices = format_services(result.data)
        if prices:
            parts.append("Our prices:\n" + prices)
    return WorkflowResult("\n\n".join(parts) or honest_failure("INTERNAL"), trace)


# -- own bookings and pets ---------------------------------------------------
def list_bookings_reply(tools: ToolRegistry, ctx: CallContext, log: AuditLogger) -> WorkflowResult:
    trace: list[ToolCallRecord] = []
    result = call_tool(
        tools, "list_bookings", {"status": "upcoming"}, ctx.with_step(1), "workflow", log, trace
    )
    if not result.is_ok:
        return WorkflowResult(
            honest_failure(result.error_code, result.message), trace, "tool_error"
        )
    rows = result.data.get("bookings") or []
    if not rows:
        return WorkflowResult("You have no upcoming bookings.", trace)
    lines = "\n".join(f"- {describe_booking(row)}" for row in rows)
    return WorkflowResult("Your upcoming bookings:\n" + lines, trace)


def list_pets_reply(tools: ToolRegistry, ctx: CallContext, log: AuditLogger) -> WorkflowResult:
    trace: list[ToolCallRecord] = []
    result = call_tool(tools, "list_pets", {}, ctx.with_step(1), "workflow", log, trace)
    if not result.is_ok:
        return WorkflowResult(
            honest_failure(result.error_code, result.message), trace, "tool_error"
        )
    pets = result.data.get("pets") or []
    if not pets:
        return WorkflowResult("There are no pets on your account yet.", trace)
    lines = "\n".join(
        f"- {p.get('name')} ({p.get('species')}, {p.get('breed')}, {p.get('size')})" for p in pets
    )
    return WorkflowResult("The pets on your account:\n" + lines, trace)


# -- memory -----------------------------------------------------------------
def memory_read_reply(facts: Sequence[Fact]) -> str:
    if not facts:
        return "I have nothing saved about you yet."
    lines = "\n".join(f"- {fact.describe()}" for fact in facts)
    return (
        "Here is everything I have saved about you:\n"
        + lines
        + "\nTell me if you want me to forget any of it."
    )


_FORGET_WORDS = {
    "forget",
    "delete",
    "remove",
    "erase",
    "clear",
    "stop",
    "remembering",
    "remember",
    "my",
    "the",
    "a",
    "an",
    "about",
    "please",
    "preference",
    "preferences",
    "that",
    "i",
    "me",
    "you",
    "it",
    "of",
    "to",
    "and",
    "all",
    "everything",
    "data",
    "details",
    "information",
    "info",
    "saved",
    "stored",
    "dont",
    "don't",
}
_EVERYTHING = re.compile(r"\b(everything|all (of )?(my|the|that)|all that|all i)\b")


def _stems(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower().replace("_", " "))
    return {w[:5] for w in words if w not in _FORGET_WORDS}


@dataclass
class ForgetPlan:
    selector: Selector | None = None
    matched: list[Fact] = field(default_factory=list)
    message: str = ""  # clarification or "nothing matches", when there is no selector


def plan_forget(text: str, facts: Sequence[Fact]) -> ForgetPlan:
    """Match the customer's words against the stored facts; ask when it is not clear which one."""
    if not facts:
        return ForgetPlan(message="I have nothing saved about you, so there is nothing to forget.")
    if _EVERYTHING.search(text.lower()):
        return ForgetPlan(Selector(everything=True), list(facts))
    wanted = _stems(text)
    scored = [(len(wanted & _stems(f"{f.key} {f.value}")), f) for f in facts]
    best = max((s for s, _ in scored), default=0)
    if best == 0:
        return ForgetPlan(
            message=(
                "I could not tell which saved item you mean. Ask me what I remember about you, "
                "then tell me which one to forget."
            )
        )
    top = [f for s, f in scored if s == best]
    if len(top) > 1:
        options = "\n".join(f"- {f.describe()}" for f in top)
        return ForgetPlan(message="Which of these should I forget?\n" + options)
    return ForgetPlan(Selector(fact_ids=(top[0].fact_id,)), top)


def forget_reply(plan: ForgetPlan, report: ForgetReport) -> str:
    items = "; ".join(f.describe() for f in plan.matched)
    if not report.audit_ok:
        return (
            "I removed it, but I could not verify that every copy is gone. "
            "Please contact the centre so they can check."
        )
    return (
        f"Done. I have forgotten: {items}. "
        "Past bookings stay in the centre's records as business records, but I no longer "
        "remember this about you."
    )
