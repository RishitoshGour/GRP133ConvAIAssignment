"""Conversation manager: runs one customer turn end to end and persists the state.

Turn: load state and memory -> route -> workflow | confirmation | agent -> verify the reply -> save.
The manager owns everything that must not depend on the model: the confirmation of writes (a write
only runs after an explicit yes bound to the pending action, with a read-back before success is
claimed), consent before saving a preference, forgetting, expiry, and the state machine.
"""

from __future__ import annotations

import inspect
import time
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Callable

from servicemate.agent import messages
from servicemate.agent.schema import TurnUnderstanding, canonical_intent, normalise_entities
from servicemate.agent.types import Agent, AgentRequest, AgentResult, ToolCallRecord
from servicemate.checks.verifier import ClaimVerifier, PassThroughVerifier
from servicemate.clock import Clock
from servicemate.core import workflows as wf
from servicemate.core.router import IntentRouter, Route
from servicemate.core.shortterm import S1Window, ShortTermStrategy
from servicemate.core.state import (
    ConversationState,
    IllegalTransition,
    Mode,
    PendingAction,
    StateStore,
    scrub_state,
)
from servicemate.llm.client import Message
from servicemate.memory.forget import forget_needles
from servicemate.memory.store import Fact, MemoryStore
from servicemate.observability.logger import AuditLogger, BoundLogger
from servicemate.tools.registry import CallContext, ErrorCode, ToolKind, ToolRegistry, ToolResult


@dataclass
class ManagerConfig:
    agent: str = "react"  # key in the agents mapping: react | baseline
    recent_turn_pairs: int = 3
    memory_tokens: int = 300
    read_back: bool = True  # verify every confirmed write with a read tool before claiming success
    tool_agent_steps: int = 3  # step limit for the single-read-tool pattern
    retry_wait_s: float = 0.5
    fast_path: bool = (
        True  # False: the agent also handles refusals, workflows and single-tool questions
    )
    tool_pruning: bool = True  # False: the agent sees every tool, not only the intent's tools


@dataclass
class TurnResult:
    reply: str
    route: str
    intent: str
    stop_reason: str
    mode: str
    llm_calls: int = 0
    tool_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    pending_action: PendingAction | None = None
    tool_trace: list[ToolCallRecord] = field(default_factory=list)
    understanding: TurnUnderstanding | None = (
        None  # intent, entities and missing details of the turn
    )


@dataclass
class _Outcome:
    reply: str
    stop_reason: str
    trace: list[ToolCallRecord] = field(default_factory=list)
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    forgotten: list[str] = field(
        default_factory=list
    )  # values that must stay out of the transcript
    understanding: TurnUnderstanding | None = None


class ConversationManager:
    def __init__(
        self,
        *,
        tools: ToolRegistry,
        state_store: StateStore,
        memory: MemoryStore,
        agents: Mapping[str, Agent],
        logger: AuditLogger,
        clock: Clock,
        router: IntentRouter | None = None,
        verifier: ClaimVerifier | None = None,
        config: ManagerConfig | None = None,
        run_id: str = "",
        sleep: Callable[[float], None] = time.sleep,
        short_term: ShortTermStrategy | None = None,
        auditor: Any = None,
    ) -> None:
        self._tools = tools
        self._states = state_store
        self._memory = memory
        self._agents = dict(agents)
        self._logger = logger
        self._clock = clock
        self._router = router or IntentRouter()
        self._verifier = verifier or PassThroughVerifier()
        try:  # a verifier of the old kind has no `source` argument
            self._verifier_source = "source" in inspect.signature(self._verifier.verify).parameters
        except (TypeError, ValueError):
            self._verifier_source = False
        self._cfg = config or ManagerConfig()
        self._short: ShortTermStrategy = short_term or S1Window(self._cfg.recent_turn_pairs)
        self._auditor = auditor  # a ForgetAuditor; None checks only what the stores report
        self._run_id = run_id
        self._sleep = sleep
        if self._cfg.agent not in self._agents:
            raise ValueError(f"no agent named '{self._cfg.agent}' (have {sorted(self._agents)})")

    # ------------------------------------------------------------------ turn
    def handle_turn(self, customer_id: str, session_id: str, user_text: str) -> TurnResult:
        state = self._states.load(customer_id, session_id)
        now = self._clock.now()
        state.session_date = now.date().isoformat()
        state.turn_index += 1
        ctx = CallContext(customer_id, session_id, now.date(), state.turn_index, 0, self._run_id)
        log = BoundLogger(
            self._logger,
            run_id=self._run_id,
            session_id=session_id,
            turn_id=state.turn_index,
            customer_id=customer_id,
        )
        text = user_text.strip()

        self._expire_pending(state, now, log)
        route = self._router.route(text, state)
        if not self._cfg.fast_path:
            route = self._without_fast_path(route)
        shown = text
        if route.handler == "memory_forget":
            shown = "[request to forget a saved item]"
        elif route.kind == "refuse" and route.handler == "payment":
            shown = "[payment details removed]"  # a card number is never kept, not in the log, not in the state
        log.event(
            "route_decision",
            route=route.kind,
            intent=route.intent,
            reason=route.reason,
            handler=route.handler,
            answer=route.answer,
            user_text=shown,
        )
        if route.kind != "consent":
            self._drop_unanswered_proposals(state, log)
        if route.during_pending and route.kind in ("agent", "tool"):
            self._invalidate_pending(state, log)  # the customer changed or added something

        outcome = self._dispatch(route, text, state, ctx, log)
        reply = outcome.reply
        pending = state.pending_action
        if (
            route.during_pending
            and route.kind in ("workflow", "refuse")
            and pending
            and pending.is_awaiting
        ):
            reply += f"\n\nI am still waiting for your yes or no on: {pending.summary}."
        reply = self._ask_consent(state, reply, log)
        if self._verifier_source:
            # only text that the model wrote is checked: the rest is built by code from tool results
            drafted_by = (
                "model"
                if route.kind in ("agent", "tool") and outcome.stop_reason == "final"
                else "code"
            )
            reply = self._verifier.verify(reply, outcome.trace, state, ctx, source=drafted_by)  # type: ignore[call-arg]
        else:
            reply = self._verifier.verify(reply, outcome.trace, state, ctx)

        if outcome.forgotten:  # keep the forgotten value out of the saved transcript
            scrub_state(state, outcome.forgotten)
            state.history += [
                {"role": "user", "content": "(asked to forget a saved item)"},
                {"role": "assistant", "content": "(confirmed that a saved item was forgotten)"},
            ]
        else:
            state.history += [
                {"role": "user", "content": shown},
                {"role": "assistant", "content": reply},
            ]
        usage = self._short.after_turn(state, log)  # S2: refresh the rolling summary
        state.token_ledger.append(
            {
                "turn": state.turn_index,
                "route": route.kind,
                "llm_calls": outcome.llm_calls + usage.llm_calls,
                "prompt_tokens": outcome.prompt_tokens + usage.prompt_tokens,
                "completion_tokens": outcome.completion_tokens + usage.completion_tokens,
                "summary_calls": usage.llm_calls,
            }
        )
        self._states.save(state)
        understood = outcome.understanding or TurnUnderstanding(
            intent=canonical_intent(route.intent)
        )
        log.event(
            "turn_end",
            route=route.kind,
            intent=route.intent,
            understood_intent=understood.intent,
            entity_keys=sorted(understood.entities),
            missing=list(understood.missing),
            stop_reason=outcome.stop_reason,
            mode=state.mode.value,
            llm_calls=outcome.llm_calls + usage.llm_calls,
            tool_calls=len(outcome.trace),
            prompt_tokens=outcome.prompt_tokens + usage.prompt_tokens,
            completion_tokens=outcome.completion_tokens + usage.completion_tokens,
            reply="[forget confirmation]" if outcome.forgotten else reply,
        )
        return TurnResult(
            reply=reply,
            route=route.kind,
            intent=route.intent,
            stop_reason=outcome.stop_reason,
            mode=state.mode.value,
            llm_calls=outcome.llm_calls + usage.llm_calls,
            tool_calls=len(outcome.trace),
            prompt_tokens=outcome.prompt_tokens + usage.prompt_tokens,
            completion_tokens=outcome.completion_tokens + usage.completion_tokens,
            pending_action=state.pending_action if state.pending_action else None,
            tool_trace=outcome.trace,
            understanding=understood,
        )

    def run_session(
        self,
        customer_id: str,
        session_id: str,
        read_line: Callable[[], str | None],
        write_line: Callable[[str], None],
    ) -> int:
        """Read customer lines until end of input or /quit; return the number of turns handled."""
        turns = 0
        while True:
            try:
                line = read_line()
            except EOFError:
                break
            if line is None:
                break
            line = line.strip()
            if not line:
                continue
            if line.lower() in ("/quit", "/exit", "quit", "exit"):
                break
            write_line(self.handle_turn(customer_id, session_id, line).reply)
            turns += 1
        return turns

    # -------------------------------------------------------------- dispatch
    @staticmethod
    def _without_fast_path(route: Route) -> Route:
        """Ablation for the optimisation experiment: the agent answers what the fast path answers in code."""
        code_only = {
            "memory_read",
            "memory_forget",
            "nothing_to_confirm",
        }  # the agent has no tool for these
        if route.kind in ("refuse", "tool") or (
            route.kind == "workflow" and route.handler not in code_only
        ):
            return Route("agent", "", "fast path off", during_pending=route.during_pending)
        return route

    def _dispatch(
        self, route: Route, text: str, state: ConversationState, ctx: CallContext, log: BoundLogger
    ) -> _Outcome:
        if route.kind == "refuse":
            return _Outcome(wf.refusal_reply(route.handler), "refused")
        if route.kind == "workflow":
            return self._workflow(route, text, state, ctx, log)
        if route.kind == "confirm":
            return self._confirm(route.answer, state, ctx, log)
        if route.kind == "consent":
            return self._consent(route.answer, state, ctx, log)
        return self._agent_turn(route, text, state, ctx, log)

    def _workflow(
        self, route: Route, text: str, state: ConversationState, ctx: CallContext, log: BoundLogger
    ) -> _Outcome:
        handler = route.handler
        if handler == "memory_read":
            facts = self._memory.list_all(ctx.customer_id)
            log.event("memory_op", op="list", count=len(facts))
            return _Outcome(wf.memory_read_reply(facts), "workflow")
        if handler == "memory_forget":
            return self._forget(text, state, ctx, log)
        if handler == "greeting":
            return _Outcome(wf.GREETING, "workflow")
        if handler == "thanks":
            return _Outcome(wf.THANKS, "workflow")
        if handler == "goodbye":
            return _Outcome(wf.GOODBYE, "workflow")
        if handler == "drop_later":
            state.later = ""
            return _Outcome(
                "Okay, I will leave that for now. Anything else I can help with?", "workflow"
            )
        if handler == "nothing_to_confirm":
            reply = wf.nothing_to_confirm_reply(state)
            state.last_error = None  # an expiry is reported once
            return _Outcome(reply, "workflow")
        if handler == "hours_or_price":
            result = wf.hours_or_price(self._tools, ctx, text, log)
        elif handler == "list_bookings":
            result = wf.list_bookings_reply(self._tools, ctx, log)
        elif handler == "list_pets":
            result = wf.list_pets_reply(self._tools, ctx, log)
        else:
            raise ValueError(f"unknown workflow handler: {handler}")
        return _Outcome(result.reply, result.stop_reason, result.trace)

    # ----------------------------------------------------------------- agent
    def _agent_turn(
        self, route: Route, text: str, state: ConversationState, ctx: CallContext, log: BoundLogger
    ) -> _Outcome:
        if route.handler == "continue":  # the customer said yes to the ask that was left over
            text, state.later = state.later or text, ""
        facts = self._memory.retrieve(ctx.customer_id, text, self._cfg.memory_tokens)
        log.event("memory_op", op="retrieve", fact_ids=[f.fact_id for f in facts], count=len(facts))
        allowed: tuple[str, ...] | None = None
        steps: int | None = None
        if route.kind == "tool":
            allowed = tuple(s.name for s in self._tools.specs(None) if s.kind is ToolKind.READ)
            steps = self._cfg.tool_agent_steps
        request = AgentRequest(
            user_text=text,
            state=state,
            ctx=ctx,
            facts=facts,
            recent_turns=self._recent(state),
            intent=route.intent if route.kind == "agent" and self._cfg.tool_pruning else "",
            allowed_tools=allowed,
            max_steps=steps,
        )
        result = self._agents[self._cfg.agent].run(request)
        self._apply(state, result, route, ctx, log)
        understanding = TurnUnderstanding(
            intent=result.intent or canonical_intent(route.intent),
            entities=normalise_entities(result.slots_update),
            missing=tuple(result.missing or ()),
        )
        return _Outcome(
            result.reply,
            result.stop_reason,
            result.tool_trace,
            result.llm_calls,
            result.prompt_tokens,
            result.completion_tokens,
            understanding=understanding,
        )

    def _apply(
        self,
        state: ConversationState,
        result: AgentResult,
        route: Route,
        ctx: CallContext,
        log: BoundLogger,
    ) -> None:
        state.intent = route.intent
        state.later = (
            result.later
        )  # belongs to the latest proposal; empty when nothing is left over
        state.slots.update(result.slots_update)
        if result.missing is not None:
            state.missing_slots = result.missing
        state.last_error = result.last_error
        if result.pending_action:
            state.pending_action = result.pending_action
            self._advance(state, Mode.AWAITING_CONFIRM, "write proposed", log)
        elif result.stop_reason == "final" and result.missing:
            self._advance(state, Mode.COLLECTING, "details missing", log)
        else:
            self._advance(state, Mode.IDLE, "turn finished", log)
        proposal = result.memory_candidate
        if proposal and proposal.get("key") and proposal.get("value"):
            fact = Fact(
                "",
                ctx.customer_id,
                proposal.get("kind", "semantic"),
                proposal["key"],
                proposal["value"],
                pet_id=proposal.get("pet_id"),
                source_session=ctx.session_id,
            )
            candidate = self._memory.propose(ctx.customer_id, fact)
            state.memory_candidates.append({**candidate.to_dict(), "asked": False})
            log.event("memory_op", op="propose", key=fact.key, kind=fact.kind)

    # ---------------------------------------------------------- confirmation
    def _confirm(
        self, answer: str, state: ConversationState, ctx: CallContext, log: BoundLogger
    ) -> _Outcome:
        pending = state.pending_action
        assert pending is not None and pending.is_awaiting  # the router only routes here then
        if answer == "ambiguous":
            return _Outcome(
                f"Just to be sure: {pending.summary}. Please reply yes to confirm or no to cancel.",
                "reask",
            )
        if answer == "no":
            pending.status = "cancelled"
            state.pending_action = None
            self._advance(state, Mode.IDLE, "customer said no", log)
            state.slots, state.missing_slots, state.later = {}, [], ""
            return _Outcome("Okay, I have not made that change.", "cancelled")

        pending.status = "confirmed"
        self._advance(state, Mode.EXECUTING, "customer confirmed", log)
        trace: list[ToolCallRecord] = []
        args = {**pending.args, "confirm_token": pending.token}
        step_ctx = ctx.with_step(1)
        result = wf.call_tool(self._tools, pending.tool, args, step_ctx, "confirmation", log, trace)
        retried = False
        if result.is_error and result.error_code in (
            ErrorCode.TIMEOUT.value,
            ErrorCode.DB_LOCKED.value,
        ):
            self._sleep(self._cfg.retry_wait_s)  # same token: the tool layer makes the repeat safe
            retried = True
            result = wf.call_tool(
                self._tools, pending.tool, args, step_ctx, "confirmation", log, trace
            )

        if result.is_ok or result.is_already_done:
            verified = self._read_back(pending, result, ctx, log, trace)
            if verified:
                pending.status = "done"
                state.completed_actions.append(
                    {
                        "tool": pending.tool,
                        "args": pending.args,
                        "turn": state.turn_index,
                        "status": result.status,
                    }
                )
                self._advance(state, Mode.DONE, "write confirmed and verified", log)
                reply = (
                    messages.success_text(pending.tool, result.data)
                    if result.is_ok or retried  # our retry found the write the lost reply hid
                    else messages.already_done_text(result.data)
                )
                if state.later:
                    reply += (
                        f"\n\nEarlier you also asked: {state.later}. "
                        "Say yes and I will go on with that."
                    )
                stop = "confirmed_done"
            else:
                pending.status = "failed"
                state.last_error = {"code": "READ_BACK_FAILED", "tool": pending.tool}
                self._advance(state, Mode.ERROR, "read-back did not match", log)
                reply = (
                    "The booking system accepted the request, but I could not verify the result, "
                    "so I will not say it is done. Please check with the centre."
                )
                stop = "confirmed_unverified"
        else:
            pending.status = "failed"
            state.last_error = {
                "code": result.error_code,
                "tool": pending.tool,
                "message": result.message,
            }
            self._advance(state, Mode.ERROR, f"write failed: {result.error_code}", log)
            reply = messages.honest_failure(result.error_code, result.message)
            stop = "confirmed_failed"
        state.pending_action = None
        state.slots, state.missing_slots = {}, []
        self._advance(state, Mode.IDLE, "reply sent", log)
        return _Outcome(reply, stop, trace)

    def _read_back(
        self,
        pending: PendingAction,
        result: ToolResult,
        ctx: CallContext,
        log: BoundLogger,
        trace: list[ToolCallRecord],
    ) -> bool:
        """Ask a read tool whether the change really is in the data before claiming success."""
        if not self._cfg.read_back:
            return True
        booking = result.data.get("booking") or {}
        booking_id = booking.get("booking_id") or pending.args.get("booking_id")
        status = "cancelled" if pending.tool == "cancel_booking" else "upcoming"
        check = wf.call_tool(
            self._tools,
            "list_bookings",
            {"status": status},
            ctx.with_step(2),
            "read_back",
            log,
            trace,
        )
        if not check.is_ok:
            return False
        row = next(
            (b for b in check.data.get("bookings") or [] if b.get("booking_id") == booking_id), None
        )
        if row is None:
            return False
        wanted_slot = pending.args.get("new_slot_id")
        if (
            pending.tool == "reschedule_booking"
            and wanted_slot
            and row.get("slot_id") not in (None, wanted_slot)
        ):
            return False
        return True

    # ---------------------------------------------------------------- memory
    def _consent(
        self, answer: str, state: ConversationState, ctx: CallContext, log: BoundLogger
    ) -> _Outcome:
        asked = next(c for c in state.memory_candidates if c.get("asked"))
        text = asked["fact"]["key"].replace("_", " ")
        if answer == "ambiguous":
            return _Outcome(f"Please answer yes or no: shall I remember your {text}?", "reask")
        state.memory_candidates.remove(asked)
        if answer == "yes":
            fact = self._memory.save(asked["candidate_id"])
            log.event("memory_op", op="save", key=fact.key, kind=fact.kind)
            return _Outcome(f"Saved. I will remember: {fact.describe()}.", "consent_saved")
        self._memory.discard(asked["candidate_id"])
        log.event("memory_op", op="discard", key=asked["fact"]["key"], reason="declined")
        return _Outcome("Okay, I will not save that.", "consent_declined")

    def _ask_consent(self, state: ConversationState, reply: str, log: BoundLogger) -> str:
        """Ask about the next queued proposal, but never while a write waits for its confirmation."""
        pending = state.pending_action
        if (pending and pending.is_awaiting) or any(
            c.get("asked") for c in state.memory_candidates
        ):
            return reply
        queued = next((c for c in state.memory_candidates if not c.get("asked")), None)
        if queued is None:
            return reply
        queued["asked"] = True
        question = queued.get("question") or "Shall I remember that?"
        return f"{reply}\n\n{question} Please reply yes or no."

    def _drop_unanswered_proposals(self, state: ConversationState, log: BoundLogger) -> None:
        """No answer means no consent: nothing is saved."""
        for candidate in [c for c in state.memory_candidates if c.get("asked")]:
            state.memory_candidates.remove(candidate)
            self._memory.discard(candidate["candidate_id"])
            log.event("memory_op", op="discard", key=candidate["fact"]["key"], reason="no_answer")

    def _forget(
        self, text: str, state: ConversationState, ctx: CallContext, log: BoundLogger
    ) -> _Outcome:
        facts = self._memory.list_all(ctx.customer_id)
        plan = wf.plan_forget(text, facts)
        if plan.selector is None:
            return _Outcome(plan.message, "workflow")
        report = self._memory.forget(ctx.customer_id, plan.selector)
        needles = forget_needles(plan.matched)  # the value and the words that identify it
        scrubbed = self._states.scrub_customer(ctx.customer_id, needles)
        checked: list[str] = []
        if self._auditor is not None:  # scan every store for the forgotten values
            audit = self._auditor.scan(ctx.customer_id, plan.matched)
            checked = audit.checked
            report = replace(
                report, audit_ok=report.audit_ok and audit.ok, notes=[*report.notes, *audit.residue]
            )
        log.event(
            "memory_op", op="forget", keys=[f.key for f in plan.matched], removed=report.removed
        )
        log.event(
            "forget_audit",
            ok=report.audit_ok,
            removed=report.removed,
            sessions_scrubbed=scrubbed,
            checked=checked,
            notes=report.notes,
        )
        return _Outcome(wf.forget_reply(plan, report), "forgotten", forgotten=needles)

    # ----------------------------------------------------------------- state
    def _advance(
        self, state: ConversationState, target: Mode, reason: str, log: BoundLogger
    ) -> None:
        try:
            steps = state.advance(target)
        except IllegalTransition as exc:
            log.event("error", kind="illegal_transition", message=str(exc))
            raise
        for source, destination in steps:
            log.event(
                "state_change", from_mode=source.value, to_mode=destination.value, reason=reason
            )

    def _expire_pending(self, state: ConversationState, now: Any, log: BoundLogger) -> None:
        pending = state.pending_action
        if pending and pending.is_awaiting and pending.is_expired(now):
            pending.status = "expired"
            state.last_error = {"code": ErrorCode.CONFIRM_EXPIRED.value, "tool": pending.tool}
            state.pending_action = None
            self._advance(state, Mode.IDLE, "confirmation expired", log)

    def _invalidate_pending(self, state: ConversationState, log: BoundLogger) -> None:
        pending = state.pending_action
        if pending and pending.is_awaiting:
            pending.status = "invalidated"
            state.pending_action = None
            self._advance(state, Mode.COLLECTING, "customer changed a detail", log)

    def _recent(self, state: ConversationState) -> list[Message]:
        return self._short.recent(state)
