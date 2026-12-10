"""Plan-then-execute baseline for the ReAct comparison (Task 3(c)).

The model writes the whole tool plan once. Code executes it step by step without showing results to
the model and without re-planning; a later step may refer to an earlier result ("$s1.slots.0.slot_id").
Execution stops at the first pending confirmation or error. When every step succeeded, one more model
call words the reply from the results.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Callable

from servicemate.agent.base import AgentBase, AgentConfig, Usage, shrink
from servicemate.agent.decision import extract_json_object, parse_plan
from servicemate.agent.messages import (
    SAFE_INVALID_OUTPUT,
    SAFE_LLM_DOWN,
    SAFE_SHORTEN,
    already_done_text,
    confirmation_text,
    honest_failure,
)
from servicemate.agent.protocol import (
    BASELINE_PLAN_PROTOCOL,
    BASELINE_REPLY_PROTOCOL,
    DEFAULT_PERSONA,
    build_system_text,
)
from servicemate.agent.types import AgentRequest, AgentResult, ToolCall, ToolCallRecord
from servicemate.core.prompt import PromptBuilder
from servicemate.core.state import PendingAction
from servicemate.llm.client import LLMClient, LLMError, Message
from servicemate.observability.logger import AuditLogger
from servicemate.tools.registry import ErrorCode, ToolRegistry

_REFERENCE = re.compile(r"^\$(\w+)\.(.+)$")


class ReferenceFailure(ValueError):
    pass


def resolve_refs(value: Any, results: dict[str, Any]) -> Any:
    """Replace "$step.path" strings by values from earlier step results."""
    if isinstance(value, str):
        match = _REFERENCE.match(value)
        if not match:
            return value
        step_id, path = match.groups()
        if step_id not in results:
            raise ReferenceFailure(f"step {step_id} has no result")
        node: Any = results[step_id]
        for part in path.split("."):
            if isinstance(node, list):
                try:
                    node = node[int(part)]
                except (ValueError, IndexError) as exc:
                    raise ReferenceFailure(f"cannot resolve {value}") from exc
            elif isinstance(node, dict) and part in node:
                node = node[part]
            else:
                raise ReferenceFailure(f"cannot resolve {value}")
        return node
    if isinstance(value, dict):
        return {k: resolve_refs(v, results) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve_refs(v, results) for v in value]
    return value


class BaselineAgent(AgentBase):
    def __init__(
        self,
        *,
        llm: LLMClient,
        tools: ToolRegistry,
        prompts: PromptBuilder,
        logger: AuditLogger,
        config: AgentConfig | None = None,
        plan_system: str | None = None,
        reply_system: str | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(
            llm=llm,
            tools=tools,
            prompts=prompts,
            logger=logger,
            system_text=plan_system or build_system_text(DEFAULT_PERSONA, BASELINE_PLAN_PROTOCOL),
            config=config,
            sleep=sleep,
        )
        self._reply_system = reply_system or build_system_text(
            DEFAULT_PERSONA, BASELINE_REPLY_PROTOCOL
        )

    def run(self, req: AgentRequest) -> AgentResult:
        cfg = self.cfg
        log = self._bind(req)
        specs = self._specs(req)
        kinds = {s.name: s.kind.value for s in specs}
        trace: list[ToolCallRecord] = []
        usage = Usage()
        extras: dict[str, Any] = {"slots": {}, "missing": None, "memory": None}

        def finish(
            reply: str,
            stop: str,
            step: int,
            pending: PendingAction | None = None,
            last_error: dict[str, Any] | None = None,
        ) -> AgentResult:
            return AgentResult(
                reply=reply,
                stop_reason=stop,
                tool_trace=trace,
                pending_action=pending,
                slots_update=extras["slots"],
                missing=extras["missing"],
                memory_candidate=extras["memory"],
                last_error=last_error,
                llm_calls=usage.llm_calls,
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                steps=step,
            )

        packed = self._pack(req, specs, [], "baseline_plan", log, 1)
        if packed is None:
            return finish(SAFE_SHORTEN, "budget_overflow", 1)
        try:
            response = self._call_llm(
                packed, "baseline_plan", 1, cfg.max_tokens, cfg.temperature, log, usage
            )
        except LLMError as exc:
            log.event("error", kind="llm_error", step_id=1, status=exc.status, message=str(exc))
            return finish(SAFE_LLM_DOWN, "llm_error", 1)
        outcome = parse_plan(response.text)
        log.event(
            "validation",
            step_id=1,
            ok=outcome.plan is not None,
            errors=outcome.errors,
            repaired=outcome.repaired,
            text=response.text,
        )
        if outcome.plan is None:  # the baseline has no recovery ladder
            return finish(SAFE_INVALID_OUTPUT, "invalid_output", 1)
        plan = outcome.plan
        extras.update(slots=plan.slots, missing=plan.missing, memory=plan.memory)
        if not plan.steps:
            return finish(plan.final or SAFE_INVALID_OUTPUT, "final", 1)

        results: dict[str, Any] = {}
        for index, step in enumerate(plan.steps, start=1):
            ctx = req.ctx.with_step(index)
            try:
                args = resolve_refs(step.args, results)
            except ReferenceFailure as exc:
                log.event("error", kind="unresolved_reference", step_id=index, message=str(exc))
                error = {
                    "code": ErrorCode.INVALID_ARGS.value,
                    "tool": step.tool,
                    "message": str(exc),
                }
                return finish(
                    honest_failure(ErrorCode.INVALID_ARGS.value, str(exc)),
                    "tool_error",
                    index,
                    last_error=error,
                )
            result = self._execute(ToolCall(step.tool, args), ctx, kinds, "model", log, trace)
            if result.is_pending:
                pending = PendingAction.from_result(result)
                if pending is None:
                    return finish(honest_failure(ErrorCode.INTERNAL.value), "tool_error", index)
                return finish(
                    confirmation_text(pending.summary), "pending_confirmation", index, pending
                )
            if result.is_already_done:
                return finish(already_done_text(result.data), "already_done", index)
            if result.is_error:
                error = {"code": result.error_code, "tool": step.tool, "message": result.message}
                return finish(
                    honest_failure(result.error_code, result.message),
                    "tool_error",
                    index,
                    last_error=error,
                )
            results[step.id] = result.data

        # Every step succeeded: one more model call words the reply from the results.
        step_no = len(plan.steps) + 1
        shown = json.dumps(
            {k: shrink(v) for k, v in results.items()}, separators=(",", ":"), default=str
        )
        scratch = [Message("assistant", response.text), Message("user", "RESULTS " + shown)]
        packed = self._pack(
            req, specs, scratch, "baseline_reply", log, step_no, system=self._reply_system
        )
        if packed is not None:
            try:
                answer = self._call_llm(
                    packed, "baseline_reply", step_no, cfg.max_tokens, cfg.temperature, log, usage
                )
            except LLMError as exc:
                log.event(
                    "error", kind="llm_error", step_id=step_no, status=exc.status, message=str(exc)
                )
            else:
                obj, _ = extract_json_object(answer.text)
                text = obj.get("final") if obj else None
                if isinstance(text, str) and text.strip():
                    return finish(text.strip(), "final", step_no)
        return finish("Here is what I found: " + shown[:400], "final", step_no)
