"""Pieces shared by the ReAct agent and the plan-then-execute baseline."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Callable

from servicemate.agent.types import AgentRequest, ToolCall, ToolCallRecord
from servicemate.core.prompt import BudgetOverflow, PackedPrompt, PromptBuilder, PromptInput
from servicemate.llm.client import LLMClient, LLMResult, Message
from servicemate.observability.logger import AuditLogger, BoundLogger
from servicemate.tools.registry import CallContext, ErrorCode, ToolRegistry, ToolResult, ToolSpec


@dataclass
class AgentConfig:
    max_steps: int = 6
    temperature: float = 0.0
    max_tokens: int = 300
    recovery_max_tokens: int = 250
    recovery_rungs: int = (
        2  # 1 repair | 2 re-ask | 3 plain-text rescue | 4 safe reply (settings: 4)
    )
    retry_wait_s: float = 0.5
    context_total: int = 3000  # whole prompt plus reply
    reply_reserve: int = 400  # reserved for every call, even when max_tokens is lower


@dataclass
class Usage:
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0


def shrink(value: Any, max_items: int = 5, max_chars: int = 160) -> Any:
    """Keep key fields, drop empty ones, cut lists to max_items and long text to max_chars."""
    if isinstance(value, dict):
        out = {k: shrink(v, max_items, max_chars) for k, v in value.items()}
        return {k: v for k, v in out.items() if v not in (None, "", [], {})}
    if isinstance(value, list):
        items = [shrink(v, max_items, max_chars) for v in value[:max_items]]
        if len(value) > max_items:
            items.append(f"(+{len(value) - max_items} more)")
        return items
    if isinstance(value, str) and len(value) > max_chars:
        return value[:max_chars] + "..."
    return value


def observation_text(tool: str, result: ToolResult, note: str = "") -> str:
    body: dict[str, Any] = {"tool": tool, "status": result.status}
    if result.is_error:
        body["code"] = result.error_code
        body["message"] = result.message
    else:
        body["data"] = shrink(result.data)
    text = "OBSERVATION " + json.dumps(body, separators=(",", ":"), default=str)
    return text + (f"\nNOTE: {note}" if note else "")


class AgentBase:
    def __init__(
        self,
        *,
        llm: LLMClient,
        tools: ToolRegistry,
        prompts: PromptBuilder,
        logger: AuditLogger,
        system_text: str,
        config: AgentConfig | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._llm = llm
        self._tools = tools
        self._prompts = prompts
        self._logger = logger
        self._system = system_text
        self.cfg = config or AgentConfig()
        self._sleep = sleep

    # -- context -------------------------------------------------------
    def _bind(self, req: AgentRequest) -> BoundLogger:
        return BoundLogger(
            self._logger,
            run_id=req.ctx.run_id,
            session_id=req.ctx.session_id,
            turn_id=req.ctx.turn_id,
            customer_id=req.ctx.customer_id,
        )

    def _specs(self, req: AgentRequest) -> list[ToolSpec]:
        specs = self._tools.specs(req.intent or None)
        if req.allowed_tools is not None:
            specs = [s for s in specs if s.name in req.allowed_tools]
        return specs

    def _all_kinds(self) -> dict[str, str]:
        return {s.name: s.kind.value for s in self._tools.specs(None)}

    # -- prompts and model calls ----------------------------------------
    def _pack(
        self,
        req: AgentRequest,
        specs: list[ToolSpec],
        scratch: list[Message],
        purpose: str,
        log: BoundLogger,
        step: int,
        system: str | None = None,
    ) -> PackedPrompt | None:
        """Build the prompt; None when it cannot fit the budget (logged as budget_overflow)."""
        try:
            packed = self._prompts.build(
                PromptInput(
                    purpose=purpose,
                    system=system or self._system,
                    state=req.state,
                    user_message=req.user_text,
                    tool_specs=specs,
                    memory_facts=req.facts,
                    rolling_summary=req.state.rolling_summary,
                    recent_turns=req.recent_turns,
                    scratchpad=scratch,
                )
            )
        except BudgetOverflow as exc:
            log.event(
                "error",
                kind="budget_overflow",
                step_id=step,
                purpose=purpose,
                prompt_tokens_est=exc.packed.prompt_tokens_est,
                limit=exc.packed.limit,
            )
            return None
        log.event(
            "trim_event",
            step_id=step,
            purpose=purpose,
            prompt_tokens_est=packed.prompt_tokens_est,
            limit=packed.limit,
            segments=packed.segment_tokens,
            actions=packed.trim_actions,
            # the window of the short-term strategy: earlier messages, shown as they were, covered by the summary
            history_messages=len(req.state.history),
            verbatim_messages=len(req.recent_turns),
            summarised_messages=req.state.summarised_messages,
        )
        return packed

    def _call_llm(
        self,
        packed: PackedPrompt,
        purpose: str,
        step: int,
        max_tokens: int,
        temperature: float,
        log: BoundLogger,
        usage: Usage,
        json_mode: bool = True,
    ) -> LLMResult:
        result = self._llm.complete(
            packed.messages,
            max_tokens=max_tokens,
            temperature=temperature,
            response_format={"type": "json_object"} if json_mode else None,
        )
        usage.llm_calls += 1
        usage.prompt_tokens += result.prompt_tokens
        usage.completion_tokens += result.completion_tokens
        within_cap = result.prompt_tokens + self.cfg.reply_reserve <= self.cfg.context_total
        log.event(
            "llm_call",
            step_id=step,
            purpose=purpose,
            model_id=result.model_id,
            temperature=temperature,
            max_tokens=max_tokens,
            prompt_tokens_api=result.prompt_tokens,
            prompt_tokens_est=packed.prompt_tokens_est,
            completion_tokens=result.completion_tokens,
            latency_ms=result.latency_ms,
            cost_usd=result.cost_usd,
            within_cap=within_cap,
            finish_reason=result.finish_reason,
            attempts=result.attempts,
            usage_reported=result.usage_reported,
            text=result.text,
        )
        if not within_cap:
            log.event(
                "error",
                kind="token_cap_exceeded",
                step_id=step,
                prompt_tokens_api=result.prompt_tokens,
                limit=self.cfg.context_total - self.cfg.reply_reserve,
            )
        return result

    # -- tools -----------------------------------------------------------
    @staticmethod
    def _sanitize(call: ToolCall, ctx: CallContext) -> tuple[ToolCall, ToolResult | None]:
        """The model never supplies the customer id or the confirmation token."""
        args = dict(call.args)
        args.pop("confirm_token", None)
        if "customer_id" in args:
            claimed = args.pop("customer_id")
            if claimed != ctx.customer_id:
                refusal = ToolResult.error(
                    ErrorCode.NOT_OWNED, "customer_id in tool arguments does not match the session"
                )
                return ToolCall(call.tool, args), refusal
        return ToolCall(call.tool, args), None

    def _execute(
        self,
        call: ToolCall,
        ctx: CallContext,
        kinds: dict[str, str],
        source: str,
        log: BoundLogger,
        trace: list[ToolCallRecord],
    ) -> ToolResult:
        kind = kinds.get(call.tool, "unknown")
        clean = call
        if kind == "unknown":
            result = ToolResult.error(
                ErrorCode.UNKNOWN_TOOL, f"{call.tool} is not an available tool"
            )
        else:
            clean, refusal = self._sanitize(call, ctx)
            result = refusal or self._tools.call(clean.tool, clean.args, ctx)
        trace.append(
            ToolCallRecord(
                step_id=ctx.step_id,
                tool=clean.tool,
                args=dict(clean.args),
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
            tool_name=clean.tool,
            tool_args=clean.args,
            tool_status=result.status,
            error_code=result.error_code,
            kind=kind,
            source=source,
        )
        return result
