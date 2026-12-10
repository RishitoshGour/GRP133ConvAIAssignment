"""Shared agent types: what goes into an agent run and what comes out."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from servicemate.core.state import ConversationState, PendingAction
from servicemate.llm.client import Message
from servicemate.memory.store import Fact
from servicemate.tools.registry import CallContext, canonical_args


@dataclass
class ToolCall:
    tool: str
    args: dict[str, Any] = field(default_factory=dict)

    @property
    def signature(self) -> tuple[str, str]:
        return (self.tool, canonical_args(self.args))


@dataclass
class ToolCallRecord:
    """One executed (or refused) tool call; the evidence for metrics and the claim check."""

    step_id: int
    tool: str
    args: dict[str, Any]
    status: str
    error_code: str = ""
    kind: str = "read"  # read | write | unknown
    data: dict[str, Any] = field(default_factory=dict)
    message: str = ""
    source: str = "model"  # model | adaptation | workflow | confirmation | read_back


@dataclass
class AgentRequest:
    user_text: str
    state: ConversationState
    ctx: CallContext
    facts: list[Fact] = field(default_factory=list)
    recent_turns: list[Message] = field(default_factory=list)
    intent: str = ""
    allowed_tools: tuple[str, ...] | None = None  # None = every tool of the intent
    max_steps: int | None = None


@dataclass
class AgentResult:
    reply: str
    stop_reason: (
        str  # final | pending_confirmation | already_done | step_limit | repeated_call | ...
    )
    tool_trace: list[ToolCallRecord] = field(default_factory=list)
    pending_action: PendingAction | None = None
    slots_update: dict[str, Any] = field(default_factory=dict)
    missing: list[str] | None = None  # None = the model did not say
    memory_candidate: dict[str, Any] | None = None
    intent: str = ""  # the intent label the model stated in its first step, "" when it gave none
    later: str = ""  # what the customer still wants after the proposed change, "" when nothing
    last_error: dict[str, Any] | None = None
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    steps: int = 0


@runtime_checkable
class Agent(Protocol):
    def run(self, req: AgentRequest) -> AgentResult: ...
