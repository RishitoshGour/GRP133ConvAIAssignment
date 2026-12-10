"""Prompt assembly contract (C5 side) and a temporary builder.

PromptBuilder turns the parts of a call into messages that fit the token budget. M3's
ContextBudgetManager replaces SimplePromptBuilder; until then SimplePromptBuilder applies a reduced
version of the cut order so that integration runs already respect the 3,000-token limit:
recent turns (oldest first), memory facts, rolling summary, scratchpad observations, user message.
It never cuts the system rules or the state with the pending action.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Protocol, runtime_checkable

from servicemate.core.state import ConversationState
from servicemate.llm.client import Message
from servicemate.llm.tokens import TokenCounter
from servicemate.memory.store import Fact
from servicemate.tools.registry import ToolSpec

SEGMENTS = ("system", "tools", "state", "memory", "summary", "recent", "scratchpad", "user")


@dataclass
class PromptInput:
    purpose: str  # react_step | baseline_plan | baseline_reply | recovery | ...
    system: str
    state: ConversationState
    user_message: str
    tool_specs: list[ToolSpec] = field(default_factory=list)
    memory_facts: list[Fact] = field(default_factory=list)
    rolling_summary: str = ""
    recent_turns: list[Message] = field(default_factory=list)  # verbatim, oldest first
    scratchpad: list[Message] = field(default_factory=list)  # ReAct action/observation messages


@dataclass
class PackedPrompt:
    messages: list[Message]
    prompt_tokens_est: int
    limit: int
    segment_tokens: dict[str, int]
    trim_actions: list[dict[str, Any]] = field(default_factory=list)


class BudgetOverflow(Exception):
    """The prompt does not fit even after every allowed cut."""

    def __init__(self, packed: PackedPrompt) -> None:
        super().__init__(f"prompt needs {packed.prompt_tokens_est} tokens, limit {packed.limit}")
        self.packed = packed


@runtime_checkable
class PromptBuilder(Protocol):
    def build(self, inp: PromptInput) -> PackedPrompt: ...


def format_tool(spec: ToolSpec) -> str:
    args = ", ".join(
        f"{name}{'*' if name in spec.required else ''}: {meaning}"
        for name, meaning in spec.params.items()
    )
    return f"- {spec.name}({args}) [{spec.kind.value}] {spec.description}"


def format_tools(specs: list[ToolSpec]) -> str:
    return "\n".join(format_tool(s) for s in specs)


def format_state(state: ConversationState) -> str:
    lines = []
    if state.session_date:
        try:
            weekday = date.fromisoformat(state.session_date).strftime("%A")
        except ValueError:
            weekday = ""
        lines.append(f"today: {state.session_date} {weekday}".rstrip())
    lines.append(f"customer: {state.customer_id}")
    if state.slots:
        lines.append(
            "known details: " + ", ".join(f"{k}={v}" for k, v in sorted(state.slots.items()))
        )
    if state.missing_slots:
        lines.append("still needed: " + ", ".join(state.missing_slots))
    if state.pending_action and state.pending_action.is_awaiting:
        lines.append(f"waiting for confirmation: {state.pending_action.summary}")
    if state.last_error:
        lines.append(f"last error: {state.last_error.get('code', '')}")
    return "\n".join(lines)


def format_facts(facts: list[Fact]) -> str:
    return "\n".join(f"- {f.describe()}" for f in facts)


class SimplePromptBuilder:
    def __init__(
        self,
        counter: TokenCounter,
        limit: int = 2500,
        user_floor_tokens: int = 400,
        observation_chars: int = 600,
    ) -> None:
        self._counter = counter
        self.limit = limit
        self._user_floor_chars = int(user_floor_tokens * 3.5)
        self._observation_chars = observation_chars

    def build(self, inp: PromptInput) -> PackedPrompt:
        facts = list(inp.memory_facts)
        summary = inp.rolling_summary
        recent = list(inp.recent_turns)
        scratch = list(inp.scratchpad)
        user = inp.user_message
        actions: list[dict[str, Any]] = []
        observations_cut = False
        user_cut = False

        def assemble() -> PackedPrompt:
            sections = [inp.system]
            counts: dict[str, int] = {"system": self._counter.count(inp.system)}
            for name, text in (
                ("tools", format_tools(inp.tool_specs)),
                ("state", format_state(inp.state)),
                ("memory", format_facts(facts)),
                ("summary", summary),
            ):
                counts[name] = self._counter.count(text) if text else 0
                if text:
                    sections.append(f"{name.upper()}:\n{text}")
            messages = [Message("system", "\n\n".join(sections))]
            messages.extend(recent)
            messages.append(Message("user", user))
            messages.extend(scratch)
            counts["recent"] = self._counter.count(recent) if recent else 0
            counts["scratchpad"] = self._counter.count(scratch) if scratch else 0
            counts["user"] = self._counter.count(user)
            total = self._counter.count(messages)
            return PackedPrompt(messages, total, self.limit, counts, list(actions))

        packed = assemble()
        while packed.prompt_tokens_est > self.limit:
            if recent:
                dropped = recent[:2]
                recent = recent[2:]
                actions.append(
                    {
                        "segment": "recent",
                        "action": "drop_oldest_pair",
                        "dropped_messages": len(dropped),
                    }
                )
            elif facts:
                actions.append(
                    {
                        "segment": "memory",
                        "action": "drop_fact",
                        "dropped_fact_ids": [facts.pop().fact_id],
                    }
                )
            elif summary:
                summary = ""
                actions.append({"segment": "summary", "action": "drop"})
            elif scratch and not observations_cut:
                observations_cut = True
                scratch = [self._shorten(m) for m in scratch]
                actions.append({"segment": "scratchpad", "action": "truncate_observations"})
            elif not user_cut and len(user) > self._user_floor_chars:
                user_cut = True
                head = int(self._user_floor_chars * 0.6)
                tail = self._user_floor_chars - head
                user = user[:head] + " [...cut...] " + user[-tail:]
                actions.append({"segment": "user", "action": "head_tail_truncate"})
            else:
                raise BudgetOverflow(packed)
            packed = assemble()
        return packed

    def _shorten(self, message: Message) -> Message:
        if len(message.content) <= self._observation_chars:
            return message
        return Message(message.role, message.content[: self._observation_chars] + " ...")
