"""ContextBudgetManager: packs the prompt of every model call under the token cap.

The cap of the challenge is 3,000 tokens for prompt plus reply. The reply reserve is 400 and the safety margin
100, so the prompt target is 2,500 (see BudgetSettings). The manager takes the parts of a call (system rules,
tool schemas, state, retrieved memory, rolling summary, recent turns, ReAct scratchpad, user message), counts
them, and only when the total is over the target applies the cuts of the roadmap in this order:

  1. compress the observations in the scratchpad
  2. lower the number of retrieved facts: 5, 3, 1, 0 (lowest score first)
  3. fold the oldest verbatim turn pair into the rolling summary (the last pair stays)
  4. re-summarise the summary shorter: 120 tokens, 60 tokens, then drop it
  5. shorten the tool schemas: short descriptions, then names only
  6. drop the non-essential slots from the state (the pending action stays whole)
  7. shorten the last turn pair to its floor
  8. cut the user message in the middle (first 300 and last 100 tokens stay)
  9. if it still does not fit, raise BudgetOverflow: the agent answers with a safe reply

Never cut: the system rules and the pending action. Every cut is recorded in `trim_actions` (the trim_event of
the log). The packer is a pure function of its input: it never calls a model.

Two alternatives for Task 4(e) share the same interface: WindowPacker (the last N turn pairs, nothing else is
kept of older turns) and SummaryOnlyPacker (no verbatim turns, everything older is in the summary).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from servicemate.core.prompt import (
    BudgetOverflow,
    PackedPrompt,
    PromptInput,
    format_facts,
    format_state,
    format_tool,
)
from servicemate.core.state import ConversationState
from servicemate.core.summary import ExtractiveSummariser
from servicemate.llm.client import Message
from servicemate.llm.tokens import TokenCounter
from servicemate.memory.store import Fact
from servicemate.tools.registry import ToolSpec

# segment: (target tokens, floor tokens); the roadmap table, to be tuned from the experiments
SEGMENT_BUDGETS: dict[str, tuple[int, int]] = {
    "system": (450, 450),
    "tools": (500, 150),
    "state": (200, 100),
    "memory": (300, 0),
    "summary": (250, 0),
    "recent": (500, 100),
    "scratchpad": (200, 0),
    "user": (100, 100),
}
SUMMARY_LEVELS = (120, 60)  # tokens of the re-summarised summary before it is dropped
MEMORY_LEVELS = (3, 1, 0)  # facts kept after each reduce_k step
USER_HEAD_TOKENS, USER_TAIL_TOKENS = 300, 100  # what stays of a user message above 400 tokens
USER_NOTICE = " [...the message was shortened: please restate the key details...] "
RECENT_NOTICE = " [...] "


# -- helpers -----------------------------------------------------------------------------------------
def clip_head(text: str, max_tokens: int, counter: TokenCounter) -> str:
    """The longest start of the text that fits max_tokens."""
    if max_tokens <= 0:
        return ""
    if counter.count(text) <= max_tokens:
        return text
    low, high = 0, len(text)
    while low < high:
        mid = (low + high + 1) // 2
        if counter.count(text[:mid]) <= max_tokens:
            low = mid
        else:
            high = mid - 1
    return text[:low]


def clip_tail(text: str, max_tokens: int, counter: TokenCounter) -> str:
    """The longest end of the text that fits max_tokens."""
    if max_tokens <= 0:
        return ""
    if counter.count(text) <= max_tokens:
        return text
    low, high = 0, len(text)
    while low < high:
        mid = (low + high + 1) // 2
        if counter.count(text[len(text) - mid :]) <= max_tokens:
            low = mid
        else:
            high = mid - 1
    return text[len(text) - low :]


def head_tail(
    text: str, head: int, tail: int, counter: TokenCounter, notice: str = USER_NOTICE
) -> str:
    if counter.count(text) <= head + tail:
        return text
    start = clip_head(text, head, counter)
    end = clip_tail(text[len(start) :], tail, counter)
    return start + notice + end


def _shrink_json(value: Any, max_items: int, max_chars: int) -> Any:
    if isinstance(value, dict):
        out = {k: _shrink_json(v, max_items, max_chars) for k, v in value.items()}
        return {k: v for k, v in out.items() if v not in (None, "", [], {})}
    if isinstance(value, list):
        items = [_shrink_json(v, max_items, max_chars) for v in value[:max_items]]
        if len(value) > max_items:
            items.append(f"(+{len(value) - max_items} more)")
        return items
    if isinstance(value, str) and len(value) > max_chars:
        return value[:max_chars] + "..."
    return value


def compress_observation(text: str, max_items: int, max_chars: int) -> str:
    """Keep the key fields of an OBSERVATION message: shorter lists, shorter strings, no empty fields."""
    prefix = "OBSERVATION "
    if not text.startswith(prefix):
        return text if len(text) <= max_chars * 3 else text[: max_chars * 3] + " ..."
    body, _, note = text[len(prefix) :].partition("\nNOTE:")
    try:
        compact = json.dumps(
            _shrink_json(json.loads(body), max_items, max_chars), separators=(",", ":"), default=str
        )
    except ValueError:
        compact = body[: max_chars * 3] + " ..."
    return prefix + compact + (f"\nNOTE:{note}" if note else "")


def format_tools_short(specs: list[ToolSpec]) -> str:
    lines = []
    for spec in specs:
        args = ", ".join(f"{n}{'*' if n in spec.required else ''}" for n in spec.params)
        lines.append(
            f"- {spec.name}({args}) [{spec.kind.value}] {spec.description.split('.')[0][:60]}"
        )
    return "\n".join(lines)


def format_tools_names(specs: list[ToolSpec]) -> str:
    return "\n".join(
        f"- {s.name}({', '.join(n + ('*' if n in s.required else '') for n in s.params)})"
        for s in specs
    )


def format_state_minimal(state: ConversationState) -> str:
    """Today, the customer and the pending action: what a call can never do without."""
    lines = []
    if state.session_date:
        lines.append(f"today: {state.session_date}")
    lines.append(f"customer: {state.customer_id}")
    if state.pending_action and state.pending_action.is_awaiting:
        lines.append(f"waiting for confirmation: {state.pending_action.summary}")
    return "\n".join(lines)


@dataclass
class _Parts:
    system: str
    specs: list[ToolSpec]
    state: ConversationState
    facts: list[Fact]
    summary: str
    recent: list[Message]
    scratch: list[Message]
    original_scratch: list[Message]
    user: str
    tools_mode: str = "full"  # full | short | names
    state_mode: str = "full"  # full | minimal
    scratch_level: int = 0
    summary_level: int = 0
    user_cut: bool = False
    recent_clipped: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


class ContextBudgetManager:
    """The priority packer: pinned segments, floors and the cut order of the roadmap."""

    name = "priority"

    def __init__(
        self,
        counter: TokenCounter,
        limit: int = 2500,
        *,
        memory_k: int = 5,
        summary_tokens: int = 250,
        last_pair_floor: int = 100,
    ) -> None:
        self._counter = counter
        self.limit = limit
        self.memory_k = memory_k
        self.summary_tokens = summary_tokens
        self.last_pair_floor = last_pair_floor
        self._summariser = ExtractiveSummariser(counter)

    # -- the PromptBuilder interface -----------------------------------------------------------------
    def build(self, inp: PromptInput) -> PackedPrompt:
        parts = _Parts(
            system=inp.system,
            specs=list(inp.tool_specs),
            state=inp.state,
            facts=list(inp.memory_facts),
            summary=inp.rolling_summary,
            recent=list(inp.recent_turns),
            scratch=list(inp.scratchpad),
            original_scratch=list(inp.scratchpad),
            user=inp.user_message,
        )
        actions: list[dict[str, Any]] = []
        self._prepare(parts, actions)
        packed = self._assemble(parts, actions)
        for stage in self._stages():
            while packed.prompt_tokens_est > self.limit and stage(parts, actions):
                packed = self._assemble(parts, actions)
            if packed.prompt_tokens_est <= self.limit:
                break
        if packed.prompt_tokens_est > self.limit:
            raise BudgetOverflow(packed)
        return packed

    pack = build  # the name used in the roadmap

    def trim_report(self, packed: PackedPrompt) -> dict[str, Any]:
        """The numbers of one call as a table row: totals, segment sizes and what was cut."""
        return {
            "prompt_tokens_est": packed.prompt_tokens_est,
            "limit": packed.limit,
            "segments": dict(packed.segment_tokens),
            "cut_segments": sorted({a["segment"] for a in packed.trim_actions}),
            "actions": list(packed.trim_actions),
        }

    # -- what a variant overrides -------------------------------------------------------------------
    def _prepare(self, p: _Parts, actions: list[dict[str, Any]]) -> None:
        """Before any cut: the retrieved facts are capped at memory_k, best first."""
        if len(p.facts) > self.memory_k:
            dropped = p.facts[self.memory_k :]
            actions.append(
                {
                    "segment": "memory",
                    "action": "cap_k",
                    "from": len(p.facts),
                    "to": self.memory_k,
                    "dropped_fact_ids": [f.fact_id for f in dropped],
                }
            )
            p.facts = p.facts[: self.memory_k]

    def _stages(self) -> list[Any]:
        return [
            self._compress_scratchpad,
            self._reduce_memory,
            self._fold_oldest_pair,
            self._shrink_summary,
            self._shorten_tools,
            self._drop_state_slots,
            self._clip_last_pair,
            self._truncate_user,
        ]

    # -- assembling -----------------------------------------------------------------------------------
    def _tools_text(self, p: _Parts) -> str:
        if p.tools_mode == "short":
            return format_tools_short(p.specs)
        if p.tools_mode == "names":
            return format_tools_names(p.specs)
        return "\n".join(format_tool(s) for s in p.specs)

    def _state_text(self, p: _Parts) -> str:
        return format_state_minimal(p.state) if p.state_mode == "minimal" else format_state(p.state)

    def _segment_tokens(self, p: _Parts, name: str) -> int:
        count = self._counter.count
        if name == "tools":
            text = self._tools_text(p)
            return count(text) if text else 0
        if name == "memory":
            text = format_facts(p.facts)
            return count(text) if text else 0
        if name == "summary":
            return count(p.summary) if p.summary else 0
        if name == "recent":
            return count(p.recent) if p.recent else 0
        if name == "scratchpad":
            return count(p.scratch) if p.scratch else 0
        if name == "state":
            return count(self._state_text(p))
        return count(p.user)

    def _assemble(self, p: _Parts, actions: list[dict[str, Any]]) -> PackedPrompt:
        sections = [p.system]
        counts: dict[str, int] = {"system": self._counter.count(p.system)}
        for name, text in (
            ("tools", self._tools_text(p)),
            ("state", self._state_text(p)),
            ("memory", format_facts(p.facts)),
            ("summary", p.summary),
        ):
            counts[name] = self._counter.count(text) if text else 0
            if text:
                sections.append(f"{name.upper()}:\n{text}")
        messages = [Message("system", "\n\n".join(sections)), *p.recent, Message("user", p.user)]
        messages.extend(p.scratch)
        counts["recent"] = self._counter.count(p.recent) if p.recent else 0
        counts["scratchpad"] = self._counter.count(p.scratch) if p.scratch else 0
        counts["user"] = self._counter.count(p.user)
        total = self._counter.count(messages)
        return PackedPrompt(messages, total, self.limit, counts, [dict(a) for a in actions])

    # -- the cuts -----------------------------------------------------------------------------------------
    def _compress_scratchpad(self, p: _Parts, actions: list[dict[str, Any]]) -> bool:
        if not p.original_scratch or p.scratch_level >= 2:
            return False
        before = self._segment_tokens(p, "scratchpad")
        p.scratch_level += 1
        items, chars = ((3, 100), (1, 60))[p.scratch_level - 1]
        p.scratch = [
            (
                Message(m.role, compress_observation(m.content, items, chars))
                if m.content.startswith("OBSERVATION ")
                else Message(
                    m.role, m.content if len(m.content) <= 240 else m.content[:240] + " ..."
                )
            )
            for m in p.original_scratch
        ]
        after = self._segment_tokens(p, "scratchpad")
        if after >= before:
            return p.scratch_level < 2 and self._compress_scratchpad(p, actions)
        actions.append(
            {
                "segment": "scratchpad",
                "action": "compress_observations",
                "level": p.scratch_level,
                "tokens_before": before,
                "tokens_after": after,
            }
        )
        return True

    def _reduce_memory(self, p: _Parts, actions: list[dict[str, Any]]) -> bool:
        if not p.facts:
            return False
        keep = next((k for k in MEMORY_LEVELS if k < len(p.facts)), 0)
        before = self._segment_tokens(p, "memory")
        dropped = p.facts[keep:]
        actions.append(
            {
                "segment": "memory",
                "action": "reduce_k",
                "from": len(p.facts),
                "to": keep,
                "dropped_fact_ids": [f.fact_id for f in dropped],
                "tokens_before": before,
            }
        )
        p.facts = p.facts[:keep]
        actions[-1]["tokens_after"] = self._segment_tokens(p, "memory")
        return True

    def _fold_oldest_pair(self, p: _Parts, actions: list[dict[str, Any]]) -> bool:
        if len(p.recent) <= 2:
            return False  # the last pair is pinned
        pair, p.recent = p.recent[:2], p.recent[2:]
        before = self._counter.count(pair)
        summary_before = self._segment_tokens(p, "summary")
        p.summary = self._summariser.summarise(p.summary, pair, self.summary_tokens).text
        actions.append(
            {
                "segment": "recent",
                "action": "fold_into_summary",
                "messages": len(pair),
                "tokens_before": before,
                "tokens_after": 0,
                "summary_tokens_before": summary_before,
                "summary_tokens_after": self._segment_tokens(p, "summary"),
            }
        )
        return True

    def _shrink_summary(self, p: _Parts, actions: list[dict[str, Any]]) -> bool:
        if not p.summary:
            return False
        before = self._segment_tokens(p, "summary")
        if p.summary_level < len(SUMMARY_LEVELS):
            target = SUMMARY_LEVELS[p.summary_level]
            p.summary_level += 1
            if before > target:
                p.summary = self._summariser.summarise(p.summary, [], target).text
                action = "resummarise"
            else:
                return self._shrink_summary(p, actions)
        else:
            p.summary = ""
            action = "drop"
        actions.append(
            {
                "segment": "summary",
                "action": action,
                "tokens_before": before,
                "tokens_after": self._segment_tokens(p, "summary"),
            }
        )
        return True

    def _shorten_tools(self, p: _Parts, actions: list[dict[str, Any]]) -> bool:
        if not p.specs or p.tools_mode == "names":
            return False
        before = self._segment_tokens(p, "tools")
        p.tools_mode = "short" if p.tools_mode == "full" else "names"
        actions.append(
            {
                "segment": "tools",
                "action": f"{p.tools_mode}_descriptions",
                "tokens_before": before,
                "tokens_after": self._segment_tokens(p, "tools"),
            }
        )
        return True

    def _drop_state_slots(self, p: _Parts, actions: list[dict[str, Any]]) -> bool:
        if p.state_mode == "minimal":
            return False
        before = self._segment_tokens(p, "state")
        p.state_mode = "minimal"
        after = self._segment_tokens(p, "state")
        if after >= before:
            return False
        actions.append(
            {
                "segment": "state",
                "action": "drop_slots",
                "tokens_before": before,
                "tokens_after": after,
            }
        )
        return True

    def _clip_last_pair(self, p: _Parts, actions: list[dict[str, Any]]) -> bool:
        """Shorten the pinned last pair only as far as the prompt needs, never below the floor."""
        if not p.recent or p.recent_clipped:
            return False
        p.recent_clipped = True
        excess = self._assemble(p, []).prompt_tokens_est - self.limit
        if excess <= 0:
            return False
        before = self._segment_tokens(p, "recent")
        sizes = [self._counter.count(m.content) for m in p.recent]
        floor_each = max(10, self.last_pair_floor // 2)
        clipped = []
        for message, size in zip(p.recent, sizes):
            share = -(-excess * size // sum(sizes)) + 3  # its part of the excess, plus the marker
            target = max(floor_each, size - share)
            head = target * 3 // 4
            clipped.append(
                Message(
                    message.role,
                    head_tail(message.content, head, target - head, self._counter, RECENT_NOTICE),
                )
            )
        p.recent = clipped
        after = self._segment_tokens(p, "recent")
        if after >= before:
            return False
        actions.append(
            {
                "segment": "recent",
                "action": "clip_pair",
                "tokens_before": before,
                "tokens_after": after,
            }
        )
        return True

    def _truncate_user(self, p: _Parts, actions: list[dict[str, Any]]) -> bool:
        if p.user_cut:
            return False
        before = self._segment_tokens(p, "user")
        if before <= USER_HEAD_TOKENS + USER_TAIL_TOKENS:
            return False
        p.user_cut = True
        p.user = head_tail(p.user, USER_HEAD_TOKENS, USER_TAIL_TOKENS, self._counter)
        actions.append(
            {
                "segment": "user",
                "action": "head_tail_truncate",
                "tokens_before": before,
                "tokens_after": self._segment_tokens(p, "user"),
            }
        )
        return True


class WindowPacker(ContextBudgetManager):
    """Alternative 1: the last N turn pairs and nothing else of the past; a pair is dropped when it does not fit."""

    name = "window"

    def __init__(
        self, counter: TokenCounter, limit: int = 2500, *, pairs: int = 4, **kwargs: Any
    ) -> None:
        super().__init__(counter, limit, **kwargs)
        self.pairs = pairs

    def _prepare(self, p: _Parts, actions: list[dict[str, Any]]) -> None:
        super()._prepare(p, actions)
        p.summary = ""
        p.recent = p.recent[-2 * self.pairs :] if self.pairs else []

    def _drop_oldest_pair(self, p: _Parts, actions: list[dict[str, Any]]) -> bool:
        if not p.recent:
            return False
        before = self._segment_tokens(p, "recent")
        dropped, p.recent = p.recent[:2], p.recent[2:]
        actions.append(
            {
                "segment": "recent",
                "action": "drop_oldest_pair",
                "messages": len(dropped),
                "tokens_before": before,
                "tokens_after": self._segment_tokens(p, "recent"),
            }
        )
        return True

    def _stages(self) -> list[Any]:
        return [
            self._compress_scratchpad,
            self._drop_oldest_pair,
            self._reduce_memory,
            self._shorten_tools,
            self._truncate_user,
        ]


class SummaryOnlyPacker(ContextBudgetManager):
    """Alternative 2: no verbatim turns; everything older than the user message lives in the summary."""

    name = "summary_only"

    def _prepare(self, p: _Parts, actions: list[dict[str, Any]]) -> None:
        super()._prepare(p, actions)
        if p.recent:
            tokens = self._counter.count(p.recent)
            p.summary = self._summariser.summarise(p.summary, p.recent, self.summary_tokens).text
            p.recent = []
            actions.append(
                {
                    "segment": "recent",
                    "action": "all_into_summary",
                    "tokens_before": tokens,
                    "tokens_after": 0,
                }
            )

    def _stages(self) -> list[Any]:
        return [
            self._compress_scratchpad,
            self._reduce_memory,
            self._shrink_summary,
            self._shorten_tools,
            self._drop_state_slots,
            self._truncate_user,
        ]


def make_packer(
    name: str, counter: TokenCounter, limit: int, *, memory_k: int = 5, window_pairs: int = 4
) -> ContextBudgetManager:
    if name == "priority":
        return ContextBudgetManager(counter, limit, memory_k=memory_k)
    if name == "window":
        return WindowPacker(counter, limit, pairs=window_pairs, memory_k=memory_k)
    if name == "summary_only":
        return SummaryOnlyPacker(counter, limit, memory_k=memory_k)
    raise ValueError(f"unknown budget.packer '{name}' (use priority, window or summary_only)")
