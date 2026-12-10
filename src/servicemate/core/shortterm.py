"""Short-term memory strategies (Task 4(b)): what the model sees of the conversation so far.

S1  sliding window: the last k turn pairs, verbatim, no summary.
S2  the last 2 turn pairs verbatim plus a rolling summary of at most 250 tokens, refreshed every 2 turns at
    temperature 0 (one extra model call each time, or none with the extractive summariser).
S3  structured state only: the slots of the state segment plus the last turn pair.

The manager asks the strategy for the verbatim turns before every call (`recent`) and lets it update the
summary after every turn (`after_turn`). The summary covers `state.summarised_messages` messages of the
transcript; turns that left the window but are not summarised yet stay verbatim, so nothing falls into a gap.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from servicemate.core.state import ConversationState
from servicemate.core.summary import Summariser
from servicemate.llm.client import Message


@dataclass
class SummaryUsage:
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0


class ShortTermStrategy(Protocol):
    name: str

    def recent(self, state: ConversationState) -> list[Message]: ...

    def after_turn(self, state: ConversationState, log: Any = None) -> SummaryUsage: ...


def _messages(history: list[dict[str, str]]) -> list[Message]:
    return [Message(h["role"], h["content"]) for h in history]


class S1Window:
    name = "s1"

    def __init__(self, pairs: int = 4) -> None:
        self.pairs = pairs

    def recent(self, state: ConversationState) -> list[Message]:
        return _messages(state.history[-2 * self.pairs :]) if self.pairs else []

    def after_turn(self, state: ConversationState, log: Any = None) -> SummaryUsage:
        return SummaryUsage()


class S3Slots:
    """The slots and the pending action live in the state segment; only the last pair is verbatim."""

    name = "s3"

    def recent(self, state: ConversationState) -> list[Message]:
        return _messages(state.history[-2:])

    def after_turn(self, state: ConversationState, log: Any = None) -> SummaryUsage:
        return SummaryUsage()


class S2Summary:
    name = "s2"

    def __init__(
        self,
        summariser: Summariser,
        *,
        recent_pairs: int = 2,
        every: int = 2,
        summary_tokens: int = 250,
    ) -> None:
        self._summariser = summariser
        self.recent_pairs = recent_pairs
        self.every = every
        self.summary_tokens = summary_tokens

    def recent(self, state: ConversationState) -> list[Message]:
        window = 2 * self.recent_pairs
        start = min(state.summarised_messages, max(0, len(state.history) - window))
        return _messages(state.history[start:])

    def after_turn(self, state: ConversationState, log: Any = None) -> SummaryUsage:
        window = 2 * self.recent_pairs
        older_end = len(state.history) - window
        if older_end - state.summarised_messages < 2 * self.every:
            return SummaryUsage()  # fewer than `every` new turns have left the window
        fresh = _messages(state.history[state.summarised_messages : older_end])
        outcome = self._summariser.summarise(state.rolling_summary, fresh, self.summary_tokens, log)
        state.rolling_summary = outcome.text
        state.summarised_messages = older_end
        return SummaryUsage(outcome.llm_calls, outcome.prompt_tokens, outcome.completion_tokens)


def make_strategy(
    name: str,
    *,
    pairs: int,
    summariser: Summariser | None = None,
    recent_pairs: int = 2,
    every: int = 2,
    summary_tokens: int = 250,
) -> ShortTermStrategy:
    if name == "s1":
        return S1Window(pairs)
    if name == "s3":
        return S3Slots()
    if name == "s2":
        if summariser is None:
            raise ValueError("strategy s2 needs a summariser")
        return S2Summary(
            summariser, recent_pairs=recent_pairs, every=every, summary_tokens=summary_tokens
        )
    raise ValueError(f"unknown memory.short_term '{name}' (use s1, s2 or s3)")
