"""Summarisers for the rolling summary (strategy S2 and the budget manager's fold step).

ExtractiveSummariser needs no model: it keeps a line of key facts (pet names, dates, times, services,
booking ids) that survives as long as it fits, plus one short line per older customer message. The budget
manager uses it when it has to fold turns into the summary, so packing stays a deterministic function.
LlmSummariser asks the model once (temperature 0, at most 200 tokens) and falls back to the extractive
summary when the call fails or the answer is unusable.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from servicemate.llm.client import LLMClient, Message
from servicemate.llm.tokens import TokenCounter

FACTS_PREFIX = "facts: "
_ID = re.compile(r"\bB-\d{3,}\b")
_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_DAY = re.compile(r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", re.I)
_TIME = re.compile(r"\b\d{1,2}(?::\d{2})?\s?(?:am|pm)\b|\b\d{1,2}:\d{2}\b", re.I)
_SERVICE = re.compile(r"\b(?:full groom|bath|nail trim|de-shedding|groom)\b", re.I)
_NAME = re.compile(r"\b[A-Z][a-z]{2,}\b")
NOT_NAMES = frozenset(
    "Please Book Cancel Move Change Hello Thanks Thank Done Yes Okay Sure Saturday Sunday Monday Tuesday "
    "Wednesday Thursday Friday January February March April June July August September October November "
    "December The And But Could Would Should Shall Will Can Does Did Are Was Were Has Have Had How Why Who "
    "Whom Whose What When Where Which Our Your This That Here There Its Not Nothing Anything Everything "
    "Something Sorry Great Just Also Now Today Tomorrow Next Last For With Without Then Than Maybe "
    "ServiceMate Anita Vikram".split()
)


def extract_entities(text: str) -> list[str]:
    """Pet names, people, dates, times, services and booking ids, in order of appearance."""
    found: list[tuple[int, str]] = []
    for pattern in (_ID, _DATE, _DAY, _TIME, _SERVICE):
        for m in pattern.finditer(text):
            found.append((m.start(), m.group(0) if pattern is _ID else m.group(0).lower()))
    found += [(m.start(), m.group(0)) for m in _NAME.finditer(text) if m.group(0) not in NOT_NAMES]
    seen: set[str] = set()
    ordered = []
    for _, value in sorted(found):
        if value not in seen:
            seen.add(value)
            ordered.append(value)
    return ordered


def clip(text: str, chars: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= chars else text[: chars - 3].rstrip() + "..."


@dataclass
class SummaryOutcome:
    text: str
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    source: str = "extractive"  # extractive | llm | fallback


class Summariser(Protocol):
    def summarise(
        self, previous: str, turns: Sequence[Message], max_tokens: int, log: Any = None
    ) -> SummaryOutcome: ...


def split_summary(summary: str) -> tuple[list[str], list[str]]:
    """The facts line and the narrative lines of a summary written by ExtractiveSummariser."""
    facts: list[str] = []
    lines: list[str] = []
    for raw in summary.splitlines():
        line = raw.strip()
        if line.startswith(FACTS_PREFIX):
            facts = [f.strip() for f in line[len(FACTS_PREFIX) :].split(";") if f.strip()]
        elif line:
            lines.append(line)
    return facts, lines


class ExtractiveSummariser:
    def __init__(self, counter: TokenCounter, facts_limit: int = 14, line_chars: int = 110) -> None:
        self._counter = counter
        self._facts_limit = facts_limit
        self._line_chars = line_chars

    def _compose(self, facts: Sequence[str], lines: Sequence[str]) -> str:
        head = [FACTS_PREFIX + "; ".join(facts)] if facts else []
        return "\n".join([*head, *lines])

    def summarise(
        self, previous: str, turns: Sequence[Message], max_tokens: int, log: Any = None
    ) -> SummaryOutcome:
        facts, lines = split_summary(previous)

        def remember(text: str) -> None:
            for entity in extract_entities(text):
                if entity in facts:
                    facts.remove(entity)  # a repeated fact moves to the newest position
                facts.append(entity)

        for message in turns:
            if message.role == "user":
                remember(message.content)
                lines.append(f"- customer: {clip(message.content, self._line_chars)}")
            elif message.role == "assistant" and re.search(r"\b(Done|booking B-)", message.content):
                remember(message.content)  # the booking id and the details of a finished change
                first = re.split(r"(?<=[.!?])\s", message.content.strip())[0]
                lines.append(f"- result: {clip(first, 90)}")
        facts = facts[-self._facts_limit :]
        text = self._compose(facts, lines)
        while self._counter.count(text) > max_tokens and lines:
            lines.pop(0)  # the oldest narrative line goes first
            text = self._compose(facts, lines)
        while self._counter.count(text) > max_tokens and len(facts) > 1:
            facts.pop(0)  # then the oldest fact
            text = self._compose(facts, lines)
        if self._counter.count(text) > max_tokens:
            text = clip(text, max(10, int(max_tokens * 3.5)))
        return SummaryOutcome(text)


SUMMARISER_SYSTEM = (
    "You summarise a chat between a customer and the assistant of a pet grooming centre, so that the "
    "assistant can continue the conversation. Keep pet names, people, dates, times, services, booking ids "
    "and what was asked, decided or refused. Add nothing new. Write short bullet lines, at most {limit} "
    "tokens in total."
)


class LlmSummariser:
    def __init__(
        self,
        llm: LLMClient,
        counter: TokenCounter,
        fallback: Summariser | None = None,
        *,
        max_tokens: int = 200,
        prompt_limit: int = 2500,
        message_chars: int = 600,
    ) -> None:
        self._llm = llm
        self._counter = counter
        self._fallback = fallback or ExtractiveSummariser(counter)
        self._max_tokens = max_tokens
        self._prompt_limit = prompt_limit
        self._message_chars = message_chars

    def _prompt(self, previous: str, turns: Sequence[Message], limit: int) -> list[Message]:
        chars = self._message_chars
        while True:
            body = "\n".join(f"{m.role}: {clip(m.content, chars)}" for m in turns)
            user = (
                f"PREVIOUS SUMMARY:\n{previous or '(none)'}\n\nNEW MESSAGES:\n{body}\n\n"
                "Write the new summary."
            )
            messages = [
                Message("system", SUMMARISER_SYSTEM.format(limit=limit)),
                Message("user", user),
            ]
            if self._counter.count(messages) <= self._prompt_limit or chars <= 40:
                return messages
            chars //= 2  # the prompt must stay inside the same 3,000-token cap as every other call

    def summarise(
        self, previous: str, turns: Sequence[Message], max_tokens: int, log: Any = None
    ) -> SummaryOutcome:
        messages = self._prompt(previous, turns, max_tokens)
        try:
            result = self._llm.complete(messages, max_tokens=self._max_tokens, temperature=0.0)
        except Exception as exc:  # any model failure: keep the conversation going with the fallback
            if log is not None:
                log.event("error", kind="summariser_failed", message=type(exc).__name__)
            outcome = self._fallback.summarise(previous, turns, max_tokens, log)
            outcome.source = "fallback"
            return outcome
        text = result.text.strip()
        if log is not None:
            log.event(
                "llm_call",
                purpose="summariser",
                model_id=result.model_id,
                temperature=0.0,
                max_tokens=self._max_tokens,
                prompt_tokens_api=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                latency_ms=result.latency_ms,
                cost_usd=result.cost_usd,
                within_cap=result.prompt_tokens + 400 <= 3000,
            )
        usable = bool(text) and not text.startswith("{") and self._counter.count(text) <= max_tokens
        if not usable:
            outcome = self._fallback.summarise(previous, turns, max_tokens, log)
            outcome.source = "fallback"
        else:
            outcome = SummaryOutcome(text, source="llm")
        outcome.llm_calls = 1
        outcome.prompt_tokens = result.prompt_tokens
        outcome.completion_tokens = result.completion_tokens
        return outcome
