"""LLM contract (C5): chat messages in, text plus provider-reported token usage out."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class Message:
    role: str  # "system" | "user" | "assistant"
    content: str

    def to_api(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


def system_message(text: str) -> Message:
    return Message("system", text)


def user_message(text: str) -> Message:
    return Message("user", text)


def assistant_message(text: str) -> Message:
    return Message("assistant", text)


@dataclass
class LLMResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    model_id: str
    finish_reason: str = ""
    cost_usd: float = 0.0
    usage_reported: bool = (
        True  # False when the provider sent no usage and the counts are estimates
    )
    attempts: int = 1
    raw_usage: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class LLMClient(Protocol):
    def complete(
        self,
        messages: Sequence[Message],
        *,
        max_tokens: int,
        temperature: float,
        response_format: dict[str, Any] | None = None,
    ) -> LLMResult: ...


class LLMError(Exception):
    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        retryable: bool = False,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.retryable = retryable
        self.retry_after = retry_after


class LLMTimeout(LLMError):
    pass


class LLMRateLimited(LLMError):
    pass


class LLMBadResponse(LLMError):
    pass
