"""Token counting (C5).

The provider-reported usage is the ground truth (assumption A4). A local counter gives the pre-flight
estimate used by the prompt packer; both numbers are logged so the estimation error can be reported.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from typing import Any, Protocol, Union, runtime_checkable

from servicemate.llm.client import Message

TextOrMessages = Union[str, Sequence[Message]]


@runtime_checkable
class TokenCounter(Protocol):
    def count(self, text_or_messages: TextOrMessages) -> int: ...


class _ChatCounter:
    """Shared chat accounting: text tokens + per-message overhead + reply primer."""

    per_message = 4
    reply_primer = 3

    def count_text(self, text: str) -> int:
        raise NotImplementedError

    def count(self, text_or_messages: TextOrMessages) -> int:
        if isinstance(text_or_messages, str):
            return self.count_text(text_or_messages)
        total = self.reply_primer
        for message in text_or_messages:
            total += self.count_text(message.content) + self.per_message
        return total


class HeuristicCounter(_ChatCounter):
    """Dependency-free estimate; 3.5 characters per token is deliberately a little pessimistic."""

    def __init__(self, chars_per_token: float = 3.5, per_message: int = 4, reply_primer: int = 3):
        self.chars_per_token = chars_per_token
        self.per_message = per_message
        self.reply_primer = reply_primer

    def count_text(self, text: str) -> int:
        if not text:
            return 0
        return max(1, math.ceil(len(text) / self.chars_per_token))


class TiktokenCounter(_ChatCounter):
    """OpenAI-style tokenizer. tiktoken downloads its vocabulary on first use."""

    def __init__(self, encoding: str = "cl100k_base", per_message: int = 3, reply_primer: int = 3):
        import tiktoken  # optional dependency

        self._encoding = tiktoken.get_encoding(encoding)
        self.per_message = per_message
        self.reply_primer = reply_primer

    def count_text(self, text: str) -> int:
        return len(self._encoding.encode(text, disallowed_special=())) if text else 0


class HFTokenizerCounter(_ChatCounter):
    """Hugging Face tokenizer of a local model; pass tokenizer= to inject one (tests)."""

    def __init__(self, model_id: str = "", tokenizer: Any | None = None, per_message: int = 4):
        if tokenizer is None:
            from transformers import AutoTokenizer  # optional dependency

            tokenizer = AutoTokenizer.from_pretrained(model_id)
        self._tokenizer = tokenizer
        self.per_message = per_message

    def count_text(self, text: str) -> int:
        if not text:
            return 0
        return len(self._tokenizer.encode(text, add_special_tokens=False))


def make_counter(spec: str = "heuristic") -> TokenCounter:
    """Build a counter from 'heuristic', 'tiktoken[:encoding]' or 'hf:<model id>'.

    Falls back to the heuristic counter (with a warning) when the optional package or its
    vocabulary is not available, for example in a lab without internet access.
    """
    kind, _, arg = spec.partition(":")
    try:
        if kind == "tiktoken":
            return TiktokenCounter(arg or "cl100k_base")
        if kind == "hf":
            return HFTokenizerCounter(arg)
        if kind in ("", "heuristic"):
            return HeuristicCounter()
    except Exception as exc:  # optional dependency missing or vocabulary download failed
        warnings.warn(
            f"token counter '{spec}' unavailable ({exc}); using the heuristic counter", stacklevel=2
        )
        return HeuristicCounter()
    raise ValueError(f"unknown token counter spec: {spec}")
