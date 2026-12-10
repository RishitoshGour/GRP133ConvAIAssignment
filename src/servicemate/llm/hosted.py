"""OpenAI-compatible chat client over plain HTTP (standard library only).

One adapter serves hosted APIs, Ollama, the llama.cpp server and vLLM, so swapping the model for the
Task 5 comparison is a configuration change. The transport is injectable, which keeps unit tests offline.
"""

from __future__ import annotations

import json
import socket
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from servicemate.llm.client import (
    LLMBadResponse,
    LLMError,
    LLMRateLimited,
    LLMResult,
    LLMTimeout,
    Message,
)
from servicemate.llm.tokens import HeuristicCounter, TokenCounter

# (method, url, headers, body, timeout_s) -> (status, lower-cased response headers, body)
Transport = Callable[
    [str, str, dict[str, str], Optional[bytes], float], tuple[int, dict[str, str], bytes]
]

RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})
MAX_RETRY_AFTER_S = 30.0


def urllib_transport(
    method: str, url: str, headers: dict[str, str], body: bytes | None, timeout_s: float
) -> tuple[int, dict[str, str], bytes]:
    request = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            return (
                response.status,
                {k.lower(): v for k, v in response.headers.items()},
                response.read(),
            )
    except urllib.error.HTTPError as exc:
        return exc.code, {k.lower(): v for k, v in exc.headers.items()}, exc.read()


@dataclass
class HostedConfig:
    base_url: str
    model: str
    api_key: str = field(default="", repr=False)
    timeout_s: float = 60.0
    max_retries: int = 2
    backoff_s: float = 1.0
    json_mode: bool = False
    max_tokens_param: str = "max_tokens"  # newer hosted models need "max_completion_tokens"
    send_temperature: bool = True
    reasoning_effort: str = ""  # sent as reasoning_effort when set; "" sends nothing
    seed: int | None = None
    price_in_per_m: float = 0.0
    price_out_per_m: float = 0.0
    extra_headers: dict[str, str] = field(default_factory=dict)


class OpenAICompatClient:
    def __init__(
        self,
        config: HostedConfig,
        *,
        transport: Transport = urllib_transport,
        sleep: Callable[[float], None] = time.sleep,
        perf_counter: Callable[[], float] = time.perf_counter,
        counter: TokenCounter | None = None,
    ) -> None:
        self.config = config
        self._transport = transport
        self._sleep = sleep
        self._perf = perf_counter
        self._counter = counter or HeuristicCounter()

    def complete(
        self,
        messages: Sequence[Message],
        *,
        max_tokens: int,
        temperature: float,
        response_format: dict[str, Any] | None = None,
    ) -> LLMResult:
        cfg = self.config
        body: dict[str, Any] = {
            "model": cfg.model,
            "messages": [m.to_api() for m in messages],
            cfg.max_tokens_param: max_tokens,
            "stream": False,
        }
        if cfg.send_temperature:
            body["temperature"] = temperature
        if response_format and cfg.json_mode:
            body["response_format"] = response_format
        if cfg.reasoning_effort:
            body["reasoning_effort"] = cfg.reasoning_effort
        if cfg.seed is not None:
            body["seed"] = cfg.seed
        payload = json.dumps(body).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "servicemate/0.1",
            **cfg.extra_headers,
        }
        if cfg.api_key:
            headers["Authorization"] = "Bearer " + cfg.api_key
        url = cfg.base_url.rstrip("/") + "/chat/completions"

        attempt = 0
        while True:
            started = self._perf()
            raw = b""
            error: LLMError | None = None
            try:
                status, resp_headers, raw = self._transport(
                    "POST", url, headers, payload, cfg.timeout_s
                )
                if not 200 <= status < 300:
                    error = self._http_error(status, resp_headers, raw)
            except (socket.timeout, TimeoutError):
                error = LLMTimeout(f"no answer within {cfg.timeout_s:g} s", retryable=True)
            except urllib.error.URLError as exc:
                if isinstance(exc.reason, (socket.timeout, TimeoutError)):
                    error = LLMTimeout(f"no answer within {cfg.timeout_s:g} s", retryable=True)
                else:
                    error = LLMError(f"connection error: {exc.reason}", retryable=True)
            except OSError as exc:
                error = LLMError(f"network error: {exc}", retryable=True)
            elapsed_ms = (self._perf() - started) * 1000.0
            if error is None:
                break
            if not error.retryable or attempt >= cfg.max_retries:
                raise error
            delay = error.retry_after
            if delay is None:
                delay = cfg.backoff_s * (2**attempt)
            self._sleep(min(delay, MAX_RETRY_AFTER_S))
            attempt += 1

        return self._to_result(raw, messages, elapsed_ms, attempt + 1)

    def _to_result(
        self, raw: bytes, messages: Sequence[Message], elapsed_ms: float, attempts: int
    ) -> LLMResult:
        cfg = self.config
        try:
            data = json.loads(raw.decode("utf-8"))
            choice = data["choices"][0]
            message = choice.get("message") or {}
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise LLMBadResponse(f"unexpected response body: {exc}") from exc
        content = message.get("content") or ""
        if isinstance(content, list):  # some servers return content parts
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        usage = data.get("usage") or {}
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        reported = prompt_tokens is not None and completion_tokens is not None
        if not reported:
            prompt_tokens = self._counter.count(messages)
            completion_tokens = self._counter.count(content)
        total = usage.get("total_tokens")
        if reported and isinstance(total, int) and total > prompt_tokens + completion_tokens:
            completion_tokens = (
                total - prompt_tokens
            )  # Gemini bills hidden thinking tokens as output
        cost = (
            prompt_tokens / 1e6 * cfg.price_in_per_m + completion_tokens / 1e6 * cfg.price_out_per_m
        )
        return LLMResult(
            text=content,
            prompt_tokens=int(prompt_tokens),
            completion_tokens=int(completion_tokens),
            latency_ms=elapsed_ms,
            model_id=str(data.get("model") or cfg.model),
            finish_reason=str(choice.get("finish_reason") or ""),
            cost_usd=cost,
            usage_reported=reported,
            attempts=attempts,
            raw_usage=dict(usage) if isinstance(usage, dict) else {},
        )

    @staticmethod
    def _http_error(status: int, headers: dict[str, str], raw: bytes) -> LLMError:
        snippet = raw[:200].decode("utf-8", errors="replace").replace("\n", " ")
        retry_after: float | None = None
        try:
            retry_after = float(headers.get("retry-after", ""))
        except ValueError:
            retry_after = None
        text = f"HTTP {status}: {snippet}"
        retryable = status in RETRYABLE_STATUS
        if status == 429:
            return LLMRateLimited(text, status=status, retryable=True, retry_after=retry_after)
        return LLMError(text, status=status, retryable=retryable, retry_after=retry_after)
