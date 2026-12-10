"""Smoke test of a real model endpoint: python -m servicemate smoke.

It makes about ten small calls and checks what decides whether the assistant can run on this model:
connection and key, token usage, the 3,000-token cap, the JSON step protocol, JSON mode, repeatability,
rate-limit headers, and one complete booking through the agent (fake tools and database). The output
never contains the key, so it can be pasted into a chat or a report.
"""

from __future__ import annotations

import dataclasses
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date
from urllib.parse import urlsplit

from servicemate.agent.decision import parse_decision
from servicemate.agent.protocol import REACT_PROTOCOL, build_system_text, load_persona
from servicemate.app.bootstrap import build_dev_app
from servicemate.config import Settings, make_llm_config
from servicemate.core.prompt import PackedPrompt, PromptInput, SimplePromptBuilder
from servicemate.core.state import ConversationState
from servicemate.llm.client import LLMError, LLMResult, Message, system_message, user_message
from servicemate.llm.hosted import HostedConfig, OpenAICompatClient, Transport, urllib_transport
from servicemate.llm.local import LocalClient
from servicemate.llm.tokens import make_counter
from servicemate.observability.logger import ListLogger
from servicemate.testing.fakes import FakeBackend
from servicemate.tools.registry import specs_for_intent

CUSTOMER_ID = "C-101"
BOOKING_REQUEST = "Book Bruno's full groom on Saturday morning"
SATURDAY = 5
RATE_LIMIT_PREFIXES = ("x-ratelimit", "ratelimit", "retry-after", "anthropic-ratelimit")

# Provider error texts sometimes echo a masked key ("sk-proj-****abcd"); none of that may reach the output.
_SECRET_LIKE = re.compile(
    r"\b(?:sk|pk|rk|gsk|xai|ghp|github_pat|pnu)[-_][-_A-Za-z0-9*.]{3,}"
    r"|\bAIza[-_A-Za-z0-9]{10,}"
    r"|[-_A-Za-z0-9]*\*{2,}[-_A-Za-z0-9]*"
    r"|[-_A-Za-z0-9]{32,}"
)


def clean(text: str, secret: str = "") -> str:
    """One line of text with the key and anything that looks like a key removed."""
    if secret:
        text = text.replace(secret, "[key]")
    return _SECRET_LIKE.sub("[redacted]", " ".join(text.split()))


def hint(status: int | None, text: str) -> str:
    low = text.lower()
    if status in (401, 403):
        return " Check the key in .env (never paste it anywhere)."
    if status == 404:
        return " Check SERVICEMATE_LLM_BASE_URL (the OpenAI-compatible root, usually ending in /v1) and the model name."
    if "max_completion_tokens" in low:
        return " Set llm.max_tokens_param: max_completion_tokens in configs/settings.yaml."
    if "temperature" in low and ("unsupported" in low or "not support" in low):
        return " Set llm.send_temperature: false in configs/settings.yaml."
    if "thinking level" in low or "reasoning_effort" in low:
        return (
            " Change llm.reasoning_effort in configs/settings.yaml (this model rejects the value)."
        )
    if status == 429:
        return " Rate limited or out of quota: check the provider's usage page."
    return ""


def describe(exc: LLMError, secret: str) -> str:
    text = clean(str(exc), secret)
    return f"{type(exc).__name__}: {text[:200]}{hint(exc.status, text)}"


def cut_off(result: LLMResult) -> str:
    """Reasoning models can spend the whole token limit on thinking and return nothing."""
    if result.finish_reason != "length":
        return ""
    return (
        " The reply was cut off at the token limit: a reasoning model spends it on thinking, "
        "so use a non-reasoning model, set llm.reasoning_effort in configs/settings.yaml "
        "(for example minimal) or raise agent.max_tokens."
    )


def _recording(transport: Transport, store: dict[str, str]) -> Transport:
    """Wrap a transport so that the headers of the latest response can be read afterwards."""

    def wrapped(
        method: str, url: str, headers: dict[str, str], body: bytes | None, timeout_s: float
    ) -> tuple[int, dict[str, str], bytes]:
        status, response_headers, raw = transport(method, url, headers, body, timeout_s)
        store.clear()
        store.update(response_headers)
        return status, response_headers, raw

    return wrapped


@dataclass
class Check:
    name: str
    status: str  # ok | warn | FAIL | info
    detail: str


class _Smoke:
    def __init__(
        self,
        settings: Settings,
        config: HostedConfig,
        *,
        session_date: str,
        repeats: int,
        transport: Transport,
        sleep: Callable[[float], None],
        write: Callable[[str], None],
    ) -> None:
        self.settings = settings
        self.config = config
        self.session_date = session_date
        self.repeats = repeats
        self.sleep = sleep
        self.write = write
        self.secret = config.api_key
        self.counter = make_counter(settings.llm.tokenizer)
        self.headers: dict[str, str] = {}
        self.transport = _recording(transport, self.headers)
        self.client = self._make_client(config)
        self.checks: list[Check] = []
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cost = 0.0
        self.packed: PackedPrompt | None = None
        self.step: LLMResult | None = None
        self.first_messages: list[Message] = []
        self.first: LLMResult | None = None
        self.step_rows: list[str] = []
        self.tool_line = ""

    # -- helpers -------------------------------------------------------------
    def _make_client(self, config: HostedConfig) -> OpenAICompatClient:
        client_class = LocalClient if self.settings.llm.provider == "local" else OpenAICompatClient
        return client_class(
            config, transport=self.transport, sleep=self.sleep, counter=self.counter
        )

    def add(self, name: str, status: str, detail: str) -> None:
        self.checks.append(Check(name, status, detail))

    def _call(
        self,
        client: OpenAICompatClient,
        messages: list[Message],
        *,
        max_tokens: int,
        temperature: float,
        response_format: dict[str, str] | None = None,
    ) -> LLMResult:
        result = client.complete(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            response_format=response_format,
        )
        self.calls += 1
        self.prompt_tokens += result.prompt_tokens
        self.completion_tokens += result.completion_tokens
        self.cost += result.cost_usd
        return result

    # -- checks --------------------------------------------------------------
    def connection(self) -> bool:
        if isinstance(self.client, LocalClient) and not self.client.is_up():
            self.add(
                "connection",
                "FAIL",
                "no answer from the local server; start Ollama, the llama.cpp server or vLLM "
                "and check SERVICEMATE_LOCAL_BASE_URL",
            )
            return False
        self.first_messages = [
            system_message("You are a connectivity test."),
            user_message("Reply with the single word: pong"),
        ]
        try:
            result = self._call(self.client, self.first_messages, max_tokens=16, temperature=0.0)
        except LLMError as exc:
            self.add("connection", "FAIL", describe(exc, self.secret))
            return False
        self.first = result
        detail = (
            f"model id {result.model_id}, {result.latency_ms:.0f} ms, "
            f"finish {result.finish_reason or '?'}, attempts {result.attempts}"
        )
        if result.text.strip():
            self.add("connection", "ok", detail)
        else:
            self.add("connection", "warn", detail + ", the reply was empty." + cut_off(result))
        return True

    def token_usage(self) -> None:
        result = self.first
        if result is None:
            return
        estimate = self.counter.count(self.first_messages)
        if result.usage_reported:
            self.add(
                "token usage",
                "ok",
                f"provider reports {result.prompt_tokens}+{result.completion_tokens} tokens; "
                f"local estimate for the prompt {estimate}",
            )
        else:
            self.add(
                "token usage",
                "warn",
                "the server sent no usage numbers, so counts are estimates; the final run needs real ones",
            )

    def step_protocol(self) -> None:
        settings = self.settings
        persona = load_persona(None)
        builder = SimplePromptBuilder(self.counter, limit=settings.budget.prompt_target)
        self.packed = builder.build(
            PromptInput(
                purpose="react_step",
                system=build_system_text(persona, REACT_PROTOCOL),
                state=ConversationState("smoke", CUSTOMER_ID, session_date=self.session_date),
                user_message=BOOKING_REQUEST,
                tool_specs=specs_for_intent("book"),
            )
        )
        try:
            result = self._call(
                self.client,
                self.packed.messages,
                max_tokens=settings.agent.max_tokens,
                temperature=settings.agent.temperature,
                response_format={"type": "json_object"},
            )
        except LLMError as exc:
            self.add("step protocol", "FAIL", describe(exc, self.secret))
            return
        self.step = result
        outcome = parse_decision(result.text)
        decision = outcome.decision
        if decision is not None and (decision.action is not None or decision.final):
            what = f"action {decision.action.tool}" if decision.action else "final answer"
            repaired = " after repair" if outcome.repaired else ""
            self.add("step protocol", "ok", f"valid JSON step{repaired}: {what}")
        else:
            problems = "; ".join(outcome.errors)[:80]
            self.add(
                "step protocol",
                "FAIL",
                f"not a valid step ({problems}): {clean(result.text, self.secret)[:100]}"
                f"{cut_off(result)}",
            )

    def token_cap(self) -> None:
        result, packed = self.step, self.packed
        if result is None or packed is None:
            return
        budget = self.settings.budget
        used = result.prompt_tokens + budget.reply_reserve
        status = "ok" if used <= budget.context_total else "FAIL"
        self.add(
            "token cap",
            status,
            f"prompt {result.prompt_tokens:,} + {budget.reply_reserve} reply = {used:,} "
            f"of {budget.context_total:,}",
        )
        gap = result.prompt_tokens - packed.prompt_tokens_est
        advice = ""
        if gap > budget.safety_margin:
            advice = " Use a tokenizer that matches the model (llm.tokenizer) or raise budget.safety_margin."
        self.add(
            "estimate gap",
            "ok" if gap <= budget.safety_margin else "warn",
            f"provider {result.prompt_tokens:,} vs local estimate {packed.prompt_tokens_est:,} "
            f"({gap:+,}; margin {budget.safety_margin}){advice}",
        )

    def json_mode(self) -> None:
        packed, step = self.packed, self.step
        if packed is None or step is None:
            return
        if self.config.json_mode:
            self.add("json mode", "info", "already on in the settings")
            return
        client = self._make_client(dataclasses.replace(self.config, json_mode=True))
        try:
            result = self._call(
                client,
                packed.messages,
                max_tokens=self.settings.agent.max_tokens,
                temperature=self.settings.agent.temperature,
                response_format={"type": "json_object"},
            )
        except LLMError as exc:
            self.add(
                "json mode",
                "info",
                f"not accepted ({clean(str(exc), self.secret)[:90]}): keep llm.json_mode false",
            )
            return
        valid = parse_decision(result.text).decision is not None
        verdict = "accepted, reply parsed" if valid else "accepted, but the reply did not parse"
        self.add("json mode", "info", f"{verdict}: llm.json_mode true is possible")

    def repeatability(self) -> None:
        packed, step = self.packed, self.step
        if packed is None or step is None or self.repeats < 2:
            return
        temperature = self.settings.agent.temperature
        texts = [step.text]
        for _ in range(self.repeats - 1):
            try:
                texts.append(
                    self._call(
                        self.client,
                        packed.messages,
                        max_tokens=self.settings.agent.max_tokens,
                        temperature=temperature,
                        response_format={"type": "json_object"},
                    ).text
                )
            except LLMError:
                break
        if len(texts) < 2:
            return
        distinct = len(set(texts))
        if distinct == 1:
            self.add(
                "repeatability",
                "ok",
                f"{len(texts)} identical replies at temperature {temperature:g}",
            )
        else:
            self.add(
                "repeatability",
                "warn",
                f"{distinct} different replies in {len(texts)} runs at temperature {temperature:g}; "
                "keep the repeats and report mean and spread",
            )

    def agent_booking(self) -> None:
        settings = self.settings
        backend = FakeBackend.seeded()
        try:
            app = build_dev_app(
                settings,
                session_date=self.session_date,
                llm=self.client,
                backend=backend,
                run_id="smoke",
            )
            first = app.manager.handle_turn(CUSTOMER_ID, "smoke-1", BOOKING_REQUEST)
            pending = first.pending_action
            second = app.manager.handle_turn(CUSTOMER_ID, "smoke-1", "yes") if pending else None
        except Exception as exc:  # keep the report going; the type name tells what broke
            self.add(
                "agent booking",
                "FAIL",
                f"{type(exc).__name__}: {clean(str(exc), self.secret)[:150]}",
            )
            return
        logger = app.logger
        events = logger.of_type("llm_call") if isinstance(logger, ListLogger) else []
        tools = logger.of_type("tool_call") if isinstance(logger, ListLogger) else []
        self._collect_steps(events, tools)

        agent = settings.agent.kind
        if pending is None:
            self.add(
                "agent booking",
                "FAIL",
                f"no proposal after {first.llm_calls} model calls ({agent} agent, stop reason "
                f"{first.stop_reason}); reply: {clean(first.reply, self.secret)[:120]}",
            )
        else:
            slot = backend.slots.get(str(pending.args.get("slot_id", "")))
            booked = [b for b in backend.bookings.values() if b["status"] == "booked"]
            done = second is not None and second.reply.startswith("Done") and len(booked) == 1
            where = (
                f"{slot['date']} {slot['start']} with {slot['groomer']}" if slot else "unknown slot"
            )
            right = self._expected_slot(pending.args, slot)
            if not done:
                self.add(
                    "agent booking",
                    "FAIL",
                    f"proposal {where}, but after yes: {len(booked)} bookings, reply: "
                    f"{clean(second.reply if second else '', self.secret)[:100]}",
                )
            elif not right:
                self.add(
                    "agent booking",
                    "warn",
                    f"booked {where}, but a Saturday morning slot for Bruno's full groom was expected",
                )
            else:
                self.add(
                    "agent booking",
                    "ok",
                    f"{first.llm_calls} model calls ({agent} agent), proposal {where}, "
                    "booked after yes and read back",
                )
        if events:
            highest = max(e["prompt_tokens_api"] for e in events)
            reserve = settings.budget.reply_reserve
            within = all(e["within_cap"] for e in events)
            self.add(
                "agent token cap",
                "ok" if within else "FAIL",
                f"{len(events)} calls, largest prompt {highest:,} + {reserve} reply = "
                f"{highest + reserve:,} of {settings.budget.context_total:,}",
            )

    def _expected_slot(self, args: Mapping[str, object], slot: Mapping[str, object] | None) -> bool:
        if slot is None:
            return False
        day = date.fromisoformat(str(slot["date"]))
        distance = (day - date.fromisoformat(self.session_date)).days
        return (
            day.weekday() == SATURDAY
            and 0 <= distance <= 7
            and str(slot["start"]) < "12:00"
            and args.get("pet_id") == "P-1"
            and args.get("service_type") == "full_groom"
        )

    def _collect_steps(self, events: list[dict], tools: list[dict]) -> None:
        for number, event in enumerate(events, start=1):
            self.prompt_tokens += event["prompt_tokens_api"]
            self.completion_tokens += event["completion_tokens"]
            self.cost += event.get("cost_usd", 0.0)
            self.calls += 1
            self.step_rows.append(
                f"{number:<5} {event['purpose']:<14} {event['prompt_tokens_api']:>8,} "
                f"{event['completion_tokens']:>11,} {event['latency_ms']:>7.0f}  "
                f"{'yes' if event['within_cap'] else 'NO'}"
            )
        parts = []
        for event in tools:
            source = event.get("source", "model")
            suffix = "" if source == "model" else f" ({source})"
            parts.append(f"{event['tool_name']} {event['tool_status']}{suffix}")
        self.tool_line = "; ".join(parts)

    def rate_limits(self) -> None:
        seen = {k: v for k, v in self.headers.items() if k.startswith(RATE_LIMIT_PREFIXES)}
        if seen:
            shown = ", ".join(f"{k}={clean(v)}" for k, v in list(seen.items())[:6])
            self.add("rate limits", "info", shown)
        else:
            self.add(
                "rate limits", "info", "no rate-limit headers; track the daily token use ourselves"
            )

    def prices(self) -> None:
        cfg = self.settings.llm
        if cfg.price_in_per_m == 0 and cfg.price_out_per_m == 0:
            self.add(
                "prices",
                "warn",
                "llm.price_in_per_m and llm.price_out_per_m are 0, so cost is logged as 0 (fill them in "
                "from the provider's price page on the day of measurement)",
            )

    # -- report --------------------------------------------------------------
    def run(self) -> int:
        if self.connection():
            self.token_usage()
            self.step_protocol()
            self.token_cap()
            self.json_mode()
            self.repeatability()
            self.agent_booking()
            self.rate_limits()
            self.prices()
        return self.report()

    def report(self) -> int:
        settings, config = self.settings, self.config
        parts = urlsplit(config.base_url)
        host = parts.hostname or "unknown"
        try:
            host += f":{parts.port}" if parts.port else ""
        except ValueError:
            pass
        lines = [
            "ServiceMate smoke test",
            f"model {config.model} | endpoint {host} | provider {settings.llm.provider} | "
            f"agent {settings.agent.kind} | session date {self.session_date}",
            "",
        ]
        width = max(len(c.name) for c in self.checks)
        lines.append(f"{'check':<{width}}  result  detail")
        for check in self.checks:
            lines.append(f"{check.name:<{width}}  {check.status:<6}  {check.detail}")
        if self.step_rows:
            lines += [
                "",
                "model calls of the booking (from the log)",
                f"{'call':<5} {'purpose':<14} {'prompt':>8} {'completion':>11} {'ms':>7}  within cap",
                *self.step_rows,
            ]
        if self.tool_line:
            lines += ["", f"tool calls: {self.tool_line}"]
        lines += [
            "",
            f"Totals: {self.calls} model calls, {self.prompt_tokens:,} prompt + "
            f"{self.completion_tokens:,} completion tokens, cost ${self.cost:.4f} at the configured prices",
        ]
        failed = [c.name for c in self.checks if c.status == "FAIL"]
        warnings = sum(1 for c in self.checks if c.status == "warn")
        if failed:
            lines.append(f"SMOKE TEST FAILED: {', '.join(failed)}")
        else:
            lines.append("SMOKE TEST PASSED" + (f" ({warnings} warnings)" if warnings else ""))
        for line in lines:
            self.write(line)
        return 1 if failed else 0


def run_smoke(
    settings: Settings,
    env: Mapping[str, str] | None = None,
    *,
    session_date: str = "2026-12-07",
    repeats: int = 2,
    transport: Transport = urllib_transport,
    sleep: Callable[[float], None] = time.sleep,
    write: Callable[[str], None] = print,
) -> int:
    """Run every check against the configured model; 0 when no check failed, else 1."""
    config = make_llm_config(settings, env)  # ConfigError when a variable is missing
    smoke = _Smoke(
        settings,
        config,
        session_date=session_date,
        repeats=repeats,
        transport=transport,
        sleep=sleep,
        write=write,
    )
    return smoke.run()
