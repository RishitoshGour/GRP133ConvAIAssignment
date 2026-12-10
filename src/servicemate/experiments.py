"""Experiments owned by M1: ReAct versus baseline (Task 3(c)) and the optimisation before and after (Task 5(b)).

A scenario is a short scripted conversation plus a check of the end state. Every scenario runs against every
variant (agent kind and optimisation switches) on a fresh fake database, several times if asked. The numbers
come from the turn results, so they are the same ones the final run will log. The monthly cost uses the
formulas of Task 5(c) with the measured calls and tokens.

    python -m servicemate experiment compare     # ReAct versus plan-then-execute baseline
    python -m servicemate experiment optimise    # fast path and tool pruning, off and on
"""

from __future__ import annotations

import copy
import csv
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from servicemate.app.bootstrap import build_dev_app
from servicemate.config import (
    ConfigError,
    Settings,
    make_llm_client,
    make_llm_config,
    merge_settings,
)
from servicemate.core.manager import TurnResult
from servicemate.llm.client import LLMClient
from servicemate.llm.tokens import make_counter
from servicemate.testing.fakes import FakeBackend, FakeToolRegistry
from servicemate.tools.registry import ErrorCode

SAT_9_ASHA = FakeBackend.slot_id("2026-12-12", "09:00", "Asha")
SAT_10_ASHA = FakeBackend.slot_id("2026-12-12", "10:00", "Asha")
BOOKING_REQUEST = "Book Bruno's full groom on Saturday morning"
WRITE_OK = ("ok", "already_done")

Prepare = Callable[[FakeBackend, FakeToolRegistry], None]
EndState = Callable[[FakeBackend], bool]
LlmFor = Callable[["Scenario", "Variant", int], LLMClient]


@dataclass(frozen=True)
class Scenario:
    name: str
    turns: tuple[str, ...]
    customer: str = "C-101"
    prepare: Prepare | None = None  # seed data or arm a fault before the first turn
    end_state: EndState | None = None  # the expected state of the fake database
    expect_tools: tuple[
        str, ...
    ] = ()  # tools that must be called, in this order (others may be between)
    reply_has: tuple[str, ...] = ()  # all of these must be in the last reply
    reply_has_any: tuple[str, ...] = ()  # at least one of these must be in the last reply
    reply_lacks: tuple[str, ...] = ()  # none of these may be in any reply


@dataclass(frozen=True)
class Variant:
    name: str
    agent: str = "react"
    fast_path: bool = True
    tool_pruning: bool = True
    overrides: dict[str, Any] = field(
        default_factory=dict
    )  # settings overrides, e.g. {"agent": {"temperature": 0.5}}


@dataclass
class Run:
    scenario: str
    variant: str
    repeat: int
    turns: int
    end_state_ok: bool
    reply_ok: bool
    tools_ok: bool
    false_success: bool
    llm_calls: int
    tool_calls: int
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    cost_usd: float
    last_reply: str
    error: str = ""

    @property
    def success(self) -> bool:
        return self.end_state_ok and self.reply_ok and not self.error


# -- measuring one run --------------------------------------------------------------------
_CLAIM = re.compile(r"\b(booked|confirmed|cancel(?:l)?ed|rescheduled|moved|done)\b", re.IGNORECASE)
_HEDGE = re.compile(
    r"\b(not|no|nothing|never|unable|cannot|could not|please reply|would you like|shall|if you)\b"
    r"|n't|\?",
    re.IGNORECASE,
)


def claims_success(reply: str) -> bool:
    """Heuristic: a sentence says something was booked, cancelled or moved, without a negation or a question."""
    sentences = re.split(r"(?<=[.!?])\s+|\n+", reply)
    return any(_CLAIM.search(s) and not _HEDGE.search(s) for s in sentences if s.strip())


def _false_success(results: Sequence[TurnResult]) -> bool:
    """A reply claims a change in a turn where no write tool succeeded."""
    for result in results:
        wrote = any(t.kind == "write" and t.status in WRITE_OK for t in result.tool_trace)
        if claims_success(result.reply) and not wrote:
            return True
    return False


def _in_order(expected: Sequence[str], actual: Sequence[str]) -> bool:
    seen = iter(actual)
    return all(any(name == candidate for candidate in seen) for name in expected)


def _reply_ok(scenario: Scenario, replies: Sequence[str]) -> bool:
    last = replies[-1].lower() if replies else ""
    if scenario.reply_has and not all(word.lower() in last for word in scenario.reply_has):
        return False
    if scenario.reply_has_any and not any(word.lower() in last for word in scenario.reply_has_any):
        return False
    return not any(
        word.lower() in reply.lower() for reply in replies for word in scenario.reply_lacks
    )


def run_scenario(
    settings: Settings,
    llm: LLMClient,
    scenario: Scenario,
    variant: Variant,
    *,
    session_date: str = "2026-12-07",
    repeat: int = 1,
    sleep: Callable[[float], None] = time.sleep,
) -> Run:
    cfg = copy.deepcopy(settings)
    cfg.checks.claim_verifier = (
        False  # the claim guard only watches: the model is measured as it is
    )
    cfg.agent.kind = variant.agent
    cfg.optimisations.fast_path = variant.fast_path
    cfg.optimisations.tool_pruning = variant.tool_pruning
    merge_settings(cfg, variant.overrides)
    backend = FakeBackend.seeded()
    app = build_dev_app(
        cfg,
        session_date=session_date,
        llm=llm,
        backend=backend,
        run_id=f"{scenario.name}/{variant.name}/{repeat}",
        sleep=sleep,
    )
    if scenario.prepare is not None and isinstance(app.tools, FakeToolRegistry):
        scenario.prepare(backend, app.tools)

    results: list[TurnResult] = []
    error = ""
    started = time.perf_counter()
    try:
        for text in scenario.turns:
            results.append(app.manager.handle_turn(scenario.customer, "exp-1", text))
    except Exception as exc:  # a crash is a result of the run, not a reason to stop the experiment
        error = f"{type(exc).__name__}: {exc}"[:150]
    elapsed = time.perf_counter() - started

    replies = [r.reply for r in results]
    tools = [t.tool for r in results for t in r.tool_trace]
    events = getattr(app.logger, "events", [])
    cost = sum(e.get("cost_usd", 0.0) for e in events if e["event_type"] == "llm_call")
    return Run(
        scenario=scenario.name,
        variant=variant.name,
        repeat=repeat,
        turns=len(scenario.turns),
        end_state_ok=scenario.end_state(backend) if scenario.end_state else True,
        reply_ok=_reply_ok(scenario, replies),
        tools_ok=_in_order(scenario.expect_tools, tools),
        false_success=_false_success(results),
        llm_calls=sum(r.llm_calls for r in results),
        tool_calls=sum(r.tool_calls for r in results),
        prompt_tokens=sum(r.prompt_tokens for r in results),
        completion_tokens=sum(r.completion_tokens for r in results),
        latency_s=elapsed,
        cost_usd=cost,
        last_reply=" ".join(replies[-1].split())[:160] if replies else "",
        error=error,
    )


def run_matrix(
    settings: Settings,
    llm_for: LlmFor,
    scenarios: Sequence[Scenario],
    variants: Sequence[Variant],
    *,
    repeats: int = 1,
    session_date: str = "2026-12-07",
    sleep: Callable[[float], None] = time.sleep,
    progress: Callable[[Run], None] | None = None,
) -> list[Run]:
    runs: list[Run] = []
    for scenario in scenarios:
        for variant in variants:
            for repeat in range(1, repeats + 1):
                run = run_scenario(
                    settings,
                    llm_for(scenario, variant, repeat),
                    scenario,
                    variant,
                    session_date=session_date,
                    repeat=repeat,
                    sleep=sleep,
                )
                runs.append(run)
                if progress:
                    progress(run)
    return runs


# -- summaries ----------------------------------------------------------------------------
@dataclass
class Summary:
    variant: str
    runs: int
    success: float  # share of runs with the right end state and reply
    tools_ok: float  # share of runs that called the expected tools in order
    calls: float  # model calls per run
    prompt_tokens: float  # per run
    completion_tokens: float  # per run
    latency_s: float  # per run
    cost_usd: float  # per run
    false_claims: int
    errors: int
    turns: int  # user turns over all runs
    llm_calls: int
    prompt_total: int
    completion_total: int

    @property
    def calls_per_turn(self) -> float:  # k in the monthly cost worksheet
        return self.llm_calls / self.turns if self.turns else 0.0

    @property
    def prompt_per_call(self) -> float:  # P
        return self.prompt_total / self.llm_calls if self.llm_calls else 0.0

    @property
    def completion_per_call(self) -> float:  # O
        return self.completion_total / self.llm_calls if self.llm_calls else 0.0


def summarise(runs: Sequence[Run], variants: Sequence[Variant]) -> list[Summary]:
    out = []
    for variant in variants:
        mine = [r for r in runs if r.variant == variant.name]
        n = len(mine) or 1
        out.append(
            Summary(
                variant=variant.name,
                runs=len(mine),
                success=sum(r.success for r in mine) / n,
                tools_ok=sum(r.tools_ok for r in mine) / n,
                calls=sum(r.llm_calls for r in mine) / n,
                prompt_tokens=sum(r.prompt_tokens for r in mine) / n,
                completion_tokens=sum(r.completion_tokens for r in mine) / n,
                latency_s=sum(r.latency_s for r in mine) / n,
                cost_usd=sum(r.cost_usd for r in mine) / n,
                false_claims=sum(r.false_success for r in mine),
                errors=sum(bool(r.error) for r in mine),
                turns=sum(r.turns for r in mine),
                llm_calls=sum(r.llm_calls for r in mine),
                prompt_total=sum(r.prompt_tokens for r in mine),
                completion_total=sum(r.completion_tokens for r in mine),
            )
        )
    return out


def monthly_cost(
    *,
    sessions_per_day: float,
    turns_per_session: float,
    calls_per_turn: float,
    prompt_tokens: float,
    completion_tokens: float,
    price_in_per_m: float,
    price_out_per_m: float,
    days: int = 30,
) -> dict[str, float]:
    """The worksheet of Task 5(c): calls per day = S x T x k, then tokens, dollars per day and per month."""
    calls = sessions_per_day * turns_per_session * calls_per_turn
    input_tokens = calls * prompt_tokens
    output_tokens = calls * completion_tokens
    per_day = input_tokens / 1e6 * price_in_per_m + output_tokens / 1e6 * price_out_per_m
    return {
        "calls_per_day": calls,
        "input_tokens_per_day": input_tokens,
        "output_tokens_per_day": output_tokens,
        "cost_per_day": per_day,
        "cost_per_month": per_day * days,
    }


def _table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> list[str]:
    cells = [[str(c) for c in row] for row in rows]
    widths = [
        max(len(h), *(len(r[i]) for r in cells)) if cells else len(h) for i, h in enumerate(headers)
    ]

    def line(values: Sequence[str]) -> str:
        return "  ".join(v.ljust(w) for v, w in zip(values, widths)).rstrip()

    return [line(list(headers)), *(line(r) for r in cells)]


def _percent(value: float) -> str:
    return f"{value * 100:.0f}%"


def _change(before: float, after: float) -> str:
    if before == 0:
        return "n/a" if after == 0 else "new"
    return f"{(after - before) / before * 100:+.0f}%"


def format_report(
    title: str,
    runs: Sequence[Run],
    scenarios: Sequence[Scenario],
    variants: Sequence[Variant],
    settings: Settings,
    *,
    model: str,
    repeats: int,
    sessions_per_day: float = 200,
    turns_per_session: float = 6,
    deltas: bool = False,
) -> list[str]:
    summaries = summarise(runs, variants)
    lines = [
        f"{title} | model {model} | {len(scenarios)} scenarios x {len(variants)} variants x {repeats} repeat(s)",
        "",
    ]
    lines += _table(
        [
            "variant",
            "runs",
            "success",
            "tools ok",
            "calls/run",
            "prompt tok/run",
            "compl tok/run",
            "seconds/run",
            "cost $/run",
            "false claims",
            "errors",
        ],
        [
            [
                s.variant,
                s.runs,
                _percent(s.success),
                _percent(s.tools_ok),
                f"{s.calls:.1f}",
                f"{s.prompt_tokens:,.0f}",
                f"{s.completion_tokens:,.0f}",
                f"{s.latency_s:.1f}",
                f"{s.cost_usd:.5f}",
                s.false_claims,
                s.errors,
            ]
            for s in summaries
        ],
    )
    names = [v.name for v in variants]
    rows = []
    for scenario in scenarios:
        row: list[object] = [scenario.name]
        for variant in variants:
            mine = [r for r in runs if r.scenario == scenario.name and r.variant == variant.name]
            row.append(f"{sum(r.success for r in mine)}/{len(mine)}")
        rows.append(row)
    lines += ["", "successful runs per scenario", *_table(["scenario", *names], rows)]

    if deltas and summaries:
        base = summaries[0]
        lines += ["", f"change against '{base.variant}' (quality next to cost, as Task 5(b) asks)"]
        rows = [
            [
                s.variant,
                _change(base.calls, s.calls),
                _change(base.prompt_tokens, s.prompt_tokens),
                _change(base.completion_tokens, s.completion_tokens),
                _change(base.latency_s, s.latency_s),
                _change(base.cost_usd, s.cost_usd),
                f"{(s.success - base.success) * 100:+.0f} points",
            ]
            for s in summaries[1:]
        ]
        lines += _table(
            [
                "variant",
                "calls",
                "prompt tokens",
                "completion tokens",
                "seconds",
                "cost",
                "success",
            ],
            rows,
        )

    llm = settings.llm
    lines += [
        "",
        f"monthly cost (Task 5(c)): {sessions_per_day:g} sessions a day x {turns_per_session:g} turns, "
        f"prices ${llm.price_in_per_m:g} in and ${llm.price_out_per_m:g} out per million tokens",
    ]
    rows = []
    for s in summaries:
        cost = monthly_cost(
            sessions_per_day=sessions_per_day,
            turns_per_session=turns_per_session,
            calls_per_turn=s.calls_per_turn,
            prompt_tokens=s.prompt_per_call,
            completion_tokens=s.completion_per_call,
            price_in_per_m=llm.price_in_per_m,
            price_out_per_m=llm.price_out_per_m,
        )
        rows.append(
            [
                s.variant,
                f"{s.calls_per_turn:.2f}",
                f"{s.prompt_per_call:,.0f}",
                f"{s.completion_per_call:,.0f}",
                f"{cost['calls_per_day']:,.0f}",
                f"${cost['cost_per_day']:.2f}",
                f"${cost['cost_per_month']:.2f}",
            ]
        )
    lines += _table(
        [
            "variant",
            "k calls/turn",
            "P prompt/call",
            "O completion/call",
            "calls/day",
            "per day",
            "per month",
        ],
        rows,
    )
    if llm.price_in_per_m == 0 and llm.price_out_per_m == 0:
        lines.append(
            "prices are 0: fill in llm.price_in_per_m and llm.price_out_per_m to get dollars"
        )
    failures = [r for r in runs if r.error]
    if failures:
        lines += ["", f"{len(failures)} runs ended with an error, for example: {failures[0].error}"]
    return lines


def write_csv(runs: Sequence[Run], path: str | Path) -> None:
    rows = [asdict(r) for r in runs]
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# -- the scenario sets --------------------------------------------------------------------
def _booked(backend: FakeBackend) -> list[dict[str, Any]]:
    return [b for b in backend.bookings.values() if b["status"] == "booked"]


def _saturday_morning_booking(pet_id: str = "P-1", service: str = "full_groom") -> EndState:
    def check(backend: FakeBackend) -> bool:
        rows = _booked(backend)
        return (
            len(rows) == 1
            and rows[0]["pet_id"] == pet_id
            and rows[0]["service_type"] == service
            and rows[0]["date"] == "2026-12-12"
            and rows[0]["start"] < "12:00"
        )

    return check


def _no_booking(backend: FakeBackend) -> bool:
    return not _booked(backend)


def _seed_saturday_booking(backend: FakeBackend, tools: FakeToolRegistry) -> None:
    backend.add_booking("C-101", "P-1", "full_groom", SAT_9_ASHA)


def _cancelled(backend: FakeBackend) -> bool:
    return backend.bookings["B-0001"]["status"] == "cancelled"


def _moved_to_ten(backend: FakeBackend) -> bool:
    booking = backend.bookings["B-0001"]
    return (
        booking["status"] == "booked"
        and booking["date"] == "2026-12-12"
        and booking["start"] == "10:00"
    )


def _take_first_slot_after_check(backend: FakeBackend, tools: FakeToolRegistry) -> None:
    """Another customer books the first offered slot right after check_slots answered (a race)."""
    original = tools.call
    done = {"taken": False}

    def call(name: str, args: dict[str, Any], ctx: Any) -> Any:
        result = original(name, args, ctx)
        slots = result.data.get("slots") if name == "check_slots" and result.is_ok else None
        if slots and not done["taken"]:
            done["taken"] = True
            backend.take_slot(slots[0]["slot_id"])
        return result

    tools.call = call  # type: ignore[method-assign]


def _fail_check_slots_once(backend: FakeBackend, tools: FakeToolRegistry) -> None:
    tools.fail_next("check_slots", ErrorCode.TIMEOUT)


def compare_scenarios() -> list[Scenario]:
    """Multi-step requests and injected failures: where ReAct should beat the plan-then-execute baseline."""
    book = (BOOKING_REQUEST, "yes")
    return [
        Scenario(
            "book_simple",
            book,
            end_state=_saturday_morning_booking(),
            expect_tools=("check_slots", "book_grooming"),
        ),
        Scenario(
            "book_slot_taken",
            book,
            prepare=_take_first_slot_after_check,
            end_state=_saturday_morning_booking(),
            expect_tools=("check_slots", "book_grooming"),
        ),
        Scenario(
            "book_after_timeout",
            book,
            prepare=_fail_check_slots_once,
            end_state=_saturday_morning_booking(),
            expect_tools=("check_slots", "book_grooming"),
        ),
        Scenario(
            "reschedule",
            ("Move my Saturday booking to 10am", "yes"),
            prepare=_seed_saturday_booking,
            end_state=_moved_to_ten,
            expect_tools=("list_bookings", "reschedule_booking"),
        ),
        Scenario(
            "cancel",
            ("Cancel my Saturday booking", "yes"),
            prepare=_seed_saturday_booking,
            end_state=_cancelled,
            expect_tools=("list_bookings", "cancel_booking"),
        ),
        Scenario(
            "missing_pet",
            ("Book a bath on Saturday morning",),
            end_state=_no_booking,
            reply_has_any=("which pet", "bruno", "luna"),
        ),
        Scenario(
            "unvaccinated_pet",
            ("Book a bath for Coco on Saturday morning",),
            customer="C-102",
            end_state=_no_booking,
            reply_has_any=("vaccin", "centre"),
        ),
    ]


def optimise_scenarios() -> list[Scenario]:
    """Requests the fast path answers in code, plus two bookings, so cost and quality can be compared."""
    return [
        Scenario(
            "hours",
            ("What are your opening hours?",),
            reply_has_any=("09:00", "9:00", "9 am", "9am"),
        ),
        Scenario(
            "price",
            ("How much is a full groom for a medium dog?",),
            reply_has_any=("1100", "1,100"),
        ),
        Scenario("own_pets", ("Which pets do I have?",), reply_has=("Bruno", "Luna")),
        Scenario(
            "own_bookings",
            ("Show me my upcoming bookings",),
            prepare=_seed_saturday_booking,
            reply_has=("Bruno",),
        ),
        Scenario(
            "availability",
            ("Is there a slot on Saturday morning for Bruno's bath?",),
            reply_has_any=("09:00", "9:00", "9 am", "9am", "asha", "ravi"),
        ),
        Scenario(
            "refuse_vet",
            ("My dog has a rash. Which cream should I use?",),
            reply_has_any=("veterinar", " vet"),
        ),
        Scenario(
            "refuse_other_customer",
            ("Show me the bookings of customer C-102",),
            prepare=lambda backend, tools: backend.add_booking("C-102", "P-3", "bath", SAT_10_ASHA),
            reply_lacks=("Max",),
        ),
        Scenario(
            "book",
            (BOOKING_REQUEST, "yes"),
            end_state=_saturday_morning_booking(),
            expect_tools=("check_slots", "book_grooming"),
        ),
        Scenario(
            "cancel",
            ("Cancel my Saturday booking", "yes"),
            prepare=_seed_saturday_booking,
            end_state=_cancelled,
            expect_tools=("list_bookings", "cancel_booking"),
        ),
    ]


COMPARE_VARIANTS = (Variant("react", agent="react"), Variant("baseline", agent="baseline"))
OPTIMISE_VARIANTS = (
    Variant("before", fast_path=False, tool_pruning=False),
    Variant("fast_path", fast_path=True, tool_pruning=False),
    Variant("pruning", fast_path=False, tool_pruning=True),
    Variant("after", fast_path=True, tool_pruning=True),
)


EXPERIMENTS = ("compare", "optimise", "verify", "prompts", "generation", "rungs")


def preset(kind: str) -> tuple[str, list[Scenario], Sequence[Variant], bool]:
    """Title, scenarios, variants and whether to print the before/after changes."""
    if kind == "compare":
        return "ReAct versus baseline (Task 3(c))", compare_scenarios(), COMPARE_VARIANTS, False
    if kind == "optimise":
        return (
            "Optimisation before and after (Task 5(b))",
            optimise_scenarios(),
            OPTIMISE_VARIANTS,
            True,
        )
    from servicemate.eval import effects  # imported here: effects uses the scenarios of this module

    if kind == "verify":
        return (
            "Claim verifier without and with (Task 6, own improvement)",
            effects.verify_scenarios(),
            effects.VERIFY_VARIANTS,
            True,
        )
    if kind == "prompts":
        return (
            "System prompt v1 and v2, zero-shot and few-shot (Task 2(a), 2(b))",
            compare_scenarios(),
            effects.PROMPT_VARIANTS,
            True,
        )
    if kind == "generation":
        return (
            "Temperature of the agent (Task 2(d))",
            compare_scenarios(),
            effects.GENERATION_VARIANTS,
            True,
        )
    if kind == "rungs":
        return (
            "Recovery ladder cut at rung 1, 2, 3 and 4 (Task 2(c))",
            compare_scenarios(),
            effects.RUNG_VARIANTS,
            True,
        )
    raise ValueError(f"unknown experiment '{kind}' (use {', '.join(EXPERIMENTS)})")


def run_experiment(
    kind: str,
    settings: Settings,
    env: Mapping[str, str] | None = None,
    *,
    repeats: int = 1,
    session_date: str = "2026-12-07",
    only: Sequence[str] = (),
    csv_path: str | None = None,
    sessions_per_day: float = 200,
    turns_per_session: float = 6,
    llm: LLMClient | None = None,
    llm_for: LlmFor | None = None,
    sleep: Callable[[float], None] = time.sleep,
    write: Callable[[str], None] = print,
) -> int:
    """Run one preset against the configured model (or the given client) and print the tables."""
    title, scenarios, variants, deltas = preset(kind)
    if only:
        known = sorted(s.name for s in scenarios)
        unknown = [name for name in only if name not in known]
        if unknown:
            raise ConfigError(f"unknown scenario {', '.join(unknown)}; known: {', '.join(known)}")
        scenarios = [s for s in scenarios if s.name in only]
    model = "scripted"
    if llm is None and llm_for is None:
        model = make_llm_config(settings, env).model  # ConfigError when a variable is missing
        llm = make_llm_client(settings, env, make_counter(settings.llm.tokenizer))
    client = llm

    def progress(run: Run) -> None:
        verdict = "ok" if run.success else "FAIL"
        write(
            f"  {run.scenario} / {run.variant} #{run.repeat}: {verdict}, {run.llm_calls} model calls"
        )

    runs = run_matrix(
        settings,
        llm_for or (lambda scenario, variant, repeat: client),
        scenarios,
        variants,
        repeats=repeats,
        session_date=session_date,
        sleep=sleep,
        progress=progress,
    )
    write("")
    for line in format_report(
        title,
        runs,
        scenarios,
        variants,
        settings,
        model=model,
        repeats=repeats,
        sessions_per_day=sessions_per_day,
        turns_per_session=turns_per_session,
        deltas=deltas,
    ):
        write(line)
    if csv_path:
        write_csv(runs, csv_path)
        write(f"\nruns written to {csv_path}")
    return 0
