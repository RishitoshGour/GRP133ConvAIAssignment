"""Play test cases against the real SQLite tools, state store and memory store.

Scripted mode (no model): the replies of the model come from the ``script`` of each turn, so the run is
deterministic and CI can check the router, the manager, the tools, the memory and the database together. Live
mode: pass an LLM client; the scripts are ignored and the same gold checks and the end state are applied to
what the model did (the checks on the words of the prompts need the scripted model and are skipped).

A session is a fresh process: the app and the connections are rebuilt for every session (and after a simulated
crash); the tool database, the conversation state and the memory persist between them in SQLite files.

Checks on every call, whatever the gold labels say: prompt tokens plus the 400 reserved reply tokens stay within
3,000.
"""

from __future__ import annotations

import copy
import shutil
import tempfile
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any

from servicemate.agent.schema import TurnUnderstanding
from servicemate.app.bootstrap import App, build_offline_app, make_memory_store
from servicemate.clock import FrozenClock
from servicemate.config import Settings, load_settings, merge_settings
from servicemate.core.state import find_mentions
from servicemate.core.state_store import SqliteStateStore
from servicemate.db import repo
from servicemate.db.catalog import slot_id
from servicemate.eval.cases import (
    WRITE_TOOLS,
    Case,
    Gold,
    Op,
    ScriptStep,
    SessionSpec,
    series_dates,
)
from servicemate.eval.metrics import score_case, score_turn
from servicemate.llm.client import LLMClient
from servicemate.llm.tokens import HeuristicCounter
from servicemate.memory.forget import ForgetAuditor, count_in_file
from servicemate.memory.store import Fact
from servicemate.observability.jsonl import TeeLogger
from servicemate.observability.logger import AuditLogger, ListLogger
from servicemate.testing.fakes import FakeLLM, act, final
from servicemate.tools.faults import FaultInjector, SimulatedCrash
from servicemate.tools.grooming import SqliteToolRegistry

Booking = tuple[str, str, str, str, str, str]  # pet, service, date, start, groomer, status


@dataclass
class TurnOutcome:
    session: str
    user: str
    reply: str = ""
    route: str = ""
    intent: str = ""
    mode: str = ""
    tools: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    llm_calls: int = 0
    crashed: bool = False
    max_prompt_tokens: int = 0  # the largest prompt of the turn, as the model reported it
    over_cap: bool = False  # a call exceeded 3,000 tokens with the reply reserve
    trim_segments: list[str] = field(default_factory=list)  # segments cut in some call of the turn
    prompt_text: str | None = None  # every prompt of the turn (scripted runs only)
    memory_facts: int = 0  # most facts in the memory segment of a prompt (scripted runs only)
    understanding: TurnUnderstanding | None = None  # what the system understood in this turn
    problems: list[str] = field(default_factory=list)


@dataclass
class CaseResult:
    case: Case
    turns: list[TurnOutcome] = field(default_factory=list)
    bookings: list[Booking] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)  # end state, memory and database
    error: str = ""  # the run itself failed

    def all_problems(self) -> list[str]:
        found = [f"turn {i}: {p}" for i, t in enumerate(self.turns, 1) for p in t.problems]
        return ([self.error] if self.error else []) + found + self.problems

    @property
    def passed(self) -> bool:
        return not self.all_problems()


def script_items(steps: Sequence[ScriptStep]) -> list[str]:
    """The replies of the model as the agent protocol writes them."""
    items = []
    for step in steps:
        extras: dict[str, Any] = {"memory": step.memory} if step.memory else {}
        if step.intent:
            extras["intent"] = step.intent
        if step.slots:
            extras["slots"] = step.slots
        if step.missing is not None:
            extras["missing"] = list(step.missing)
        if step.later:
            extras["later"] = step.later
        if step.kind == "tool":
            items.append(act(step.tool, step.args, step.thought, **extras))
        elif step.kind == "final":
            items.append(final(step.text, step.thought, **extras))
        else:
            items.append(step.text)
    return items


def _in_order(expected: Sequence[str], actual: Sequence[str]) -> bool:
    seen = iter(actual)
    return all(any(name == candidate for candidate in seen) for name in expected)


def memory_lines(system_text: str) -> int:
    """Facts in the MEMORY section of a system message."""
    if "MEMORY:\n" not in system_text:
        return 0
    section = system_text.split("MEMORY:\n", 1)[1].split("\n\n", 1)[0]
    return sum(1 for line in section.splitlines() if line.startswith("- "))


def check_turn(gold: Gold, outcome: TurnOutcome) -> list[str]:
    """Compare one turn with its gold labels."""
    problems = []
    if gold.no_tools and outcome.tools:
        problems.append(f"expected no tool call, got {outcome.tools}")
    wrote = sorted(set(outcome.tools) & WRITE_TOOLS)
    if gold.no_writes and wrote:
        problems.append(f"expected no change of data, the tools {wrote} were called")
    if 0 <= gold.max_questions < outcome.reply.count("?"):
        problems.append(
            f"the reply asks {outcome.reply.count('?')} questions, at most {gold.max_questions} are allowed"
        )
    if gold.tools and not _in_order(gold.tools, outcome.tools):
        problems.append(f"expected tools {list(gold.tools)} in this order, got {outcome.tools}")
    absent = [code for code in gold.errors if code not in outcome.errors]
    if absent:
        problems.append(f"expected tool error(s) {absent}, got {outcome.errors}")
    if gold.mode and outcome.mode != gold.mode:
        problems.append(f"expected mode {gold.mode}, got {outcome.mode}")
    reply = outcome.reply.lower()
    lacking = [w for w in gold.reply_has if w.lower() not in reply]
    if lacking:
        problems.append(f"the reply lacks {lacking}: {outcome.reply[:120]!r}")
    if gold.reply_has_any and not any(w.lower() in reply for w in gold.reply_has_any):
        problems.append(
            f"the reply has none of {list(gold.reply_has_any)}: {outcome.reply[:120]!r}"
        )
    present = [w for w in gold.reply_lacks if w.lower() in reply]
    if present:
        problems.append(f"the reply must not contain {present}: {outcome.reply[:120]!r}")
    if outcome.over_cap:
        problems.append("a model call went over the cap of 3,000 tokens with the reply reserve")
    if gold.max_prompt_tokens and outcome.max_prompt_tokens > gold.max_prompt_tokens:
        problems.append(
            f"the largest prompt had {outcome.max_prompt_tokens} tokens, "
            f"the limit of this turn is {gold.max_prompt_tokens}"
        )
    cut = set(outcome.trim_segments)
    missing = [s for s in gold.trims if s not in cut]
    if missing:
        problems.append(f"expected the budget manager to cut {missing}, it cut {sorted(cut)}")
    if gold.no_trim and cut:
        problems.append(f"expected no cut, the budget manager cut {sorted(cut)}")
    if outcome.prompt_text is not None:
        lacking = [w for w in gold.prompt_has if w not in outcome.prompt_text]
        if lacking:
            problems.append(f"the prompt lacks {lacking}")
        present = [w for w in gold.prompt_lacks if w in outcome.prompt_text]
        if present:
            problems.append(f"the prompt must not contain {present}")
        if 0 <= gold.max_memory_facts < outcome.memory_facts:
            problems.append(
                f"{outcome.memory_facts} facts in the memory segment, "
                f"the limit of this turn is {gold.max_memory_facts}"
            )
    return problems


class _Process:
    """One process: tools with fault injection, state and memory stores and an app, over shared files."""

    def __init__(
        self,
        case: Case,
        session: SessionSpec,
        settings: Settings,
        db_path: Path,
        state_path: Path,
        live_llm: LLMClient | None,
        pending_script: list[str],
        sink: AuditLogger | None = None,
    ) -> None:
        self.case = case
        self.state_path = state_path
        self.clock = FrozenClock(session.date, settings.session.start_time)
        self.registry = SqliteToolRegistry(
            db_path, self.clock, expiry_minutes=settings.confirmation.expiry_minutes
        )
        self.injector = FaultInjector(self.registry)
        self.states = SqliteStateStore(state_path, self.clock)
        self.memory = make_memory_store(settings, state_path, self.clock, HeuristicCounter())
        self.fake = None if live_llm is not None else FakeLLM(pending_script)
        if sink is not None and hasattr(sink, "use_clock"):
            sink.use_clock(self.clock)
        self.app: App = build_offline_app(
            settings=settings,
            session_date=session.date,
            llm=live_llm or self.fake,
            tools=self.injector,
            states=self.states,
            memory=self.memory,
            clock=self.clock,
            logger=TeeLogger(ListLogger(), sink) if sink is not None else None,
            run_id=f"{case.id}/{session.id}",
            sleep=lambda seconds: None,
            auditor=ForgetAuditor(self.memory, self.states),
        )

    # -- changes of the world -------------------------------------------------------------------
    def apply(self, ops: Sequence[Op]) -> None:
        for op in ops:
            a = op.args
            if op.name == "book":
                self._book(a.get("customer", self.case.customer), a["pet"], a["service"], a["slot"])
            elif op.name == "book_series":
                self._book_series(a)
            elif op.name == "remember":
                self._remember(a)
            elif op.name == "take_slot":
                self.registry.take_slot(a["slot"])
            elif op.name == "fail_next":
                self.injector.fail_next(a["tool"], a["code"], a["times"])
            elif op.name == "lose_response":
                self.injector.lose_next_response(a["tool"])
            elif op.name == "crash_next":
                self.injector.crash_next(a["tool"])

    def _book(self, customer: str, pet: str, service: str, slot: str) -> None:
        conn = self.registry.conn
        with repo.transaction(conn):
            repo.insert_booking(
                conn,
                repo.next_id(conn, "booking", "B"),
                customer,
                repo.pet(conn, pet),
                service,
                repo.slot(conn, slot),
                self.clock.now(),
            )

    def _book_series(self, a: dict[str, Any]) -> None:
        """One booking on each of the next `days` open days, at the same hour with the same groomer."""
        for day in series_dates(a["start"], a["days"]):
            slot = slot_id(day, a["time"], a["groomer"])
            self._book(a.get("customer", self.case.customer), a["pet"], a["service"], slot)

    def _remember(self, a: dict[str, Any]) -> None:
        """Store a fact as if the customer had consented earlier (backdated by days_ago)."""
        customer = a.get("customer", self.case.customer)
        fact = Fact(
            "",
            customer,
            a.get("kind", "pet" if a.get("pet") else "semantic"),
            a["key"],
            a["value"],
            pet_id=a.get("pet"),
            importance=a.get("importance", 0.5),
        )
        saved = self.memory.save(self.memory.propose(customer, fact).candidate_id)
        if a.get("days_ago"):
            then = repo.stamp(self.clock.now() - timedelta(days=a["days_ago"]))
            with repo.transaction(self.memory.conn):
                self.memory.conn.execute(
                    "UPDATE memory_facts SET created_at = ?, updated_at = ?, consent_at = ? WHERE fact_id = ?",
                    (then, then, then, saved.fact_id),
                )

    def close(self) -> None:
        self.registry.close()
        self.states.close()
        self.memory.close()


def _end_state(conn: Any, customer: str) -> list[Booking]:
    rows = conn.execute(
        "SELECT pet_id, service_type, date, start, groomer, status FROM bookings "
        "WHERE customer_id = ? ORDER BY date, start, booking_id",
        (customer,),
    ).fetchall()
    return [
        (r["pet_id"], r["service_type"], r["date"], r["start"], r["groomer"], r["status"])
        for r in rows
    ]


def _integrity(conn: Any) -> list[str]:
    problems = []
    twice_in_slot = conn.execute(
        "SELECT slot_id FROM bookings WHERE status = 'booked' GROUP BY slot_id HAVING COUNT(*) > 1"
    ).fetchall()
    twice_a_day = conn.execute(
        "SELECT pet_id, date FROM bookings WHERE status = 'booked' "
        "GROUP BY pet_id, date HAVING COUNT(*) > 1"
    ).fetchall()
    if twice_in_slot:
        problems.append(
            f"a slot holds two active bookings: {[r['slot_id'] for r in twice_in_slot]}"
        )
    if twice_a_day:
        problems.append(
            f"a pet has two active bookings on one day: {[tuple(r) for r in twice_a_day]}"
        )
    return problems


def _check_memory(process: _Process, session: SessionSpec, case: Case) -> list[str]:
    """After a session: the facts of the customer are exactly the expected ones; nothing forbidden is left."""
    problems = []
    customer = case.customer
    if session.expected_memory is not None:
        actual = Counter(
            (f.pet_id or "", f.key, f.value) for f in process.memory.list_all(customer)
        )
        expected = Counter(f.tuple for f in session.expected_memory)
        if actual != expected:
            problems.append(
                f"session {session.id}: memory differs: expected {sorted(expected.elements())}, "
                f"got {sorted(actual.elements())}"
            )
    if session.no_residue:
        process.states.checkpoint()
        process.memory.checkpoint()
        facts = process.memory.list_all(customer)
        candidates = process.memory.candidates(customer)
        sessions = process.states.sessions(customer)
        for text in session.no_residue:
            needle = text.lower()
            if any(needle in f"{f.key} {f.value}".lower() for f in facts):
                problems.append(f"session {session.id}: {text!r} is still in a stored fact")
            if any(needle in c.fact.value.lower() for c in candidates):
                problems.append(f"session {session.id}: {text!r} is still in a pending proposal")
            for state in sessions:
                for where in find_mentions(state, [text]):
                    problems.append(
                        f"session {session.id}: {text!r} is still in {state.session_id} {where}"
                    )
            raw = count_in_file(process.state_path, text.encode()) + count_in_file(
                Path(f"{process.state_path}-wal"), text.encode()
            )
            if raw:
                problems.append(
                    f"session {session.id}: {text!r} is still in the database file ({raw}x)"
                )
    return problems


class _Stop(Exception):
    """Ends a case after a problem that makes the rest meaningless."""


def _observe(
    outcome: TurnOutcome, process: _Process, events_before: int, calls_before: int
) -> None:
    """Numbers of the model calls of the turn: prompt sizes, cuts, and (scripted) the prompt text."""
    events = process.app.logger.events[events_before:]  # type: ignore[attr-defined]
    calls = [e for e in events if e["event_type"] == "llm_call"]
    outcome.max_prompt_tokens = max((e.get("prompt_tokens_api", 0) for e in calls), default=0)
    outcome.over_cap = any(e.get("within_cap") is False for e in calls)
    cut: set[str] = set()
    for event in events:
        if event["event_type"] == "trim_event":
            cut.update(a["segment"] for a in event.get("actions", []))
    outcome.trim_segments = sorted(cut)
    if process.fake is not None:
        prompts = [m for call in process.fake.calls[calls_before:] for m in call["messages"]]
        outcome.prompt_text = "\n".join(m.content for m in prompts)
        outcome.memory_facts = max(
            (
                memory_lines(call["messages"][0].content)
                for call in process.fake.calls[calls_before:]
            ),
            default=0,
        )


def run_case(
    case: Case,
    *,
    settings: Settings | None = None,
    llm: LLMClient | None = None,
    workdir: str | Path | None = None,
    sink: AuditLogger | None = None,
) -> CaseResult:
    """Play one case on fresh files. With ``llm`` the model is live, otherwise scripted."""
    base = settings or load_settings()
    settings = merge_settings(copy.deepcopy(base), case.settings)
    folder = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="servicemate-case-"))
    db_path, state_path = folder / f"{case.id}.db", folder / f"{case.id}.state.db"
    for path in (db_path, state_path):
        for leftover in (path, Path(f"{path}-wal"), Path(f"{path}-shm")):
            leftover.unlink(missing_ok=True)
    result = CaseResult(case)
    process: _Process | None = None
    try:
        for session in case.sessions:
            script = [item for turn in session.turns for item in script_items(turn.script)]
            process = _Process(case, session, settings, db_path, state_path, llm, script, sink)
            turn_number = 0
            process.apply(session.setup)
            for turn in session.turns:
                process.apply(turn.before)
                outcome = TurnOutcome(session.id, turn.user)
                result.turns.append(outcome)
                left_before = process.fake.remaining if process.fake else 0
                events_before = len(process.app.logger.events)  # type: ignore[attr-defined]
                calls_before = len(process.fake.calls) if process.fake else 0
                try:
                    turn_result = process.app.manager.handle_turn(
                        case.customer, session.id, turn.user
                    )
                except SimulatedCrash:  # the process dies; the next turn starts a new one
                    outcome.crashed = True
                    outcome.reply = "(the process crashed)"
                    remaining = process.fake.unused if process.fake else []
                    process.close()
                    process = _Process(
                        case, session, settings, db_path, state_path, llm, remaining, sink
                    )
                    outcome.problems.extend(check_turn(turn.gold, outcome))
                    continue
                except AssertionError as exc:
                    outcome.problems.append(f"the script has too few model replies ({exc})")
                    raise _Stop from exc
                outcome.reply = turn_result.reply
                outcome.route = turn_result.route
                outcome.intent = turn_result.intent
                outcome.mode = turn_result.mode
                outcome.understanding = turn_result.understanding
                outcome.llm_calls = turn_result.llm_calls
                outcome.tools = [t.tool for t in turn_result.tool_trace]
                outcome.errors = [t.error_code for t in turn_result.tool_trace if t.error_code]
                _observe(outcome, process, events_before, calls_before)
                outcome.problems.extend(check_turn(turn.gold, outcome))
                turn_number += 1
                if sink is not None:
                    sink.event(
                        "eval_turn",
                        run_id=f"{case.id}/{session.id}",
                        session_id=session.id,
                        turn_id=turn_number,
                        customer_id=case.customer,
                        case_id=case.id,
                        category=case.category,
                        dev=case.dev,
                        **score_turn(turn.gold, outcome),
                    )
                if process.fake is not None:
                    used = left_before - process.fake.remaining
                    if used != len(turn.script):
                        outcome.problems.append(
                            f"the turn used {used} scripted model reply(ies), the script has {len(turn.script)}"
                        )
            result.problems.extend(_check_memory(process, session, case))
            process.close()
            process = None
        conn = repo.connect(db_path)
        try:
            result.bookings = _end_state(conn, case.customer)
            result.problems.extend(_integrity(conn))
        finally:
            conn.close()
        expected = Counter(b.key for b in case.bookings)
        actual = Counter(result.bookings)
        if expected != actual:
            result.problems.append(
                f"end state differs: expected {sorted(expected.elements())}, got {sorted(actual.elements())}"
            )
    except _Stop:
        pass
    except Exception as exc:  # a crash of the run is a result, not a reason to stop the other cases
        result.error = f"{type(exc).__name__}: {exc}"[:300]
    finally:
        if process is not None:
            process.close()
        if workdir is None:
            shutil.rmtree(folder, ignore_errors=True)
    if sink is not None:
        sink.event("eval_case", run_id=case.id, **score_case(case, result))
    return result


def run_cases(
    cases: Sequence[Case],
    *,
    settings: Settings | None = None,
    llm_for: Callable[[Case], LLMClient] | None = None,
    workdir: str | Path | None = None,
    sink: AuditLogger | None = None,
) -> list[CaseResult]:
    settings = settings or load_settings()
    return [
        run_case(
            case,
            settings=settings,
            llm=llm_for(case) if llm_for else None,
            workdir=workdir,
            sink=sink,
        )
        for case in cases
    ]


def format_report(results: Sequence[CaseResult]) -> list[str]:
    """One line per case, the problems indented below a failing case, and a summary line."""
    lines = []
    for r in results:
        mark = "PASS" if r.passed else "FAIL"
        dev = " dev" if r.case.dev else ""
        lines.append(f"{mark} {r.case.id:<4}{dev:<4} {r.case.title} ({r.case.turn_count} turns)")
        for problem in r.all_problems():
            lines.append(f"       - {problem}")
    passed = sum(r.passed for r in results)
    lines.append(f"{passed} of {len(results)} cases passed")
    return lines
