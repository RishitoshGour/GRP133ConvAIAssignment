"""Composition root: one place that wires the real implementations; tests wire fakes.

M1 provides the LLM client, token counter, clock, prompt packing choice, router, agents and manager. M2
provides the tool registry, M3 the state and memory stores, the budget manager and the short-term
strategies; the audit logger (M4) is passed in until it exists. build_offline_app wires the fakes (or any
real component) for tests, CI and the demo.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from servicemate.agent.base import AgentConfig
from servicemate.agent.baseline import BaselineAgent
from servicemate.agent.protocol import (
    BASELINE_PLAN_PROTOCOL,
    BASELINE_REPLY_PROTOCOL,
    REACT_PROTOCOL,
    build_system_text,
    load_fewshot,
    load_persona,
)
from servicemate.agent.react import ReActAgent
from servicemate.checks.validators import StepValidator
from servicemate.checks.verifier import ClaimGuard, ClaimVerifier
from servicemate.clock import Clock, FrozenClock, SessionClock
from servicemate.config import Settings, load_settings, make_llm_client
from servicemate.core.budget import make_packer
from servicemate.core.manager import ConversationManager, ManagerConfig
from servicemate.core.router import IntentRouter
from servicemate.core.shortterm import ShortTermStrategy, make_strategy
from servicemate.core.state import StateStore
from servicemate.core.state_store import SqliteStateStore
from servicemate.core.summary import ExtractiveSummariser, LlmSummariser
from servicemate.llm.client import LLMClient
from servicemate.llm.tokens import TokenCounter, make_counter
from servicemate.memory.forget import ForgetAuditor
from servicemate.memory.ranking import RankingWeights, make_ranker
from servicemate.memory.sqlite_store import SqliteMemoryStore
from servicemate.memory.store import MemoryStore
from servicemate.observability.logger import AuditLogger, ListLogger
from servicemate.testing.fakes import (
    FakeBackend,
    FakeLLM,
    FakeToolRegistry,
    InMemoryMemoryStore,
    InMemoryStateStore,
    ScriptItem,
)
from servicemate.tools.grooming import SqliteToolRegistry
from servicemate.tools.registry import ToolRegistry


class MissingComponent(RuntimeError):
    pass


def make_short_term(settings: Settings, llm: LLMClient, counter: TokenCounter) -> ShortTermStrategy:
    """The short-term memory strategy of memory.short_term (S1, S2 or S3)."""
    mem = settings.memory
    summariser = None
    if mem.short_term == "s2":
        extractive = ExtractiveSummariser(counter)
        summariser = (
            extractive
            if mem.summariser == "extractive"
            else LlmSummariser(
                llm, counter, extractive, max_tokens=200, prompt_limit=settings.budget.prompt_target
            )
        )
    return make_strategy(
        mem.short_term,
        pairs=settings.agent.recent_turn_pairs,
        summariser=summariser,
        recent_pairs=mem.s2_recent_pairs,
        every=mem.summary_every,
        summary_tokens=mem.summary_tokens,
    )


def make_memory_store(
    settings: Settings, path: str | Path, clock: Clock, counter: TokenCounter
) -> SqliteMemoryStore:
    mem = settings.memory
    weights = RankingWeights(
        mem.weight_relevance, mem.weight_recency, mem.weight_importance, mem.recency_days
    )
    return SqliteMemoryStore(
        path,
        clock,
        counter,
        ranker=make_ranker(mem.ranking, weights),
        top_k=mem.top_k,
        min_relevance=mem.min_relevance,
    )


@dataclass
class App:
    manager: ConversationManager
    llm: LLMClient
    tools: ToolRegistry
    states: StateStore
    memory: MemoryStore
    logger: AuditLogger
    clock: Clock
    counter: TokenCounter
    settings: Settings
    run_id: str


def assemble(
    settings: Settings,
    *,
    llm: LLMClient,
    tools: ToolRegistry,
    states: StateStore,
    memory: MemoryStore,
    logger: AuditLogger,
    clock: Clock,
    counter: TokenCounter,
    verifier: ClaimVerifier | None = None,
    run_id: str = "",
    persona_path: str | None = None,
    sleep: Any = time.sleep,
    auditor: ForgetAuditor | None = None,
    short_term: ShortTermStrategy | None = None,
) -> App:
    persona = load_persona(persona_path or settings.prompt.persona_file or None)
    fewshot = load_fewshot(settings.prompt.fewshot_file, settings.prompt.fewshot)
    budget = settings.budget
    agent_cfg = AgentConfig(
        max_steps=settings.agent.max_steps,
        temperature=settings.agent.temperature,
        max_tokens=settings.agent.max_tokens,
        recovery_rungs=settings.checks.recovery_rungs,
        retry_wait_s=settings.agent.tool_retry_wait_s,
        context_total=budget.context_total,
        reply_reserve=budget.reply_reserve,
    )
    validator = (
        StepValidator(max_reply_chars=settings.checks.max_reply_chars)
        if settings.checks.validators
        else None
    )
    prompts = make_packer(
        budget.packer,
        counter,
        budget.prompt_target,
        memory_k=settings.memory.top_k,
        window_pairs=settings.agent.recent_turn_pairs,
    )
    react = ReActAgent(
        llm=llm,
        tools=tools,
        prompts=prompts,
        logger=logger,
        config=agent_cfg,
        system_text=build_system_text(persona, REACT_PROTOCOL, fewshot),
        validator=validator,
        sleep=sleep,
    )
    baseline = BaselineAgent(
        llm=llm,
        tools=tools,
        prompts=prompts,
        logger=logger,
        config=agent_cfg,
        plan_system=build_system_text(persona, BASELINE_PLAN_PROTOCOL),
        reply_system=build_system_text(persona, BASELINE_REPLY_PROTOCOL),
        sleep=sleep,
    )
    manager = ConversationManager(
        tools=tools,
        state_store=states,
        memory=memory,
        agents={"react": react, "baseline": baseline},
        logger=logger,
        clock=clock,
        router=IntentRouter(),
        verifier=verifier or ClaimGuard(logger, enforce=settings.checks.claim_verifier),
        config=ManagerConfig(
            agent=settings.agent.kind,
            recent_turn_pairs=settings.agent.recent_turn_pairs,
            memory_tokens=budget.memory_tokens,
            read_back=settings.confirmation.read_back,
            retry_wait_s=settings.agent.tool_retry_wait_s,
            fast_path=settings.optimisations.fast_path,
            tool_pruning=settings.optimisations.tool_pruning,
        ),
        run_id=run_id,
        sleep=sleep,
        short_term=short_term or make_short_term(settings, llm, counter),
        auditor=auditor,
    )
    return App(manager, llm, tools, states, memory, logger, clock, counter, settings, run_id)


def build_app(
    settings: Settings,
    *,
    session_date: str | date,
    tools: ToolRegistry | None = None,
    state_store: StateStore | None = None,
    memory: MemoryStore | None = None,
    logger: AuditLogger | None = None,
    llm: LLMClient | None = None,
    verifier: ClaimVerifier | None = None,
    run_id: str = "",
    persona_path: str | None = None,
    auditor: ForgetAuditor | None = None,
) -> App:
    """Real wiring: the caller supplies the tools, the stores and the logger (build_dev_app builds them from file names)."""
    owners = (
        ("tools", tools, "M2: db/ and tools/grooming.py"),
        ("state_store", state_store, "M3: core/state_store.py SQLite store"),
        ("memory", memory, "M3: memory/sqlite_store.py"),
        ("logger", logger, "M4: observability/logger.py JSONL writer"),
    )
    missing = [f"{name} ({owner})" for name, value, owner in owners if value is None]
    if missing:
        raise MissingComponent("not available yet: " + ", ".join(missing))
    counter = make_counter(settings.llm.tokenizer)
    clock = SessionClock(session_date, settings.session.start_time)
    return assemble(
        settings,
        llm=llm or make_llm_client(settings, counter=counter),
        tools=tools,
        states=state_store,
        memory=memory,
        logger=logger,
        clock=clock,
        counter=counter,
        verifier=verifier,
        run_id=run_id,
        persona_path=persona_path,
        auditor=auditor,
    )


def build_dev_app(
    settings: Settings,
    *,
    session_date: str | date,
    env: Mapping[str, str] | None = None,
    run_id: str = "dev",
    persona_path: str | None = None,
    llm: LLMClient | None = None,
    backend: FakeBackend | None = None,
    db_path: str | Path | None = None,
    state_db: str | Path | None = None,
    sleep: Any = time.sleep,
    logger: AuditLogger | None = None,
) -> App:
    """Real model, in-memory log (or the given logger); fake tools or the real SQLite tools (db_path);
    in-memory state and memory or the SQLite stores (state_db), which keep the conversation and the memory
    between runs.
    """
    counter = make_counter(settings.llm.tokenizer)
    clock = SessionClock(session_date, settings.session.start_time)
    tools: ToolRegistry
    if db_path is not None:
        tools = SqliteToolRegistry(
            db_path, clock, expiry_minutes=settings.confirmation.expiry_minutes
        )
    else:
        tools = FakeToolRegistry(
            backend, clock, expiry_minutes=settings.confirmation.expiry_minutes
        )
    states: StateStore
    memory: MemoryStore
    auditor: ForgetAuditor | None = None
    if state_db is not None:
        states = SqliteStateStore(state_db, clock)
        sqlite_memory = make_memory_store(settings, state_db, clock, counter)
        memory = sqlite_memory
        auditor = ForgetAuditor(sqlite_memory, states)
    else:
        states, memory = InMemoryStateStore(), InMemoryMemoryStore(clock, counter)
    return assemble(
        settings,
        llm=llm or make_llm_client(settings, env, counter),
        tools=tools,
        states=states,
        memory=memory,
        logger=logger or ListLogger(),
        clock=clock,
        counter=counter,
        run_id=run_id,
        persona_path=persona_path,
        sleep=sleep,
        auditor=auditor,
    )


def build_offline_app(
    script: Sequence[ScriptItem] = (),
    *,
    settings: Settings | None = None,
    session_date: str | date = "2026-12-07",
    backend: FakeBackend | None = None,
    states: StateStore | None = None,
    memory: MemoryStore | None = None,
    logger: AuditLogger | None = None,
    clock: Clock | None = None,
    llm: LLMClient | None = None,
    verifier: ClaimVerifier | None = None,
    run_id: str = "offline",
    sleep: Any = lambda seconds: None,
    tools: ToolRegistry | None = None,
    auditor: ForgetAuditor | None = None,
) -> App:
    """Scripted model and in-memory stores and log by default; tools may be any registry."""
    settings = settings or load_settings()
    clock = clock or FrozenClock(session_date, settings.session.start_time)
    counter = make_counter("heuristic")
    tools = tools or FakeToolRegistry(
        backend, clock, expiry_minutes=settings.confirmation.expiry_minutes
    )
    return assemble(
        settings,
        llm=llm or FakeLLM(script, counter=counter),
        tools=tools,
        states=states or InMemoryStateStore(),
        memory=memory or InMemoryMemoryStore(clock),
        logger=logger or ListLogger(),
        clock=clock,
        counter=counter,
        verifier=verifier,
        run_id=run_id,
        sleep=sleep,
        auditor=auditor,
    )
