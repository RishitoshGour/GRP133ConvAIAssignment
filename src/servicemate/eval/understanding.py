"""The understanding probe: how well does a model read a customer's message? (Task 2(b), prompting approaches)

The probe asks the model for the TurnUnderstanding of every labelled turn of the test cases, one call per turn,
without tools and without conversation history: today's date, the customer's pets and the message. The answer is
compared with the gold labels (intent, entities, missing details). Two prompting approaches are compared on the
same turns: zero-shot (the rules and the format) and few-shot (the same plus k worked examples), with either
prompt file. The harder cases (missing details, several asks) are reported separately.

Every call and every score is written to the log (`llm_call` and `eval_turn` events with `purpose` probe), so the
comparison table can be recomputed from the logs with `python -m servicemate eval report`.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from servicemate.agent.decision import extract_json_object
from servicemate.agent.protocol import load_persona
from servicemate.agent.schema import (
    UNDERSTANDING_PROTOCOL,
    TurnUnderstanding,
    canonical_intent,
    parse_understanding,
    understanding_errors,
)
from servicemate.core.router import classify_confirmation
from servicemate.db import seed
from servicemate.eval.cases import Case, Gold
from servicemate.eval.metrics import entity_counts, prf
from servicemate.llm.client import LLMClient, LLMError, Message
from servicemate.observability.logger import AuditLogger

HARD = ("A", "B")
SKIPPED_INTENTS = (
    "confirm_yes",
    "confirm_no",
)  # answers to a question: the router handles them, no model reads them


@dataclass(frozen=True)
class ProbeTurn:
    case_id: str
    category: str
    dev: bool
    session: str
    number: int  # 1-based inside the session
    customer: str
    today: str
    user: str
    gold: Gold


@dataclass
class ProbeRecord:
    turn: ProbeTurn
    raw: str = ""
    understanding: TurnUnderstanding | None = None
    valid_json: bool = False
    repaired: bool = False
    value_errors: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    model_id: str = ""
    error: str = ""


@dataclass
class ProbeResult:
    name: str
    records: list[ProbeRecord] = field(default_factory=list)


def probe_turns(cases: Sequence[Case]) -> list[ProbeTurn]:
    """The labelled turns that a model has to read: those with a gold intent, except yes and no answers."""
    out = []
    for case in cases:
        for session in case.sessions:
            for number, turn in enumerate(session.turns, start=1):
                if not turn.gold.intent or turn.gold.intent in SKIPPED_INTENTS:
                    continue
                if classify_confirmation(turn.user) in ("yes", "no"):
                    continue  # depends on the question before it: the router reads such an answer
                out.append(
                    ProbeTurn(
                        case.id,
                        case.category,
                        case.dev,
                        session.id,
                        number,
                        case.customer,
                        session.date,
                        turn.user,
                        turn.gold,
                    )
                )
    return out


def _pets_text(customer: str) -> str:
    pets = [f"{row[2]} ({row[3]}, {row[5]})" for row in seed.FIXED_PETS if row[1] == customer]
    return ", ".join(pets) if pets else "none known"


def user_message(turn: ProbeTurn) -> str:
    day = date.fromisoformat(turn.today)
    return (
        f"Today is {day.strftime('%A')} {turn.today}.\n"
        f"The customer's pets: {_pets_text(turn.customer)}.\n"
        f"Customer message: {turn.user}"
    )


def fewshot_probe_text(path: str | Path | None, count: int) -> str:
    """The first `count` examples of the few-shot file, written in the format of the probe."""
    if not path or count <= 0:
        return ""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    blocks = []
    for item in (data.get("examples", []) if isinstance(data, dict) else [])[:count]:
        reply = item.get("reply", {})
        answer = {
            "intent": reply.get("intent", ""),
            "entities": reply.get("slots", {}),
            "missing": reply.get("missing", []),
            "ask": reply.get("final", "") if reply.get("missing") else "",
        }
        blocks.append(
            f"Example (today is {item.get('today', '')}):\nCustomer message: {item.get('customer', '')}\n"
            f"Answer: {json.dumps(answer, separators=(',', ':'), ensure_ascii=True)}"
        )
    return "EXAMPLES (the format only):\n" + "\n\n".join(blocks) if blocks else ""


def probe_system(persona_file: str | None, fewshot_file: str | None, fewshot: int) -> str:
    parts = [load_persona(persona_file or None).strip(), UNDERSTANDING_PROTOCOL]
    examples = fewshot_probe_text(fewshot_file, fewshot)
    if examples:
        parts.append(examples)
    return "\n\n".join(parts)


def ask_one(
    llm: LLMClient, system: str, turn: ProbeTurn, *, temperature: float = 0.0, max_tokens: int = 250
) -> ProbeRecord:
    record = ProbeRecord(turn)
    try:
        result = llm.complete(
            [Message("system", system), Message("user", user_message(turn))],
            max_tokens=max_tokens,
            temperature=temperature,
            response_format={"type": "json_object"},
        )
    except LLMError as exc:
        record.error = str(exc)[:120]
        return record
    record.raw = result.text
    record.prompt_tokens, record.completion_tokens = result.prompt_tokens, result.completion_tokens
    record.latency_ms, record.cost_usd, record.model_id = (
        result.latency_ms,
        result.cost_usd,
        result.model_id,
    )
    obj, repaired = extract_json_object(result.text)
    if obj is None:
        return record
    understood, errors = parse_understanding(obj)
    if understood is None:
        return record
    understood = TurnUnderstanding(
        canonical_intent(understood.intent), understood.entities, understood.missing, understood.ask
    )
    record.understanding, record.valid_json, record.repaired = understood, True, repaired
    record.value_errors = len(understanding_errors(understood))
    return record


def score_record(record: ProbeRecord) -> dict[str, Any]:
    """The scored fields of one probe answer (the same names as an eval_turn event of a case run)."""
    gold, understood = record.turn.gold, record.understanding
    tp, fp, fn = entity_counts(gold.entities, understood.entities if understood else {})
    return {
        "case_id": record.turn.case_id,
        "category": record.turn.category,
        "dev": record.turn.dev,
        "gold_intent": gold.intent,
        "pred_intent": understood.intent if understood else "",
        "ent_tp": tp,
        "ent_fp": fp,
        "ent_fn": fn,
        "gold_clarify": bool(gold.missing),
        "pred_clarify": bool(understood and understood.missing),
        "tools_ok": None,
        "refusal_expected": gold.intent == "out_of_scope",
        "refused": bool(understood and understood.intent == "out_of_scope"),
        "purpose": "probe",
        "valid_json": record.valid_json,
        "repaired": record.repaired,
        "value_errors": record.value_errors,
    }


def run_probe(
    turns: Sequence[ProbeTurn],
    llm: LLMClient,
    system: str,
    *,
    name: str = "probe",
    temperature: float = 0.0,
    sink: AuditLogger | None = None,
    repeats: int = 1,
) -> ProbeResult:
    result = ProbeResult(name)
    for repeat in range(repeats):
        for turn in turns:
            record = ask_one(llm, system, turn, temperature=temperature)
            result.records.append(record)
            if sink is None:
                continue
            ids = {
                "run_id": f"{turn.case_id}/{turn.session}/{name}/{repeat + 1}",
                "session_id": turn.session,
                "turn_id": turn.number,
                "customer_id": turn.customer,
            }
            sink.event(
                "llm_call",
                purpose="probe",
                model_id=record.model_id or "none",
                temperature=temperature,
                prompt_tokens_api=record.prompt_tokens,
                completion_tokens=record.completion_tokens,
                latency_ms=record.latency_ms,
                cost_usd=record.cost_usd,
                within_cap=record.prompt_tokens + 400 <= 3000,
                text=record.raw,
                **ids,
            )
            sink.event("eval_turn", **ids, **score_record(record))
    return result


def probe_metrics(records: Sequence[ProbeRecord]) -> dict[str, float | int | None]:
    """Intent accuracy, slot F1, clarification precision and recall, validity and tokens of a probe run."""
    n = len(records)
    scored = [score_record(r) for r in records]
    tp, fp, fn = (sum(s[k] for s in scored) for k in ("ent_tp", "ent_fp", "ent_fn"))
    ctp = sum(1 for s in scored if s["gold_clarify"] and s["pred_clarify"])
    cfp = sum(1 for s in scored if not s["gold_clarify"] and s["pred_clarify"])
    cfn = sum(1 for s in scored if s["gold_clarify"] and not s["pred_clarify"])
    slot_p, slot_r, slot_f1 = prf(tp, fp, fn)
    clar_p, clar_r, _ = prf(ctp, cfp, cfn)
    return {
        "turns": n,
        "intent_accuracy": (
            sum(s["gold_intent"] == s["pred_intent"] for s in scored) / n if n else None
        ),
        "slot_precision": slot_p,
        "slot_recall": slot_r,
        "slot_f1": slot_f1,
        "clarification_precision": clar_p if ctp + cfp else None,
        "clarification_recall": clar_r if ctp + cfn else None,
        "valid_json": sum(r.valid_json for r in records) / n if n else None,
        "repaired": sum(r.repaired for r in records) / n if n else None,
        "value_errors": sum(r.value_errors > 0 for r in records) / n if n else None,
        "prompt_tokens": sum(r.prompt_tokens for r in records) / n if n else None,
        "completion_tokens": sum(r.completion_tokens for r in records) / n if n else None,
        "latency_ms": sum(r.latency_ms for r in records) / n if n else None,
    }


def probe_table(results: Sequence[ProbeResult]) -> list[list[str]]:
    """One row per variant and subset: all turns, the harder cases (A, B) and the others."""
    header = [
        "variant",
        "subset",
        "turns",
        "intent acc",
        "slot F1",
        "clarif P",
        "clarif R",
        "valid JSON",
        "prompt tok",
        "ms/call",
    ]

    def pct(value: float | None) -> str:
        return "n/a" if value is None else f"{value * 100:.1f}%"

    rows = [header]
    for result in results:
        subsets = {
            "all": list(result.records),
            "harder (A, B)": [r for r in result.records if r.turn.category in HARD],
            "other": [r for r in result.records if r.turn.category not in HARD],
        }
        for label, records in subsets.items():
            m = probe_metrics(records)
            rows.append(
                [
                    result.name,
                    label,
                    str(m["turns"]),
                    pct(m["intent_accuracy"]),  # type: ignore[arg-type]
                    pct(m["slot_f1"]) if records else "n/a",  # type: ignore[arg-type]
                    pct(m["clarification_precision"]),  # type: ignore[arg-type]
                    pct(m["clarification_recall"]),  # type: ignore[arg-type]
                    pct(m["valid_json"]),  # type: ignore[arg-type]
                    f"{m['prompt_tokens']:,.0f}" if records else "n/a",
                    f"{m['latency_ms']:,.0f}" if records else "n/a",
                ]
            )
    return rows
