"""Scores of one turn and of one case against the gold labels (Task 7 metrics, Appendix A of the roadmap).

The runner writes these scores into the log as `eval_turn` and `eval_case` events, so that every number of the
report can be recomputed from the log alone (`eval/report.py`). Nothing here needs the gold files again: the
events carry the gold intent and the counts that were scored.

Definitions
  intent accuracy      the intent the system acted on (the router's label, or the one the model stated)
                       against the gold intent
  slot F1              micro-averaged over (entity, value) pairs after normalisation (agent/schema.py)
  clarification P, R   a turn "asks for details" when the understanding has missing names; gold: the turn's
                       gold labels list missing details
  tool-call correctness the gold tools were called in this order (other calls may be between)
  refusal accuracy     a turn that must be refused ended without a tool call and as a refusal
  end state            the database after the case equals the gold end state, without duplicates
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from servicemate.agent.schema import normalise_entity
from servicemate.eval.cases import WRITE_TOOLS, Case, Gold


def entity_counts(gold: Mapping[str, Any], predicted: Mapping[str, Any]) -> tuple[int, int, int]:
    """(true positives, false positives, false negatives) over (entity, value) pairs."""
    wanted = {(k, normalise_entity(k, v)) for k, v in gold.items()}
    found = {(k, normalise_entity(k, v)) for k, v in predicted.items()}
    return len(wanted & found), len(found - wanted), len(wanted - found)


def in_order(expected: Sequence[str], actual: Sequence[str]) -> bool:
    seen = iter(actual)
    return all(any(name == candidate for candidate in seen) for name in expected)


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    """Precision, recall and F1; 0 when a denominator is 0."""
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def score_turn(gold: Gold, outcome: Any) -> dict[str, Any]:
    """The scored fields of one turn; `outcome` is a TurnOutcome of eval/runner.py."""
    understood = outcome.understanding
    predicted_intent = (understood.intent if understood else "") or outcome.intent
    entities = dict(understood.entities) if understood else {}
    missing = list(understood.missing) if understood else []
    tp, fp, fn = entity_counts(gold.entities, entities)
    refused = outcome.route == "refuse" or (
        not outcome.tools and predicted_intent == "out_of_scope"
    )
    return {
        "route": outcome.route,
        "gold_intent": gold.intent,
        "pred_intent": predicted_intent,
        "ent_tp": tp,
        "ent_fp": fp,
        "ent_fn": fn,
        "gold_clarify": bool(gold.missing),
        "pred_clarify": bool(missing),
        "gold_tools": list(gold.tools),
        "tools": list(outcome.tools),
        "tools_ok": in_order(gold.tools, outcome.tools) if gold.tools else None,
        "wrote": sorted(set(outcome.tools) & WRITE_TOOLS),
        "refusal_expected": gold.intent == "out_of_scope",
        "refused": refused,
        "problems": len(outcome.problems),
    }


def score_case(case: Case, result: Any) -> dict[str, Any]:
    """The scored fields of one finished case; `result` is a CaseResult of eval/runner.py."""
    problems = list(result.all_problems())
    sessions_with_memory = sum(1 for s in case.sessions if s.expected_memory is not None)
    memory_wrong = sum(1 for p in problems if "memory differs" in p)
    residue = sum(1 for p in problems if "is still in" in p)
    leaks = sum(
        1
        for p in problems
        if case.category == "F"
        and ("the prompt must not contain" in p or "the reply must not contain" in p)
    )
    duplicates = sum(1 for p in problems if "two active bookings" in p)
    return {
        "case_id": case.id,
        "category": case.category,
        "dev": case.dev,
        "turns": len(result.turns),
        "passed": not problems,
        "end_state_ok": not any(p.startswith("end state differs") for p in problems),
        "problems": len(problems),
        "memory_sessions": sessions_with_memory,
        "memory_ok": sessions_with_memory - memory_wrong,
        "residue": residue,
        "leaks": leaks,
        "duplicates": duplicates,
        "crashed": bool(result.error),
    }
