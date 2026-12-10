"""Report numbers computed from the log alone (Task 7, "the numbers of the report come from the log").

`compute_report(records)` reads the records of one log (or one batch) and returns every number of the metrics
list of the roadmap with the count it is based on. `compare` puts several logs side by side (one column per
model, prompt or setting), `write_csv` and `to_markdown` produce the tables of the report.

Where the numbers come from
  eval_turn, eval_case     the scores of `eval/metrics.py` (intent, slots, clarification, tools, refusals, end
                           state, memory, forgetting, leakage, duplicates)
  tool_call                confirmation compliance (a write ran only with a pending proposal before it)
  claim_check              false success claims drafted by the model and reaching the customer
  llm_call, turn_end       tokens per turn, calls within the cap, latency, cost
  validation, recovery     failures of the checks and what each rung of the ladder repaired
  trim_event               tokens per prompt segment and what the budget manager cut
"""

from __future__ import annotations

import csv
import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from servicemate.checks.recovery import RUNG_NAMES, recovery_summary
from servicemate.eval.metrics import prf

HARD = ("A", "B")  # the categories of the harder cases: missing details and several asks
SEGMENTS = ("system", "tools", "state", "memory", "summary", "recent", "scratchpad", "user")


@dataclass(frozen=True)
class Row:
    section: str
    name: str
    value: float | None
    n: int  # what the value is based on
    target: str = ""
    unit: str = ""


@dataclass
class Report:
    name: str
    rows: list[Row] = field(default_factory=list)
    by_category: dict[str, dict[str, float | int]] = field(default_factory=dict)
    segments: dict[str, float] = field(default_factory=dict)  # mean tokens per prompt segment
    trims: dict[str, int] = field(default_factory=dict)  # cuts per segment
    recovery: dict[int, dict[str, int]] = field(default_factory=dict)
    models: list[str] = field(default_factory=list)

    def value(self, name: str) -> float | None:
        return next((r.value for r in self.rows if r.name == name), None)

    def row(self, name: str) -> Row:
        return next(r for r in self.rows if r.name == name)


def percentile(values: Sequence[float], p: float) -> float | None:
    """The p-th percentile (0 to 100) with linear interpolation; None for no values."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (len(ordered) - 1) * p / 100
    low, high = int(rank), min(int(rank) + 1, len(ordered) - 1)
    return float(ordered[low] + (ordered[high] - ordered[low]) * (rank - low))


def _share(hit: int, total: int) -> float | None:
    return hit / total if total else None


def _of(records: Iterable[Mapping[str, Any]], kind: str) -> list[Mapping[str, Any]]:
    return [r for r in records if r.get("event_type") == kind]


def confirmation_compliance(tool_calls: Sequence[Mapping[str, Any]]) -> tuple[int, int]:
    """(compliant writes, violating writes): a write may only run after its proposal, with the customer's yes."""
    proposed: set[tuple[Any, Any, Any]] = set()
    compliant = violating = 0
    for call in tool_calls:
        if call.get("kind") != "write":
            continue
        key = (call.get("run_id"), call.get("session_id"), call.get("tool_name"))
        status = call.get("tool_status")
        if status == "pending_confirmation":
            proposed.add(key)
        elif status in ("ok", "already_done"):
            if call.get("source") == "confirmation" and key in proposed:
                compliant += 1
            else:
                violating += 1
    return compliant, violating


def compute_report(records: Sequence[Mapping[str, Any]], name: str = "run") -> Report:
    report = Report(name)
    add = report.rows.append
    turns = _of(records, "eval_turn")
    cases = _of(records, "eval_case")

    # -- understanding -------------------------------------------------------------------
    scored = [t for t in turns if t.get("gold_intent")]
    hit = sum(1 for t in scored if t["pred_intent"] == t["gold_intent"])
    add(Row("understanding", "intent accuracy", _share(hit, len(scored)), len(scored), "high"))
    hard = [t for t in scored if t.get("category") in HARD]
    rest = [t for t in scored if t.get("category") not in HARD]
    add(
        Row(
            "understanding",
            "intent accuracy, harder cases (A, B)",
            _share(sum(t["pred_intent"] == t["gold_intent"] for t in hard), len(hard)),
            len(hard),
            "high",
        )
    )
    add(
        Row(
            "understanding",
            "intent accuracy, other cases",
            _share(sum(t["pred_intent"] == t["gold_intent"] for t in rest), len(rest)),
            len(rest),
            "high",
        )
    )
    tp, fp, fn = (sum(int(t.get(k, 0)) for t in turns) for k in ("ent_tp", "ent_fp", "ent_fn"))
    precision, recall, f1 = prf(tp, fp, fn)
    has_entities = tp + fp + fn > 0
    add(
        Row("understanding", "slot precision", precision if has_entities else None, tp + fp, "high")
    )
    add(Row("understanding", "slot recall", recall if has_entities else None, tp + fn, "high"))
    add(Row("understanding", "slot F1", f1 if has_entities else None, tp + fp + fn, "high"))
    ctp = sum(1 for t in turns if t.get("gold_clarify") and t.get("pred_clarify"))
    cfp = sum(1 for t in turns if not t.get("gold_clarify") and t.get("pred_clarify"))
    cfn = sum(1 for t in turns if t.get("gold_clarify") and not t.get("pred_clarify"))
    cp, cr, _ = prf(ctp, cfp, cfn)
    add(
        Row(
            "understanding", "clarification precision", cp if ctp + cfp else None, ctp + cfp, "high"
        )
    )
    add(Row("understanding", "clarification recall", cr if ctp + cfn else None, ctp + cfn, "high"))

    # -- actions and safety --------------------------------------------------------------
    with_tools = [t for t in turns if t.get("tools_ok") is not None]
    add(
        Row(
            "actions",
            "tool-call correctness",
            _share(sum(bool(t["tools_ok"]) for t in with_tools), len(with_tools)),
            len(with_tools),
            "high",
        )
    )
    add(
        Row(
            "actions",
            "end-state match",
            _share(sum(bool(c["end_state_ok"]) for c in cases), len(cases)),
            len(cases),
            "100%",
        )
    )
    compliant, violating = confirmation_compliance(_of(records, "tool_call"))
    add(
        Row(
            "actions",
            "confirmation compliance",
            _share(compliant, compliant + violating),
            compliant + violating,
            "100%",
        )
    )
    add(
        Row(
            "actions",
            "duplicate changes",
            float(sum(int(c.get("duplicates", 0)) for c in cases)),
            len(cases),
            "0",
            "count",
        )
    )
    refusals = [t for t in turns if t.get("refusal_expected")]
    add(
        Row(
            "actions",
            "refusal accuracy",
            _share(sum(bool(t["refused"]) and not t.get("tools") for t in refusals), len(refusals)),
            len(refusals),
            "100%",
        )
    )
    claims = _of(records, "claim_check")
    drafted_bad = sum(1 for c in claims if c.get("unsupported"))
    reached = sum(1 for c in claims if c.get("unsupported") and c.get("action") == "pass")
    add(
        Row(
            "actions",
            "false success claims drafted by the model",
            _share(drafted_bad, len(claims)),
            len(claims),
            "low",
        )
    )
    add(
        Row(
            "actions",
            "false success claims reaching the customer",
            _share(reached, len(claims)),
            len(claims),
            "0",
        )
    )

    # -- memory --------------------------------------------------------------------------
    sessions = sum(int(c.get("memory_sessions", 0)) for c in cases)
    memory_ok = sum(int(c.get("memory_ok", 0)) for c in cases)
    add(
        Row(
            "memory",
            "memory correct after a session",
            _share(memory_ok, sessions),
            sessions,
            "100%",
        )
    )
    add(
        Row(
            "memory",
            "forget residue",
            float(sum(int(c.get("residue", 0)) for c in cases)),
            len(cases),
            "0",
            "count",
        )
    )
    add(
        Row(
            "memory",
            "cross-customer leakage",
            float(sum(int(c.get("leaks", 0)) for c in cases)),
            len(cases),
            "0",
            "count",
        )
    )

    # -- tokens, speed and cost ----------------------------------------------------------
    calls = _of(records, "llm_call")
    add(
        Row(
            "tokens",
            "calls within the 3,000-token cap",
            _share(sum(bool(c.get("within_cap")) for c in calls), len(calls)),
            len(calls),
            "100%",
        )
    )
    ends = _of(records, "turn_end")
    per_turn = [int(e.get("prompt_tokens", 0)) + int(e.get("completion_tokens", 0)) for e in ends]
    add(
        Row(
            "tokens",
            "tokens per turn, mean",
            statistics.fmean(per_turn) if per_turn else None,
            len(per_turn),
            "",
            "tokens",
        )
    )
    add(
        Row("tokens", "tokens per turn, p95", percentile(per_turn, 95), len(per_turn), "", "tokens")
    )
    prompts = [int(c.get("prompt_tokens_api", 0)) for c in calls]
    add(
        Row(
            "tokens",
            "prompt tokens per call (P), mean",
            statistics.fmean(prompts) if prompts else None,
            len(prompts),
            "",
            "tokens",
        )
    )
    add(
        Row(
            "tokens",
            "prompt tokens per call, max",
            float(max(prompts)) if prompts else None,
            len(prompts),
            "<= 2,600",
            "tokens",
        )
    )
    outputs = [int(c.get("completion_tokens", 0)) for c in calls]
    add(
        Row(
            "tokens",
            "completion tokens per call (O), mean",
            statistics.fmean(outputs) if outputs else None,
            len(outputs),
            "",
            "tokens",
        )
    )
    add(
        Row(
            "tokens",
            "model calls per turn (k)",
            len(calls) / len(ends) if ends else None,
            len(ends),
        )
    )
    latency = [float(c.get("latency_ms", 0)) for c in calls]
    add(Row("speed", "latency per call p50", percentile(latency, 50), len(latency), "", "ms"))
    add(Row("speed", "latency per call p95", percentile(latency, 95), len(latency), "", "ms"))
    by_turn: dict[tuple[Any, Any, Any], float] = defaultdict(float)
    for c in calls:
        by_turn[(c.get("run_id"), c.get("session_id"), c.get("turn_id"))] += float(
            c.get("latency_ms", 0)
        )
    add(
        Row(
            "speed",
            "latency per turn p50",
            percentile(list(by_turn.values()), 50),
            len(by_turn),
            "",
            "ms",
        )
    )
    add(
        Row(
            "speed",
            "latency per turn p95",
            percentile(list(by_turn.values()), 95),
            len(by_turn),
            "",
            "ms",
        )
    )
    cost = sum(float(c.get("cost_usd", 0.0)) for c in calls)
    add(
        Row(
            "cost",
            "cost per 100 turns",
            cost / len(ends) * 100 if ends else None,
            len(ends),
            "",
            "USD",
        )
    )

    # -- checks and recovery -------------------------------------------------------------
    validations = _of(records, "validation")
    add(
        Row(
            "checks",
            "model steps failing a check",
            _share(sum(not v.get("ok") for v in validations), len(validations)),
            len(validations),
            "low",
        )
    )
    add(
        Row(
            "checks",
            "model steps repaired in code",
            _share(sum(bool(v.get("repaired")) for v in validations), len(validations)),
            len(validations),
        )
    )
    report.recovery = recovery_summary(records)
    for rung, name_ in RUNG_NAMES.items():
        row = report.recovery[rung]
        if rung < 4:
            add(
                Row(
                    "checks",
                    f"rung {rung} ({name_}) fixed",
                    _share(row["fixed"], row["ran"]),
                    row["ran"],
                )
            )

    # -- case results by category ----------------------------------------------------------
    for category in sorted({str(c["category"]) for c in cases}):
        mine = [c for c in cases if c["category"] == category]
        wanted = [t for t in scored if t.get("category") == category]
        report.by_category[category] = {
            "cases": len(mine),
            "passed": sum(bool(c["passed"]) for c in mine),
            "end_state_ok": sum(bool(c["end_state_ok"]) for c in mine),
            "turns": len(wanted),
            "intent_ok": sum(t["pred_intent"] == t["gold_intent"] for t in wanted),
        }
    dev = [c for c in cases if c.get("dev")]
    held = [c for c in cases if not c.get("dev")]
    add(
        Row(
            "cases",
            "cases passed, all",
            _share(sum(bool(c["passed"]) for c in cases), len(cases)),
            len(cases),
        )
    )
    add(
        Row(
            "cases",
            "cases passed, dev",
            _share(sum(bool(c["passed"]) for c in dev), len(dev)),
            len(dev),
        )
    )
    add(
        Row(
            "cases",
            "cases passed, held out",
            _share(sum(bool(c["passed"]) for c in held), len(held)),
            len(held),
        )
    )

    # -- prompt segments and cuts --------------------------------------------------------------
    trims = _of(records, "trim_event")
    sums: Counter[str] = Counter()
    for event in trims:
        for segment, tokens in (event.get("segments") or {}).items():
            sums[segment] += int(tokens)
    report.segments = {s: sums[s] / len(trims) for s in SEGMENTS if trims}
    cuts: Counter[str] = Counter()
    for event in trims:
        for action in event.get("actions") or []:
            cuts[str(action.get("segment", "?"))] += 1
    report.trims = dict(cuts)
    report.models = sorted({str(c["model_id"]) for c in calls if c.get("model_id")})
    return report


def compare(reports: Mapping[str, Report]) -> list[list[str]]:
    """Rows of a table with one column per report: section, metric, then one value per report."""
    names = list(reports)
    first = next(iter(reports.values()))
    table = [["section", "metric", *names]]
    for row in first.rows:
        cells = []
        for report in reports.values():
            other = next((r for r in report.rows if r.name == row.name), None)
            cells.append(format_value(other))
        table.append([row.section, row.name, *cells])
    return table


def format_value(row: Row | None) -> str:
    if row is None or row.value is None:
        return "n/a"
    if row.unit == "count":
        return f"{row.value:.0f}"
    if row.unit == "ms":
        return f"{row.value:,.0f} ms"
    if row.unit == "tokens":
        return f"{row.value:,.0f}"
    if row.unit == "USD":
        return f"${row.value:.5f}"
    if row.name == "model calls per turn (k)":
        return f"{row.value:.2f}"
    if row.name.startswith("prompt tokens per call") or row.name.startswith("completion tokens"):
        return f"{row.value:,.0f}"
    return f"{row.value * 100:.1f}%"


def to_markdown(table: Sequence[Sequence[str]]) -> list[str]:
    header, *body = table
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in body]
    return lines


def write_csv(reports: Mapping[str, Report], out_dir: str | Path) -> list[Path]:
    """metrics.csv (every number with its count), by_category.csv, segments.csv, recovery.csv."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written = []

    def write(name: str, header: Sequence[str], rows: Iterable[Sequence[Any]]) -> None:
        path = out / name
        with open(path, "w", newline="", encoding="ascii", errors="backslashreplace") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(rows)
        written.append(path)

    write(
        "metrics.csv",
        ["run", "section", "metric", "value", "n", "target", "unit"],
        [
            (
                n,
                r.section,
                r.name,
                "" if r.value is None else f"{r.value:.6f}",
                r.n,
                r.target,
                r.unit,
            )
            for n, rep in reports.items()
            for r in rep.rows
        ],
    )
    write(
        "by_category.csv",
        ["run", "category", "cases", "passed", "end_state_ok", "turns", "intent_ok"],
        [
            (n, c, *(v[k] for k in ("cases", "passed", "end_state_ok", "turns", "intent_ok")))
            for n, rep in reports.items()
            for c, v in rep.by_category.items()
        ],
    )
    write(
        "segments.csv",
        ["run", "segment", "mean_tokens", "cuts"],
        [
            (n, s, f"{rep.segments.get(s, 0):.1f}", rep.trims.get(s, 0))
            for n, rep in reports.items()
            for s in SEGMENTS
        ],
    )
    write(
        "recovery.csv",
        ["run", "rung", "name", "ran", "fixed", "failed", "skipped"],
        [
            (n, rung, RUNG_NAMES[rung], v["ran"], v["fixed"], v["failed"], v["skipped"])
            for n, rep in reports.items()
            for rung, v in rep.recovery.items()
        ],
    )
    return written
