"""Command line of the evaluation: report numbers from logs, rating sheets, the understanding probe, cost."""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from servicemate.config import Settings, load_env_file, make_llm_client
from servicemate.eval.cases import load_cases
from servicemate.eval.rating import (
    CRITERIA,
    CRITERIA_TEXT,
    SCALE,
    cost_table,
    sample_replies,
    summarise_ratings,
    write_sheet,
)
from servicemate.eval.report import Report, compare, compute_report, to_markdown, write_csv
from servicemate.eval.trims import (
    call_rows,
    markdown_table,
    stress_checks,
    summary_lines,
    write_trim_files,
)
from servicemate.eval.understanding import (
    ProbeResult,
    ProbeTurn,
    probe_system,
    probe_table,
    probe_turns,
    run_probe,
)
from servicemate.llm.client import LLMResult, Message
from servicemate.llm.tokens import make_counter
from servicemate.observability.jsonl import JsonlLogger, read_records
from servicemate.observability.manifest import new_batch_id

VARIANT = re.compile(r"^(v1|v2)-(zero|fewshot(\d+))$")


class OracleProbeLLM:
    """Answers the probe with the gold labels: a check of the pipeline, not a result."""

    def __init__(self, turns: Sequence[ProbeTurn]) -> None:
        self._by_text = {t.user: t for t in turns}

    def complete(self, messages: Sequence[Message], **kwargs: Any) -> LLMResult:
        text = messages[-1].content.split("Customer message: ", 1)[-1]
        gold = self._by_text[text].gold
        answer = {
            "intent": gold.intent,
            "entities": dict(gold.entities),
            "missing": list(gold.missing),
            "ask": "",
        }
        body = json.dumps(answer)
        return LLMResult(
            text=body,
            prompt_tokens=300,
            completion_tokens=len(body) // 4,
            latency_ms=1.0,
            model_id="oracle",
            finish_reason="stop",
            cost_usd=0.0,
            usage_reported=False,
            attempts=1,
        )


def parse_variant(name: str) -> tuple[str, int]:
    """'v2-fewshot3' -> ('prompts/system_v2.txt' or '' for v1, 3)."""
    match = VARIANT.match(name)
    if not match:
        raise ValueError(
            f"variant {name!r} must look like v1-zero, v2-zero, v1-fewshot3 or v2-fewshot6"
        )
    persona = "prompts/system_v2.txt" if match.group(1) == "v2" else ""
    return persona, int(match.group(3) or 0)


def run_report(args: Any) -> int:
    names = args.name or [Path(p).stem for p in args.log]
    if len(names) != len(args.log):
        print("servicemate: give one --name per --log, or none", file=sys.stderr)
        return 2
    reports: dict[str, Report] = {}
    for path, name in zip(args.log, names):
        reports[name] = compute_report(read_records(path), name)
    table = compare(reports)
    lines = [f"Report numbers from {', '.join(args.log)}", "", *to_markdown(table)]
    for name, report in reports.items():
        if report.by_category:
            lines += [
                "",
                f"cases by category ({name})",
                "",
                "| category | cases | passed | end state | intent ok / turns |",
                "|---|---|---|---|---|",
            ]
            lines += [
                f"| {c} | {v['cases']} | {v['passed']} | {v['end_state_ok']} | {v['intent_ok']} / {v['turns']} |"
                for c, v in report.by_category.items()
            ]
    for line in lines:
        print(line)
    if args.out:
        write_csv(reports, args.out)
        target = Path(args.out) / "report_numbers.md"
        target.write_text("\n".join(lines) + "\n", encoding="ascii", errors="backslashreplace")
        print(
            f"\nwritten to {args.out} (metrics.csv, by_category.csv, segments.csv, recovery.csv, report_numbers.md)"
        )
    return 0


def run_trim(args: Any) -> int:
    """Task 6: what the budget manager cut per call and per turn, and the stress cases against their gold."""
    if len(args.log) != 1 or not args.out:
        print("servicemate: trim needs one --log and --out", file=sys.stderr)
        return 2
    calls = call_rows(read_records(args.log[0]))
    if not calls:
        print("servicemate: the log has no model call", file=sys.stderr)
        return 1
    cases = load_cases(args.dir, category=args.category) if args.category else []
    written = write_trim_files(calls, cases, args.out)
    print(f"Budget cuts from {args.log[0]}", "", sep="\n")
    for line in summary_lines(calls):
        print(f"- {line}")
    checks = stress_checks(cases, calls)
    if checks:
        print()
        for line in markdown_table(
            ["case", "expected", "actual", "result"],
            [[c.case, c.expected, c.actual, c.result] for c in checks],
        ):
            print(line)
    print(f"\nwritten to {args.out}: {', '.join(p.name for p in written)}")
    return 0


def run_rating_make(args: Any) -> int:
    rows = sample_replies(
        read_records(args.log),
        args.n,
        args.seed,
        None if args.all_routes else ("agent", "tool"),
        by_category=args.stratify,
    )
    if not rows:
        print("servicemate: the log has no turn that the model took part in", file=sys.stderr)
        return 1
    out = Path(args.out)
    written = []
    for rater in range(1, args.raters + 1):
        path = out.with_name(f"{out.stem}_rater{rater}{out.suffix}") if args.raters > 1 else out
        written.append(write_sheet(rows, path, rater=f"rater{rater}"))
    shares = Counter(str(r["case"])[:1] for r in rows)
    print(f"{len(rows)} replies sampled (seed {args.seed}); scale: {SCALE}")
    print("per category: " + ", ".join(f"{name} {shares[name]}" for name in sorted(shares)))
    for criterion in CRITERIA:
        print(f"  {criterion}: {CRITERIA_TEXT[criterion]}")
    for path in written:
        print(f"sheet: {path}")
    return 0


def run_rating_summary(args: Any) -> int:
    try:
        table = summarise_ratings(args.sheets)
    except (OSError, ValueError) as exc:
        print(f"servicemate: {exc}", file=sys.stderr)
        return 2
    for line in to_markdown(table):
        print(line)
    return 0


def run_cost(args: Any, settings: Settings) -> int:
    def numbers(path: str) -> dict[str, float]:
        report = compute_report(read_records(path))
        k, p, o = (
            report.value(n)
            for n in (
                "model calls per turn (k)",
                "prompt tokens per call (P), mean",
                "completion tokens per call (O), mean",
            )
        )
        if None in (k, p, o):
            raise ValueError(f"{path} has no llm_call and turn_end events")
        return {"k": float(k), "P": float(p), "O": float(o)}  # type: ignore[arg-type]

    try:
        table = cost_table(
            numbers(args.before),
            numbers(args.after),
            sessions_per_day=args.sessions,
            turns_per_session=args.turns,
            price_in_per_m=(
                args.price_in if args.price_in is not None else settings.llm.price_in_per_m
            ),
            price_out_per_m=(
                args.price_out if args.price_out is not None else settings.llm.price_out_per_m
            ),
        )
    except (OSError, ValueError) as exc:
        print(f"servicemate: {exc}", file=sys.stderr)
        return 2
    for line in to_markdown(table):
        print(line)
    return 0


def run_probe_command(args: Any, settings: Settings) -> int:
    cases = load_cases(args.dir)
    if args.dev:
        cases = [c for c in cases if c.dev]
    elif args.held_out:
        cases = [c for c in cases if not c.dev]
    turns = probe_turns(cases)
    try:
        variants = [(name, *parse_variant(name)) for name in args.variants.split(",")]
    except ValueError as exc:
        print(f"servicemate: {exc}", file=sys.stderr)
        return 2
    if args.offline:
        llm: Any = OracleProbeLLM(turns)
        print(
            "offline: the model is an oracle that returns the gold labels (a check of the pipeline)"
        )
    else:
        load_env_file(args.env_file)
        llm = make_llm_client(settings, None, make_counter(settings.llm.tokenizer))
    sink = (
        JsonlLogger(args.log, exclusive=True, free_text=settings.log.free_text)
        if args.log
        else None
    )
    if sink is not None:
        from servicemate.logtools import end_run, start_run

        start_run(
            sink,
            settings,
            new_batch_id("probe"),
            mode="probe",
            variants=[v[0] for v in variants],
            turns=len(turns),
        )
    results: list[ProbeResult] = []
    for name, persona, fewshot in variants:
        system = probe_system(persona, settings.prompt.fewshot_file, fewshot)
        results.append(
            run_probe(
                turns,
                llm,
                system,
                name=name,
                temperature=args.temperature,
                sink=sink,
                repeats=args.repeats,
            )
        )
    for line in to_markdown(probe_table(results)):
        print(line)
    if sink is not None:
        end_run(sink, variants=len(variants))
        sink.close()
        print(f"\nlog written to {args.log}")
    return 0
