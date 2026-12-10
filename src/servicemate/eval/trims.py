"""Task 6 evidence: what the budget manager cut on every call and every turn, and the stress cases against their gold.

Everything is computed from a run log (`trim_event` and `llm_call` records) and from the gold of the cases, so the
tables and the figure of the report are rebuilt with `python -m servicemate eval trim`.

  per call    the prompt as the provider counted it, the pre-flight estimate of the packer, its segments, its cuts
  per turn    the largest call of the turn and every cut made on the turn
  stress      the gold of a stress case (largest prompt, segments that must be cut, no cut) next to what the log
              says, with the same rules as the case runner (`eval/runner.py: check_turn`)
"""

from __future__ import annotations

import csv
import statistics
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from servicemate.core.prompt import SEGMENTS
from servicemate.eval.cases import Case

CONTEXT_TOTAL = 3000
REPLY_RESERVE = 400
PROMPT_TARGET = 2500  # prompt maximum 2,600 minus the safety margin of 100
COLOURS = {
    "system": "#4c72b0",
    "tools": "#dd8452",
    "state": "#55a868",
    "memory": "#c44e52",
    "summary": "#8172b3",
    "recent": "#937860",
    "scratchpad": "#da8bc3",
    "user": "#8c8c8c",
}


@dataclass(frozen=True)
class CallRow:
    case: str
    session: str
    turn: int
    step: int
    purpose: str
    prompt_api: int  # as the provider counted it, 0 when the log has no figure
    prompt_est: int  # the pre-flight estimate of the packer
    limit: int
    within_cap: bool
    segments: Mapping[str, int]
    actions: tuple[Mapping[str, Any], ...]
    # the window of the short-term strategy; -1 in logs made before the fields existed
    history: int = -1  # messages of earlier turns
    verbatim: int = -1  # of those, shown as they were
    summarised: int = -1  # of those, covered by the rolling summary

    @property
    def dropped(self) -> int:
        """Earlier messages that are neither verbatim nor in the summary (-1 when the log does not say)."""
        return self.history - self.verbatim - self.summarised if self.history >= 0 else -1


@dataclass(frozen=True)
class TurnRow:
    case: str
    session: str
    turn: int
    calls: int
    max_prompt_api: int
    max_prompt_est: int
    within_cap: bool
    segments: Mapping[str, int]  # the segments of the largest call of the turn (estimates)
    cuts: tuple[str, ...]  # every distinct cut of the turn, described
    cut_segments: tuple[str, ...]
    history: int = -1
    verbatim: int = -1
    summarised: int = -1

    @property
    def dropped(self) -> int:
        return self.history - self.verbatim - self.summarised if self.history >= 0 else -1

    @property
    def window(self) -> str:
        """'kept / summarised / dropped' of the earlier messages, or n/a."""
        if self.history < 0:
            return "n/a"
        return f"{self.verbatim} / {self.summarised} / {self.dropped}"


@dataclass(frozen=True)
class StressCheck:
    case: str
    title: str
    expected: str
    actual: str
    problems: tuple[str, ...]

    @property
    def result(self) -> str:
        return "as expected" if not self.problems else "differs: " + "; ".join(self.problems)


def _key(record: Mapping[str, Any]) -> tuple[Any, ...]:
    return tuple(
        record.get(name, "") for name in ("run_id", "session_id", "turn_id", "step_id", "purpose")
    )


def call_rows(
    records: Iterable[Mapping[str, Any]],
    *,
    context_total: int = CONTEXT_TOTAL,
    reply_reserve: int = REPLY_RESERVE,
) -> list[CallRow]:
    """One row per `llm_call`, joined to the `trim_event` the packer wrote just before it."""
    waiting: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    rows: list[CallRow] = []
    for record in records:
        kind = record.get("event_type")
        if kind == "trim_event":
            waiting[_key(record)].append(record)
        elif kind == "llm_call":
            queue = waiting.get(_key(record))
            trim: Mapping[str, Any] = queue.pop(0) if queue else {}
            run_id = str(record.get("run_id", ""))
            case, _, rest = run_id.partition("/")
            api = int(record.get("prompt_tokens_api") or 0)
            logged = bool(record.get("within_cap", True))
            rows.append(
                CallRow(
                    case=case,
                    session=str(record.get("session_id") or rest),
                    turn=int(record.get("turn_id") or 0),
                    step=int(record.get("step_id") or 0),
                    purpose=str(record.get("purpose", "")),
                    prompt_api=api,
                    prompt_est=int(
                        record.get("prompt_tokens_est") or trim.get("prompt_tokens_est") or 0
                    ),
                    limit=int(trim.get("limit") or 0),
                    within_cap=(api + reply_reserve <= context_total) if api else logged,
                    segments=dict(trim.get("segments") or {}),
                    actions=tuple(trim.get("actions") or ()),
                    history=int(trim.get("history_messages", -1)),
                    verbatim=int(trim.get("verbatim_messages", -1)),
                    summarised=int(trim.get("summarised_messages", -1)),
                )
            )
    return rows


def describe_action(action: Mapping[str, Any]) -> str:
    """'memory:reduce_k 5->3 (310->190 tokens)': one cut in one line."""
    text = f"{action.get('segment', '?')}:{action.get('action', '?')}"
    if "level" in action:
        text += f" level {action['level']}"
    if "from" in action and "to" in action:
        text += f" {action['from']}->{action['to']}"
    if "tokens_before" in action and "tokens_after" in action:
        text += f" ({action['tokens_before']}->{action['tokens_after']} tokens)"
    return text


def turn_rows(calls: Sequence[CallRow]) -> list[TurnRow]:
    groups: dict[tuple[str, str, int], list[CallRow]] = {}
    for call in calls:
        groups.setdefault((call.case, call.session, call.turn), []).append(call)
    rows = []
    for (case, session, turn), mine in groups.items():
        largest = max(mine, key=lambda c: c.prompt_est)
        cuts: list[str] = []
        segments: list[str] = []
        for call in mine:
            for action in call.actions:
                described = describe_action(action)
                if described not in cuts:
                    cuts.append(described)
                if str(action.get("segment")) not in segments:
                    segments.append(str(action.get("segment")))
        rows.append(
            TurnRow(
                case=case,
                session=session,
                turn=turn,
                calls=len(mine),
                max_prompt_api=max(c.prompt_api for c in mine),
                max_prompt_est=largest.prompt_est,
                within_cap=all(c.within_cap for c in mine),
                segments=largest.segments,
                cuts=tuple(cuts),
                cut_segments=tuple(sorted(segments)),
                history=largest.history,
                verbatim=largest.verbatim,
                summarised=largest.summarised,
            )
        )
    return rows


# -- the stress cases against their gold ------------------------------------------------------------
def _expected_text(case: Case) -> str:
    golds = [turn.gold for session in case.sessions for turn in session.turns]
    parts = []
    if any(g.no_trim for g in golds):
        parts.append("no cut")
    cuts = sorted({segment for g in golds for segment in g.trims})
    if cuts:
        parts.append("a cut of " + ", ".join(cuts))
    limits = sorted({g.max_prompt_tokens for g in golds if g.max_prompt_tokens})
    if limits:
        parts.append("prompt <= " + " / ".join(f"{v:,}" for v in limits))
    facts = [g.max_memory_facts for g in golds if g.max_memory_facts >= 0]
    if facts:
        parts.append(f"at most {max(facts)} memory facts (checked in scripted runs)")
    if any(g.prompt_has for g in golds):
        parts.append("named words kept in the prompt (checked in scripted runs)")
    return "; ".join(parts) or "every call within the cap"


def stress_checks(cases: Sequence[Case], calls: Sequence[CallRow]) -> list[StressCheck]:
    turns = {(t.case, t.session, t.turn): t for t in turn_rows(calls)}
    checks = []
    for case in cases:
        mine = [c for c in calls if c.case == case.id]
        if not mine:
            checks.append(
                StressCheck(case.id, case.title, _expected_text(case), "not in the log", ())
            )
            continue
        problems: list[str] = []
        for session in case.sessions:
            for index, spec in enumerate(session.turns, start=1):
                row = turns.get((case.id, session.id, index))
                gold = spec.gold
                biggest = row.max_prompt_api if row else 0
                cut = set(row.cut_segments) if row else set()
                if gold.max_prompt_tokens and biggest > gold.max_prompt_tokens:
                    problems.append(
                        f"turn {index}: prompt {biggest:,} > {gold.max_prompt_tokens:,}"
                    )
                missing = [s for s in gold.trims if s not in cut]
                if missing:
                    problems.append(
                        f"turn {index}: no cut of {', '.join(missing)} (cut: {', '.join(sorted(cut)) or 'none'})"
                    )
                if gold.no_trim and cut:
                    problems.append(f"turn {index}: unexpected cut of {', '.join(sorted(cut))}")
        if not all(c.within_cap for c in mine):
            problems.append("a call went over the cap of 3,000 tokens with the reply reserve")
        cut_all = sorted({str(a.get("segment")) for c in mine for a in c.actions})
        actions = sum(len(c.actions) for c in mine)
        top = max(c.prompt_api for c in mine)
        actual = (
            f"largest prompt {top:,} (provider), {len(mine)} calls, "
            f"cuts: {', '.join(cut_all) + f' ({actions} actions)' if cut_all else 'none'}"
        )
        # one line per problem is enough; a long list is summarised
        shown = problems if len(problems) <= 3 else [*problems[:2], f"and {len(problems) - 2} more"]
        checks.append(StressCheck(case.id, case.title, _expected_text(case), actual, tuple(shown)))
    return checks


# -- numbers of the whole log -------------------------------------------------------------------------
def summary_lines(calls: Sequence[CallRow]) -> list[str]:
    if not calls:
        return ["no model call in the log"]
    api = [c.prompt_api for c in calls if c.prompt_api]
    errors = [(c.prompt_est - c.prompt_api) / c.prompt_api * 100 for c in calls if c.prompt_api]
    cuts = [a for c in calls for a in c.actions]
    lines = [
        f"model calls: {len(calls)}",
        f"calls within the cap of 3,000 tokens with the 400-token reply reserve: "
        f"{sum(c.within_cap for c in calls)} of {len(calls)}",
    ]
    if api:
        lines += [
            f"prompt tokens per call (provider): mean {statistics.mean(api):,.0f}, largest {max(api):,}, "
            f"headroom to the prompt maximum of 2,600: {CONTEXT_TOTAL - REPLY_RESERVE - max(api):,}",
            f"pre-flight estimate against the provider: mean {statistics.mean(errors):+.1f} percent, "
            f"range {min(errors):+.1f} to {max(errors):+.1f} percent",
        ]
    lines.append(
        f"calls with at least one cut: {sum(bool(c.actions) for c in calls)} of {len(calls)} "
        f"({len(cuts)} cut actions)"
    )
    seen = [c for c in calls if c.history >= 0]
    if seen:
        gone = [c.dropped for c in seen if c.dropped > 0]
        lines.append(
            "window of the short-term strategy: earlier messages were left out of the prompt on "
            f"{len(gone)} of {len(seen)} calls, up to {max(gone, default=0)} messages"
        )
    return lines


# -- files ---------------------------------------------------------------------------------------------
def _write_csv(path: Path, header: Sequence[str], rows: Iterable[Sequence[Any]]) -> Path:
    with open(path, "w", newline="", encoding="ascii", errors="backslashreplace") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def markdown_table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    return lines + ["| " + " | ".join(row) + " |" for row in rows]


def stacked_bars_svg(turns: Sequence[TurnRow], title: str) -> str:
    """Prompt tokens per segment for the largest call of each turn, with the limits and the cut marks."""
    width, height = 960, 440
    left, right, top, bottom = 72, 24, 56, 64
    plot_w, plot_h = width - left - right, height - top - bottom
    peak = max([sum(t.segments.values()) for t in turns] + [CONTEXT_TOTAL - REPLY_RESERVE])
    y_max = -(-int(peak * 1.04) // 500) * 500
    slot = plot_w / max(len(turns), 1)
    bar = slot * 0.72

    def y(value: float) -> float:
        return top + plot_h * (1 - value / y_max)

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="Helvetica, Arial, sans-serif" font-size="12">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{left}" y="24" font-size="15" font-weight="bold">{escape(title)}</text>',
    ]
    for tick in range(0, y_max + 1, 500):
        out.append(
            f'<line x1="{left}" y1="{y(tick):.1f}" x2="{width - right}" y2="{y(tick):.1f}" '
            f'stroke="#dddddd"/><text x="{left - 8}" y="{y(tick) + 4:.1f}" text-anchor="end">{tick:,}</text>'
        )
    for index, row in enumerate(turns):
        x = left + index * slot + (slot - bar) / 2
        base = 0
        for segment in SEGMENTS:
            tokens = int(row.segments.get(segment, 0))
            if tokens <= 0:
                continue
            out.append(
                f'<rect x="{x:.1f}" y="{y(base + tokens):.1f}" width="{bar:.1f}" '
                f'height="{y(base) - y(base + tokens):.1f}" fill="{COLOURS[segment]}"/>'
            )
            base += tokens
        if row.cuts:
            out.append(
                f'<circle cx="{x + bar / 2:.1f}" cy="{y(base) - 7:.1f}" r="3.5" fill="#000000"/>'
            )
        if len(turns) <= 30 or index % 5 == 0:
            out.append(
                f'<text x="{x + bar / 2:.1f}" y="{height - bottom + 16}" text-anchor="middle">{row.turn}</text>'
            )
    for value, colour, label, shift in (
        (PROMPT_TARGET, "#e69f00", "target 2,500", 15),
        (CONTEXT_TOTAL - REPLY_RESERVE, "#cc0000", "prompt maximum 2,600", -4),
    ):  # the two labels sit on opposite sides of their lines, the lines are 100 tokens apart
        out.append(
            f'<line x1="{left}" y1="{y(value):.1f}" x2="{width - right}" y2="{y(value):.1f}" '
            f'stroke="{colour}" stroke-width="1.5" stroke-dasharray="6 4"/>'
            f'<text x="{width - right - 4}" y="{y(value) + shift:.1f}" text-anchor="end" fill="{colour}">{label}</text>'
        )
    out.append(
        f'<text x="{left + plot_w / 2}" y="{height - bottom + 38}" text-anchor="middle">Turn</text>'
        f'<text transform="translate(18 {top + plot_h / 2}) rotate(-90)" text-anchor="middle">'
        "Prompt tokens (estimate of the packer, largest call of the turn)</text>"
    )
    legend_x = left
    for segment in SEGMENTS:
        out.append(
            f'<rect x="{legend_x}" y="{height - 18}" width="12" height="12" fill="{COLOURS[segment]}"/>'
            f'<text x="{legend_x + 16}" y="{height - 8}">{segment}</text>'
        )
        legend_x += 16 + 8 * len(segment) + 16
    out.append(
        f'<circle cx="{legend_x + 6}" cy="{height - 12}" r="3.5" fill="#000000"/>'
        f'<text x="{legend_x + 16}" y="{height - 8}">a cut on this turn</text>'
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def write_trim_files(
    calls: Sequence[CallRow], cases: Sequence[Case], out_dir: str | Path
) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    turns = turn_rows(calls)
    written = [
        _write_csv(
            out / "trim_calls.csv",
            [
                "case",
                "session",
                "turn",
                "step",
                "purpose",
                "prompt_api",
                "prompt_est",
                "limit",
                "within_cap",
            ]
            + list(SEGMENTS)
            + ["cuts", "history_messages", "verbatim_messages", "summarised_messages"],
            (
                [
                    c.case,
                    c.session,
                    c.turn,
                    c.step,
                    c.purpose,
                    c.prompt_api,
                    c.prompt_est,
                    c.limit,
                    c.within_cap,
                ]
                + [c.segments.get(s, 0) for s in SEGMENTS]
                + [
                    " | ".join(describe_action(a) for a in c.actions),
                    c.history,
                    c.verbatim,
                    c.summarised,
                ]
                for c in calls
            ),
        ),
        _write_csv(
            out / "trim_turns.csv",
            ["case", "session", "turn", "calls", "max_prompt_api", "max_prompt_est", "within_cap"]
            + list(SEGMENTS)
            + ["cuts", "history_messages", "verbatim_messages", "summarised_messages", "dropped"],
            (
                [
                    t.case,
                    t.session,
                    t.turn,
                    t.calls,
                    t.max_prompt_api,
                    t.max_prompt_est,
                    t.within_cap,
                ]
                + [t.segments.get(s, 0) for s in SEGMENTS]
                + [" | ".join(t.cuts), t.history, t.verbatim, t.summarised, t.dropped]
                for t in turns
            ),
        ),
    ]
    checks = stress_checks(cases, calls)
    lines = [
        "# What the budget manager cut (Task 6)",
        "",
        *[f"- {line}" for line in summary_lines(calls)],
    ]
    if checks:
        lines += ["", "## Stress cases: expected against the log", ""]
        lines += markdown_table(
            ["case", "edge case", "expected", "actual", "result"],
            [[c.case, c.title, c.expected, c.actual, c.result] for c in checks],
        )
    lines += ["", "## Every turn with a model call", ""]
    lines += [
        "Window = earlier messages shown as they were / covered by the summary / left out of the prompt "
        "(n/a in logs made before 10 Dec 2026).",
        "",
    ]
    lines += markdown_table(
        ["case", "turn", "calls", "prompt (provider)", "prompt (estimate)", "window", "cuts"],
        [
            [
                t.case,
                str(t.turn),
                str(t.calls),
                f"{t.max_prompt_api:,}",
                f"{t.max_prompt_est:,}",
                t.window,
                "; ".join(t.cuts) or "none",
            ]
            for t in turns
        ],
    )
    summary = out / "trim_summary.md"
    summary.write_text("\n".join(lines) + "\n", encoding="ascii", errors="backslashreplace")
    written.append(summary)
    for case in cases:
        mine = [t for t in turns if t.case == case.id and t.segments]
        if len(mine) >= 2:
            figure = out / f"trim_{case.id}.svg"
            figure.write_text(
                stacked_bars_svg(mine, f"{case.id}: {case.title}"),
                encoding="ascii",
                errors="backslashreplace",
            )
            written.append(figure)
    return written
