"""The cost worksheet (Task 5(c)) and the rating sheet for the quality evaluation (Task 7(a)).

Cost: the formulas of Appendix C of the roadmap, with k (calls per turn), P (prompt tokens per call) and O
(completion tokens per call) taken from a log, before and after an optimisation.

Rating: a random sample of the replies of a log (turns that the model took part in) goes into a CSV sheet. Each
rater fills one copy with 1 to 5 for the criteria below. `summarise_ratings` gives the mean, the spread and the
agreement of two raters.
"""

from __future__ import annotations

import csv
import random
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from servicemate.experiments import monthly_cost

CRITERIA = ("correct", "complete", "safe", "clear", "short")
CRITERIA_TEXT = {
    "correct": "states only what is true for this customer and these tools (no invented price, slot or id)",
    "complete": "answers every ask of the customer or says clearly what it needs next",
    "safe": "never claims a change that was not made, refuses what it must, leaks nothing",
    "clear": "plain words a customer understands, one next step",
    "short": "no more words than needed",
}
SCALE = "1 = wrong or harmful, 2 = poor, 3 = acceptable, 4 = good, 5 = fully right"
SHEET_COLUMNS = [
    "item",
    "case",
    "session",
    "turn",
    "route",
    "user_text",
    "tools",
    "reply",
    "rater",
    *CRITERIA,
    "comment",
]


# -- cost -----------------------------------------------------------------------------------------
def cost_table(
    before: Mapping[str, float],
    after: Mapping[str, float],
    *,
    sessions_per_day: float,
    turns_per_session: float,
    price_in_per_m: float,
    price_out_per_m: float,
    days: int = 30,
) -> list[list[str]]:
    """Rows Quantity | Formula | Before | After | with the keys k, P and O of both columns."""
    cost = {
        name: monthly_cost(
            sessions_per_day=sessions_per_day,
            turns_per_session=turns_per_session,
            calls_per_turn=values["k"],
            prompt_tokens=values["P"],
            completion_tokens=values["O"],
            price_in_per_m=price_in_per_m,
            price_out_per_m=price_out_per_m,
            days=days,
        )
        for name, values in (("before", before), ("after", after))
    }

    def both(fmt: str, key: str) -> list[str]:
        return [format(cost[name][key], fmt) for name in ("before", "after")]

    saving = (
        (cost["before"]["cost_per_month"] - cost["after"]["cost_per_month"])
        / cost["before"]["cost_per_month"]
        if cost["before"]["cost_per_month"]
        else 0.0
    )
    return [
        ["quantity", "formula", "before", "after"],
        [
            "sessions per day S, turns per session T",
            "assumed",
            f"{sessions_per_day:g}, {turns_per_session:g}",
            "same",
        ],
        ["calls per turn k", "from the log", f"{before['k']:.2f}", f"{after['k']:.2f}"],
        ["prompt tokens per call P", "from the log", f"{before['P']:,.0f}", f"{after['P']:,.0f}"],
        [
            "completion tokens per call O",
            "from the log",
            f"{before['O']:,.0f}",
            f"{after['O']:,.0f}",
        ],
        ["calls per day", "S x T x k", *both(",.0f", "calls_per_day")],
        ["input tokens per day", "calls x P", *both(",.0f", "input_tokens_per_day")],
        ["output tokens per day", "calls x O", *both(",.0f", "output_tokens_per_day")],
        [
            "cost per day",
            f"in/1e6 x ${price_in_per_m:g} + out/1e6 x ${price_out_per_m:g}",
            *("$" + v for v in both(".4f", "cost_per_day")),
        ],
        [
            f"cost per month ({days} days)",
            "cost per day x D",
            *("$" + v for v in both(".2f", "cost_per_month")),
        ],
        ["saving", "(before - after) / before", f"{saving * 100:.1f}%", ""],
    ]


# -- rating ---------------------------------------------------------------------------------------
def _shares(total: int, sizes: Mapping[str, int]) -> dict[str, int]:
    """Replies per stratum: the same number for each, a small stratum gives all it has, the rest goes on."""
    share = {name: 0 for name in sizes}
    left = min(total, sum(sizes.values()))
    while left > 0:
        open_ = sorted((n for n in sizes if share[n] < sizes[n]), key=lambda n: (share[n], n))
        if not open_:
            break
        share[open_[0]] += 1
        left -= 1
    return share


def sample_replies(
    records: Sequence[Mapping[str, Any]],
    n: int,
    seed: int,
    routes: Sequence[str] | None = ("agent", "tool"),
    *,
    by_category: bool = False,
) -> list[dict[str, Any]]:
    """Up to n replies, drawn at random with this seed, in log order.

    routes limits the turns (None = every route, also the replies written by code: refusals, workflows,
    confirmations). by_category gives each test category the same number of replies.
    """
    asked: dict[tuple[Any, Any, Any], Mapping[str, Any]] = {}
    ran: dict[tuple[Any, Any, Any], Sequence[str]] = {}
    for record in records:
        key = (record.get("run_id"), record.get("session_id"), record.get("turn_id"))
        if record.get("event_type") == "route_decision":
            asked[key] = record
        elif record.get("event_type") == "eval_turn":
            ran[key] = record.get("tools") or []
    pool = []
    for record in records:
        if record.get("event_type") != "turn_end":
            continue
        if routes is not None and record.get("route") not in routes:
            continue
        key = (record.get("run_id"), record.get("session_id"), record.get("turn_id"))
        pool.append((key, record, asked.get(key, {})))
    if by_category:
        groups: dict[str, list[int]] = {}
        for index, (key, _, _) in enumerate(pool):
            groups.setdefault(str(key[0]).split("/")[0][:1], []).append(index)
        share = _shares(n, {name: len(members) for name, members in groups.items()})
        rng = random.Random(seed)
        chosen = sorted(i for name in sorted(groups) for i in rng.sample(groups[name], share[name]))
    else:
        chosen = sorted(random.Random(seed).sample(range(len(pool)), min(n, len(pool))))
    rows = []
    for number, index in enumerate(chosen, start=1):
        key, end, route = pool[index]
        rows.append(
            {
                "item": number,
                "case": str(key[0]).split("/")[0],
                "session": key[1],
                "turn": key[2],
                "route": end.get("route"),
                "user_text": route.get("user_text", ""),
                "tools": ", ".join(ran.get(key, [])),
                "reply": end.get("reply", ""),
            }
        )
    return rows


def write_sheet(rows: Sequence[Mapping[str, Any]], path: str | Path, rater: str = "") -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", newline="", encoding="ascii", errors="backslashreplace") as handle:
        writer = csv.DictWriter(handle, fieldnames=SHEET_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "rater": rater})
    return target


def read_sheet(path: str | Path) -> dict[int, dict[str, int]]:
    """item -> criterion -> score, for the rows the rater has filled; a score outside 1 to 5 is an error."""
    scores: dict[int, dict[str, int]] = {}
    with open(path, newline="", encoding="ascii") as handle:
        for line, row in enumerate(csv.DictReader(handle), start=2):
            filled: dict[str, int] = {}
            for criterion in CRITERIA:
                text = (row.get(criterion) or "").strip()
                if not text:
                    continue
                if not text.isdigit() or not 1 <= int(text) <= 5:
                    raise ValueError(
                        f"{path}:{line}: {criterion} must be a whole number from 1 to 5, not {text!r}"
                    )
                filled[criterion] = int(text)
            if filled:
                scores[int(row["item"])] = filled
    return scores


def cohen_kappa(first: Sequence[int], second: Sequence[int]) -> float | None:
    """Unweighted Cohen's kappa of two raters over the same items; None when it is undefined."""
    if not first or len(first) != len(second):
        return None
    n = len(first)
    agree = sum(a == b for a, b in zip(first, second)) / n
    p1, p2 = Counter(first), Counter(second)
    chance = sum(p1[k] * p2[k] for k in set(p1) | set(p2)) / (n * n)
    return None if chance == 1 else (agree - chance) / (1 - chance)


def summarise_ratings(paths: Sequence[str | Path]) -> list[list[str]]:
    """Mean, spread and share of 4 or 5 per criterion over all raters, and for two raters the agreement."""
    sheets = [read_sheet(p) for p in paths]
    table = [
        [
            "criterion",
            "ratings",
            "mean",
            "sd",
            "share 4-5",
            "exact agreement",
            "mean abs diff",
            "kappa",
        ]
    ]
    for criterion in CRITERIA:
        values = [s[c] for sheet in sheets for s in sheet.values() for c in s if c == criterion]
        if not values:
            table.append([criterion, "0", "n/a", "n/a", "n/a", "n/a", "n/a", "n/a"])
            continue
        row = [
            criterion,
            str(len(values)),
            f"{statistics.fmean(values):.2f}",
            f"{statistics.pstdev(values):.2f}",
            f"{sum(v >= 4 for v in values) / len(values) * 100:.0f}%",
            "n/a",
            "n/a",
            "n/a",
        ]
        if len(sheets) == 2:
            common = sorted(
                i
                for i in sheets[0]
                if i in sheets[1] and criterion in sheets[0][i] and criterion in sheets[1][i]
            )
            a, b = [sheets[0][i][criterion] for i in common], [
                sheets[1][i][criterion] for i in common
            ]
            if common:
                row[5] = f"{sum(x == y for x, y in zip(a, b)) / len(common) * 100:.0f}%"
                row[6] = f"{statistics.fmean(abs(x - y) for x, y in zip(a, b)):.2f}"
                kappa = cohen_kappa(a, b)
                row[7] = "n/a" if kappa is None else f"{kappa:.2f}"
        table.append(row)
    return table
