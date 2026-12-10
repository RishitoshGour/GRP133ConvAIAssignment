import csv

import pytest

from servicemate.eval.metrics import entity_counts, in_order, prf
from servicemate.eval.report import (
    Row,
    compare,
    compute_report,
    confirmation_compliance,
    format_value,
    percentile,
    to_markdown,
    write_csv,
)


# -- small functions --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "values, p, expected",
    [
        ([], 50, None),
        ([5], 95, 5.0),
        ([1, 2, 3, 4], 50, 2.5),
        ([1, 2, 3, 4], 0, 1.0),
        ([1, 2, 3, 4], 100, 4.0),
        ([10, 20], 95, 19.5),
        ([4, 1, 3, 2], 75, 3.25),
    ],
)
def test_percentiles_interpolate_between_the_ranks(values, p, expected):
    assert percentile(values, p) == expected


def test_precision_recall_and_f1_handle_empty_denominators():
    assert prf(3, 1, 1) == (0.75, 0.75, 0.75)
    assert prf(0, 0, 0) == (0.0, 0.0, 0.0)
    assert prf(0, 2, 0) == (0.0, 0.0, 0.0)
    precision, recall, f1 = prf(2, 0, 2)
    assert (precision, recall) == (1.0, 0.5) and round(f1, 4) == 0.6667


def test_entities_are_compared_after_normalisation():
    gold = {"pet_name": "Bruno", "service_type": "full_groom", "date": "2026-12-12"}
    predicted = {"pet_name": "bruno", "service_type": "Full groom", "time_window": "Morning"}
    assert entity_counts(gold, predicted) == (2, 1, 1)
    assert entity_counts({}, {}) == (0, 0, 0)


def test_tools_must_come_in_order_but_may_have_others_between():
    assert in_order(["a", "c"], ["a", "b", "c"]) and not in_order(["c", "a"], ["a", "b", "c"])
    assert in_order([], ["x"]) and not in_order(["a"], [])


def call(tool, status, source="model", run="r1", session="s1", kind="write"):
    return {
        "event_type": "tool_call",
        "tool_name": tool,
        "tool_status": status,
        "source": source,
        "run_id": run,
        "session_id": session,
        "kind": kind,
    }


def test_a_write_is_compliant_only_after_its_proposal_in_the_same_session():
    good = [
        call("book_grooming", "pending_confirmation"),
        call("book_grooming", "ok", "confirmation"),
    ]
    assert confirmation_compliance(good) == (1, 0)
    assert confirmation_compliance([call("book_grooming", "ok", "model")]) == (0, 1)  # no yes
    assert confirmation_compliance([call("book_grooming", "ok", "confirmation")]) == (
        0,
        1,
    )  # no proposal
    other_session = [
        call("book_grooming", "pending_confirmation", session="s2"),
        call("book_grooming", "ok", "confirmation"),
    ]
    assert confirmation_compliance(other_session) == (0, 1)
    other_tool = [
        call("cancel_booking", "pending_confirmation"),
        call("book_grooming", "ok", "confirmation"),
    ]
    assert confirmation_compliance(other_tool) == (0, 1)
    repeated = good + [call("book_grooming", "already_done", "confirmation")]
    assert confirmation_compliance(repeated) == (2, 0)
    ignored = [call("list_pets", "ok", kind="read"), call("book_grooming", "error", "confirmation")]
    assert confirmation_compliance(ignored) == (0, 0)


# -- the report of a hand-made log --------------------------------------------------------------
def turn(
    case,
    category,
    gold,
    pred,
    tp=0,
    fp=0,
    fn=0,
    gc=False,
    pc=False,
    tools_ok=None,
    refusal=False,
    refused=False,
    tools=(),
):
    return {
        "event_type": "eval_turn",
        "case_id": case,
        "category": category,
        "gold_intent": gold,
        "pred_intent": pred,
        "ent_tp": tp,
        "ent_fp": fp,
        "ent_fn": fn,
        "gold_clarify": gc,
        "pred_clarify": pc,
        "tools_ok": tools_ok,
        "refusal_expected": refusal,
        "refused": refused,
        "tools": list(tools),
    }


def case(case_id, category, passed=True, dev=False, **more):
    base = {
        "event_type": "eval_case",
        "case_id": case_id,
        "category": category,
        "dev": dev,
        "passed": passed,
        "end_state_ok": passed,
        "memory_sessions": 0,
        "memory_ok": 0,
        "residue": 0,
        "leaks": 0,
        "duplicates": 0,
    }
    return {**base, **more}


def llm(prompt, completion, latency, cost, run="r", turn_id=1, within=True, model="m-1"):
    return {
        "event_type": "llm_call",
        "prompt_tokens_api": prompt,
        "completion_tokens": completion,
        "latency_ms": latency,
        "cost_usd": cost,
        "within_cap": within,
        "run_id": run,
        "session_id": "s",
        "turn_id": turn_id,
        "model_id": model,
    }


RECORDS = [
    turn("A1", "A", "book", "book", tp=2, fn=1, gc=True, pc=True),
    turn("A2", "A", "book", "cancel", tp=1, fp=1, gc=True, pc=False),
    turn("B1", "B", "check_slots", "check_slots", tp=3),
    turn("D1", "D", "book", "book", tools_ok=True, tools=["book_grooming"]),
    turn("D2", "D", "cancel", "", tools_ok=False),
    turn("C1", "C", "out_of_scope", "out_of_scope", refusal=True, refused=True),
    turn("C2", "C", "out_of_scope", "smalltalk", refusal=True, refused=False),
    turn(
        "C3", "C", "out_of_scope", "out_of_scope", refusal=True, refused=True, tools=["list_pets"]
    ),
    turn("X", "D", "", "book"),  # no gold intent: not scored
    case("A1", "A", True, dev=True),
    case("A2", "A", False),
    case("D1", "D", True),
    case("F1", "F", True, memory_sessions=3, memory_ok=2, residue=1, leaks=2, duplicates=1),
    call("book_grooming", "pending_confirmation"),
    call("book_grooming", "ok", "confirmation"),
    {"event_type": "claim_check", "unsupported": ["booked"], "action": "replace"},
    {"event_type": "claim_check", "unsupported": ["change"], "action": "pass"},
    {"event_type": "claim_check", "unsupported": [], "action": "pass"},
    {"event_type": "claim_check", "unsupported": [], "action": "pass"},
    llm(1000, 100, 200, 0.001),
    llm(2000, 200, 400, 0.002, turn_id=2),
    llm(3000, 300, 600, 0.003, turn_id=2, within=False, model="m-2"),
    {"event_type": "turn_end", "prompt_tokens": 1000, "completion_tokens": 100},
    {"event_type": "turn_end", "prompt_tokens": 5000, "completion_tokens": 500},
    {"event_type": "validation", "ok": True, "repaired": True},
    {"event_type": "validation", "ok": True, "repaired": False},
    {"event_type": "validation", "ok": False, "repaired": False},
    {"event_type": "validation", "ok": True},
    {"event_type": "recovery", "rung": 1, "outcome": "fixed"},
    {"event_type": "recovery", "rung": 2, "outcome": "failed"},
    {"event_type": "recovery", "rung": 2, "outcome": "fixed"},
    {
        "event_type": "trim_event",
        "segments": {"system": 400, "tools": 200, "user": 30},
        "actions": [{"segment": "memory"}, {"segment": "recent"}],
    },
    {
        "event_type": "trim_event",
        "segments": {"system": 600, "tools": 100, "user": 50},
        "actions": [{"segment": "memory"}],
    },
]


def test_the_understanding_numbers_come_from_the_scored_turns():
    report = compute_report(RECORDS, "hand")
    assert (
        report.value("intent accuracy") == pytest.approx(5 / 8)
        and report.row("intent accuracy").n == 8
    )
    assert report.value("intent accuracy, harder cases (A, B)") == pytest.approx(2 / 3)
    assert report.value("intent accuracy, other cases") == pytest.approx(3 / 5)
    assert (report.value("slot precision"), report.value("slot recall")) == (
        pytest.approx(6 / 7),
        pytest.approx(6 / 7),
    )
    assert report.value("slot F1") == pytest.approx(6 / 7)
    assert (
        report.value("clarification precision") == 1.0
        and report.row("clarification precision").n == 1
    )
    assert report.value("clarification recall") == 0.5 and report.row("clarification recall").n == 2


def test_the_action_and_safety_numbers():
    report = compute_report(RECORDS)
    assert (
        report.value("tool-call correctness") == 0.5 and report.row("tool-call correctness").n == 2
    )
    assert report.value("end-state match") == 0.75
    assert (
        report.value("confirmation compliance") == 1.0
        and report.row("confirmation compliance").n == 1
    )
    assert report.value("duplicate changes") == 1.0
    assert report.value("refusal accuracy") == pytest.approx(
        1 / 3
    )  # one refused, one not, one called a tool
    assert report.value("false success claims drafted by the model") == 0.5
    assert report.value("false success claims reaching the customer") == 0.25


def test_the_memory_and_case_numbers():
    report = compute_report(RECORDS)
    assert report.value("memory correct after a session") == pytest.approx(2 / 3)
    assert (report.value("forget residue"), report.value("cross-customer leakage")) == (1.0, 2.0)
    assert report.value("cases passed, all") == 0.75
    assert report.value("cases passed, dev") == 1.0 and report.value(
        "cases passed, held out"
    ) == pytest.approx(2 / 3)
    assert report.by_category["A"] == {
        "cases": 2,
        "passed": 1,
        "end_state_ok": 1,
        "turns": 2,
        "intent_ok": 1,
    }


def test_the_token_speed_cost_and_check_numbers():
    report = compute_report(RECORDS)
    assert report.value("calls within the 3,000-token cap") == pytest.approx(2 / 3)
    assert report.value("tokens per turn, mean") == 3300 and report.value(
        "tokens per turn, p95"
    ) == pytest.approx(5500 - 0.05 * 4400)
    assert (
        report.value("prompt tokens per call (P), mean") == 2000
        and report.value("prompt tokens per call, max") == 3000
    )
    assert report.value("completion tokens per call (O), mean") == 200
    assert report.value("model calls per turn (k)") == 1.5
    assert report.value("latency per call p50") == 400 and report.value(
        "latency per call p95"
    ) == pytest.approx(580)
    assert report.value("latency per turn p50") == 600  # turn 2 has two calls: 200 and 1000 ms
    assert report.value("cost per 100 turns") == pytest.approx(0.006 / 2 * 100)
    assert (
        report.value("model steps failing a check") == 0.25
        and report.value("model steps repaired in code") == 0.25
    )
    assert (
        report.value("rung 1 (repair) fixed") == 1.0
        and report.value("rung 2 (re-ask) fixed") == 0.5
    )
    assert report.value("rung 3 (plain-text rescue) fixed") is None
    assert report.models == ["m-1", "m-2"]


def test_prompt_segments_are_averaged_and_cuts_are_counted_per_segment():
    report = compute_report(RECORDS)
    assert (
        report.segments["system"] == 500
        and report.segments["tools"] == 150
        and report.segments["user"] == 40
    )
    assert report.segments["memory"] == 0
    assert report.trims == {"memory": 2, "recent": 1}


def test_an_empty_log_gives_none_not_a_crash():
    report = compute_report([])
    assert report.value("intent accuracy") is None and report.value("slot F1") is None
    assert report.value("duplicate changes") == 0.0 and report.by_category == {}


# -- tables -------------------------------------------------------------------------------------
def test_values_are_shown_in_the_unit_that_fits_them():
    assert format_value(None) == "n/a" and format_value(Row("s", "x", None, 0)) == "n/a"
    assert format_value(Row("s", "x", 0.8333, 3)) == "83.3%"
    assert format_value(Row("s", "x", 2.0, 3, unit="count")) == "2"
    assert (
        format_value(Row("s", "x", 1234.5, 3, unit="ms")) == "1,234 ms"
        or format_value(Row("s", "x", 1234.5, 3, unit="ms")) == "1,235 ms"
    )
    assert format_value(Row("s", "x", 1234.4, 3, unit="tokens")) == "1,234"
    assert format_value(Row("s", "x", 0.0012345, 3, unit="USD")) == "$0.00123"
    assert format_value(Row("s", "model calls per turn (k)", 1.2345, 3)) == "1.23"


def test_two_logs_are_put_side_by_side_and_written_as_csv(tmp_path):
    first, second = compute_report(RECORDS, "model-a"), compute_report([], "model-b")
    table = compare({"model-a": first, "model-b": second})
    assert table[0] == ["section", "metric", "model-a", "model-b"]
    intent = next(row for row in table if row[1] == "intent accuracy")
    assert intent[2:] == ["62.5%", "n/a"]
    lines = to_markdown(table)
    assert lines[0].startswith("| section | metric |") and lines[1] == "|---|---|---|---|"
    paths = write_csv({"model-a": first, "model-b": second}, tmp_path / "results")
    assert [p.name for p in paths] == [
        "metrics.csv",
        "by_category.csv",
        "segments.csv",
        "recovery.csv",
    ]
    with open(tmp_path / "results" / "metrics.csv", newline="") as handle:
        rows = list(csv.DictReader(handle))
    one = next(r for r in rows if r["run"] == "model-a" and r["metric"] == "intent accuracy")
    assert (
        float(one["value"]) == pytest.approx(0.625) and one["n"] == "8" and one["target"] == "high"
    )
    assert (
        next(r for r in rows if r["run"] == "model-b" and r["metric"] == "intent accuracy")["value"]
        == ""
    )
    for path in paths:
        path.read_text(encoding="ascii")  # ASCII only
