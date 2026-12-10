import csv
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from servicemate.__main__ import main
from servicemate.config import load_settings
from servicemate.core.prompt import SEGMENTS
from servicemate.eval.cases import load_cases
from servicemate.eval.runner import run_cases
from servicemate.eval.trims import (
    call_rows,
    describe_action,
    stacked_bars_svg,
    stress_checks,
    summary_lines,
    turn_rows,
    write_trim_files,
)
from servicemate.observability.jsonl import JsonlLogger, read_records
from servicemate.observability.schema import check_log

CASES_DIR = Path(__file__).resolve().parents[1] / "cases"
STRESS = load_cases(CASES_DIR, category="G")


def trim(case, turn, step, est, segments, actions=(), purpose="react_step", session="s1"):
    return {
        "event_type": "trim_event",
        "run_id": f"{case}/{session}",
        "session_id": session,
        "turn_id": turn,
        "step_id": step,
        "purpose": purpose,
        "prompt_tokens_est": est,
        "limit": 2500,
        "segments": segments,
        "actions": list(actions),
    }


def call(case, turn, step, api, est, purpose="react_step", session="s1", within_cap=True):
    return {
        "event_type": "llm_call",
        "run_id": f"{case}/{session}",
        "session_id": session,
        "turn_id": turn,
        "step_id": step,
        "purpose": purpose,
        "prompt_tokens_api": api,
        "prompt_tokens_est": est,
        "within_cap": within_cap,
    }


SEG = {"system": 500, "tools": 150, "state": 20, "memory": 0, "summary": 0, "recent": 200}


def test_every_call_is_joined_to_the_trim_event_written_just_before_it():
    cut = {
        "segment": "memory",
        "action": "reduce_k",
        "from": 5,
        "to": 1,
        "tokens_before": 300,
        "tokens_after": 60,
    }
    records = [
        trim("G2", 1, 1, 900, SEG),
        call("G2", 1, 1, 880, 900),
        trim("G2", 1, 2, 1200, {**SEG, "scratchpad": 300}, [cut]),
        call("G2", 1, 2, 1150, 1200),
    ]
    first, second = call_rows(records)
    assert (first.case, first.session, first.turn, first.step) == ("G2", "s1", 1, 1)
    assert first.actions == () and first.segments["system"] == 500 and first.limit == 2500
    assert second.actions == (cut,) and second.prompt_api == 1150 and second.prompt_est == 1200
    assert all(c.within_cap for c in (first, second))


def test_a_call_without_a_trim_event_is_kept_with_empty_segments():
    (row,) = call_rows([call("G1", 3, 1, 700, 720)])
    assert row.segments == {} and row.actions == () and row.limit == 0


def test_within_the_cap_is_recomputed_from_the_provider_count_and_the_reserve():
    rows = call_rows(
        [
            call("G1", 1, 1, 2600, 2400),
            call("G1", 2, 1, 2601, 2400),
            call("G1", 3, 1, 0, 0, within_cap=False),
        ]
    )
    assert [r.within_cap for r in rows] == [True, False, False]


def test_a_cut_is_described_in_one_line():
    assert (
        describe_action({"segment": "memory", "action": "reduce_k", "from": 5, "to": 3})
        == "memory:reduce_k 5->3"
    )
    text = describe_action(
        {
            "segment": "scratchpad",
            "action": "compress_observations",
            "level": 2,
            "tokens_before": 308,
            "tokens_after": 230,
        }
    )
    assert text == "scratchpad:compress_observations level 2 (308->230 tokens)"


def test_a_turn_shows_its_largest_call_and_every_distinct_cut():
    a = {"segment": "scratchpad", "action": "compress_observations", "level": 1}
    b = {"segment": "memory", "action": "reduce_k", "from": 3, "to": 1}
    records = [
        trim("G2", 4, 1, 1500, SEG),
        call("G2", 4, 1, 1400, 1500),
        trim("G2", 4, 2, 2400, {**SEG, "scratchpad": 400}, [a, b]),
        call("G2", 4, 2, 2100, 2400),
        trim("G2", 4, 3, 2300, {**SEG, "scratchpad": 300}, [a]),
        call("G2", 4, 3, 2000, 2300),
    ]
    (row,) = turn_rows(call_rows(records))
    assert (row.calls, row.max_prompt_api, row.max_prompt_est) == (3, 2100, 2400)
    assert row.segments["scratchpad"] == 400
    assert row.cut_segments == ("memory", "scratchpad")
    assert row.cuts == ("scratchpad:compress_observations level 1", "memory:reduce_k 3->1")


def test_the_window_of_the_short_term_strategy_is_read_from_the_trim_event():
    window = {"history_messages": 48, "verbatim_messages": 6, "summarised_messages": 0}
    records = [
        trim("G1", 1, 1, 900, SEG),
        call("G1", 1, 1, 900, 900),
        {**trim("G1", 2, 1, 900, SEG), **window},
        call("G1", 2, 1, 900, 900),
    ]
    old, new = call_rows(records)
    assert (old.history, old.dropped) == (-1, -1)  # a log made before the fields existed
    assert (new.history, new.verbatim, new.summarised, new.dropped) == (48, 6, 0, 42)
    first, second = turn_rows([old, new])
    assert (first.window, second.window) == ("n/a", "6 / 0 / 42")
    text = "\n".join(summary_lines([old, new]))
    assert "left out of the prompt on 1 of 1 calls, up to 42 messages" in text
    assert "window of the short-term" not in "\n".join(summary_lines([old]))


def test_the_summary_reports_headroom_the_estimate_error_and_the_cuts():
    records = [
        trim("G1", 1, 1, 1100, SEG),
        call("G1", 1, 1, 1000, 1100),
        trim("G1", 2, 1, 2200, SEG, [{"segment": "memory", "action": "reduce_k"}]),
        call("G1", 2, 1, 2000, 2200),
    ]
    text = "\n".join(summary_lines(call_rows(records)))
    assert "model calls: 2" in text and "2 of 2" in text
    assert "mean 1,500, largest 2,000, headroom to the prompt maximum of 2,600: 600" in text
    assert "+10.0 percent" in text
    assert "1 of 2 (1 cut actions)" in text
    assert summary_lines([]) == ["no model call in the log"]


def stress(case_id):
    return next(c for c in STRESS if c.id == case_id)


def test_a_stress_case_is_judged_by_its_gold_with_the_rules_of_the_case_runner():
    g1 = stress("G1")  # 25 turns, no cut, prompt <= 1,250 on every turn
    rows = []
    for turn in range(1, 26):
        api = 1200 if turn != 7 else 1300
        rows += [trim("G1", turn, 1, api, SEG), call("G1", turn, 1, api, api)]
    (check,) = stress_checks([g1], call_rows(rows))
    assert check.problems == ("turn 7: prompt 1,300 > 1,250",)
    assert check.result == "differs: turn 7: prompt 1,300 > 1,250"
    assert "no cut" in check.expected and "1,250" in check.expected
    assert "largest prompt 1,300 (provider), 25 calls, cuts: none" == check.actual

    cut = {"segment": "memory", "action": "cap_k"}
    rows = []
    for turn in range(1, 26):
        actions = [cut] if turn == 3 else []
        rows += [trim("G1", turn, 1, 900, SEG, actions), call("G1", turn, 1, 900, 900)]
    (check,) = stress_checks([g1], call_rows(rows))
    assert check.problems == ("turn 3: unexpected cut of memory",)


def test_a_cut_that_the_gold_expects_must_be_in_the_log():
    g2 = stress("G2")  # the last turn must cut memory
    rows = []
    for turn in range(1, 5):
        rows += [trim("G2", turn, 1, 1000, SEG), call("G2", turn, 1, 1000, 1000)]
    (check,) = stress_checks([g2], call_rows(rows))
    assert any("turn 4: no cut of memory (cut: none)" in p for p in check.problems)
    rows[-2] = trim(
        "G2", 4, 1, 1000, SEG, [{"segment": "memory", "action": "reduce_k", "from": 4, "to": 1}]
    )
    (check,) = stress_checks([g2], call_rows(rows))
    assert check.problems == () and check.result == "as expected"


def test_a_call_over_the_cap_is_reported_and_a_missing_case_is_said_so():
    g3 = stress("G3")
    rows = [trim("G3", 1, 1, 2700, SEG), call("G3", 1, 1, 2700, 2700)]
    (check,) = stress_checks([g3], call_rows(rows))
    assert any("over the cap" in p for p in check.problems)
    (missing,) = stress_checks([stress("G5")], call_rows(rows))
    assert missing.actual == "not in the log" and missing.problems == ()


def test_the_figure_is_valid_ascii_svg_with_one_bar_per_segment_and_turn():
    records = []
    for turn in range(1, 4):
        cuts = [{"segment": "memory", "action": "reduce_k"}] if turn == 2 else []
        records += [trim("G1", turn, 1, 1000, SEG, cuts), call("G1", turn, 1, 900, 1000)]
    turns = turn_rows(call_rows(records))
    svg = stacked_bars_svg(turns, "G1: a title with <markup> & more")
    svg.encode("ascii")
    root = ET.fromstring(svg)
    rects = [
        e
        for e in root.iter("{http://www.w3.org/2000/svg}rect")
        if e.get("height") and e.get("fill") != "#ffffff"
    ]
    segments_with_tokens = sum(1 for _ in SEG if SEG[_] > 0)
    assert len(rects) == 3 * segments_with_tokens + len(SEGMENTS)  # the bars and the legend squares
    assert svg.count("<circle") == 2  # one mark for the turn with a cut, one in the legend
    assert "&lt;markup&gt; &amp; more" in svg


# -- a scripted run of the six stress cases, read back through the tool --------------------------
@pytest.fixture(scope="module")
def stress_log(tmp_path_factory):
    path = tmp_path_factory.mktemp("trim") / "g.jsonl"
    sink = JsonlLogger(path, salt="s", meta={"batch": "t"})
    run_cases(STRESS, settings=load_settings(), sink=sink)
    sink.close()
    return path


def test_the_scripted_stress_cases_are_as_expected_in_their_own_log(stress_log):
    calls = call_rows(read_records(stress_log))
    checks = stress_checks(STRESS, calls)
    assert [c.case for c in checks] == ["G1", "G2", "G3", "G4", "G5", "G6"]
    assert [c.problems for c in checks] == [()] * 6, [(c.case, c.result) for c in checks]
    assert all(c.within_cap for c in calls)
    assert max(c.prompt_api for c in calls) + 400 <= 3000
    cuts = {
        c.case: sorted({a["segment"] for x in calls if x.case == c.case for a in x.actions})
        for c in checks
    }
    assert cuts["G1"] == []  # the 25-turn session stays under the target without any cut
    assert "memory" in cuts["G2"]  # the pasted message squeezes out the memory facts


def test_the_window_shows_what_the_strategy_leaves_out_of_every_prompt(stress_log):
    turns = turn_rows(call_rows(read_records(stress_log)))
    g1 = [t for t in turns if t.case == "G1"]
    assert [t.turn for t in g1] == list(range(1, 26))
    assert g1[0].dropped == 0 and g1[-1].dropped > 0  # a sliding window forgets the oldest pairs
    assert [t.dropped for t in g1] == sorted(t.dropped for t in g1)  # and never takes them back
    assert len({t.verbatim for t in g1[10:]}) == 1  # the window has a fixed size once it is full
    assert all(t.history - t.dropped == t.verbatim + t.summarised for t in g1)
    g6 = [
        t for t in turns if t.case == "G6"
    ]  # strategy S2: the summary takes what the window drops
    assert g6[-1].summarised > 0 and g6[-1].dropped == 0


def test_the_files_are_written_and_the_command_prints_the_table(stress_log, tmp_path, capsys):
    out = tmp_path / "task6"
    code = main(["eval", "trim", "--log", str(stress_log), "--out", str(out)])
    printed = capsys.readouterr().out
    assert code == 0
    assert "| G2 |" in printed and "as expected" in printed and "written to" in printed
    names = {p.name for p in out.iterdir()}
    assert {
        "trim_calls.csv",
        "trim_turns.csv",
        "trim_summary.md",
        "trim_G1.svg",
        "trim_G6.svg",
    } <= names
    rows = list(csv.DictReader(open(out / "trim_turns.csv", encoding="ascii")))
    assert {r["case"] for r in rows} >= {"G1", "G2", "G3"} and "scratchpad" in rows[0]
    ET.parse(out / "trim_G1.svg")
    assert "Stress cases: expected against the log" in (out / "trim_summary.md").read_text()


def test_the_command_needs_one_log_and_an_output_folder(stress_log, tmp_path, capsys):
    assert main(["eval", "trim", "--log", str(stress_log)]) == 2
    assert main(["eval", "trim", "--out", str(tmp_path)]) == 2
    assert "needs one --log and --out" in capsys.readouterr().err
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    assert main(["eval", "trim", "--log", str(empty), "--out", str(tmp_path / "o")]) == 1


def test_without_a_category_there_is_no_stress_table(stress_log, tmp_path, capsys):
    out = tmp_path / "plain"
    assert (
        main(["eval", "trim", "--log", str(stress_log), "--out", str(out), "--category", ""]) == 0
    )
    assert "Stress cases" not in (out / "trim_summary.md").read_text()
    assert write_trim_files(call_rows(read_records(stress_log)), [], tmp_path / "x")


def test_the_log_of_the_scripted_run_is_clean(stress_log):
    assert check_log(stress_log).ok
