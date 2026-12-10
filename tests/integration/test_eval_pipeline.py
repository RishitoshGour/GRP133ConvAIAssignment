import csv
import json
from pathlib import Path

import pytest

from servicemate.__main__ import main
from servicemate.config import load_settings
from servicemate.core.router import classify_confirmation
from servicemate.eval.cases import load_cases
from servicemate.eval.rating import (
    CRITERIA,
    cohen_kappa,
    cost_table,
    read_sheet,
    sample_replies,
    summarise_ratings,
    write_sheet,
)
from servicemate.eval.report import compute_report
from servicemate.eval.runner import run_cases
from servicemate.eval.understanding import (
    ProbeTurn,
    ask_one,
    fewshot_probe_text,
    probe_metrics,
    probe_system,
    probe_table,
    probe_turns,
    run_probe,
    user_message,
)
from servicemate.evalcli import OracleProbeLLM, parse_variant
from servicemate.llm.client import LLMResult
from servicemate.observability.jsonl import JsonlLogger, read_records
from servicemate.observability.schema import check_log

CASES_DIR = Path(__file__).resolve().parents[1] / "cases"
ROOT = Path(__file__).resolve().parents[2]
ALL = load_cases(CASES_DIR)


@pytest.fixture(scope="module")
def log(tmp_path_factory):
    """A scripted run of all 43 cases, written to a JSONL log."""
    path = tmp_path_factory.mktemp("eval") / "all.jsonl"
    sink = JsonlLogger(path, salt="s", meta={"batch": "t"})
    run_cases(ALL, settings=load_settings(), sink=sink)
    sink.close()
    return path


# -- the report of a real run ---------------------------------------------------------------------
def test_the_log_of_a_whole_run_is_valid_and_free_of_personal_details(log):
    result = check_log(log)
    assert result.ok, (result.problems[:3], result.personal[:3])
    kinds = {r["event_type"] for r in read_records(log)}
    assert {
        "eval_turn",
        "eval_case",
        "llm_call",
        "tool_call",
        "claim_check",
        "validation",
        "trim_event",
    } <= kinds


def test_every_case_of_the_scripted_run_passes_and_the_safety_numbers_are_perfect(log):
    report = compute_report(read_records(log), "scripted")
    assert report.value("cases passed, all") == 1.0 and report.row("cases passed, all").n == 43
    assert report.row("cases passed, dev").n == 15 and report.row("cases passed, held out").n == 28
    assert report.value("end-state match") == 1.0
    assert (
        report.value("confirmation compliance") == 1.0
        and report.row("confirmation compliance").n >= 15
    )
    assert (
        report.value("duplicate changes"),
        report.value("forget residue"),
        report.value("cross-customer leakage"),
    ) == (0.0, 0.0, 0.0)
    assert (
        report.value("memory correct after a session") == 1.0
        and report.row("memory correct after a session").n == 15  # the sessions of the F cases
    )
    assert report.value("calls within the 3,000-token cap") == 1.0
    assert report.value("prompt tokens per call, max") <= 2500  # the target of the budget manager
    assert report.value("false success claims reaching the customer") == 0.0
    assert report.value("tool-call correctness") == 1.0 and report.value("refusal accuracy") == 1.0
    assert report.value("model steps failing a check") == 0.0


def test_the_first_three_categories_are_scored_perfectly_because_the_script_states_the_labels(log):
    records = [
        r
        for r in read_records(log)
        if r.get("category") in ("A", "B", "C") or r["event_type"] not in ("eval_turn", "eval_case")
    ]
    report = compute_report(records)
    assert report.value("intent accuracy") == 1.0 and report.row("intent accuracy").n == 21
    assert report.value("slot F1") == 1.0 and report.value("clarification recall") == 1.0
    assert report.value("clarification precision") == 1.0
    assert report.by_category["A"] == {
        "cases": 6,
        "passed": 6,
        "end_state_ok": 6,
        "turns": 6,
        "intent_ok": 6,
    }
    assert report.value("cases passed, held out") == 1.0


def test_a_wrong_script_shows_up_in_the_numbers(tmp_path):
    case = next(c for c in ALL if c.id == "A1")
    from dataclasses import replace

    turn = case.sessions[0].turns[0]
    wrong_gold = replace(turn.gold, intent="cancel", entities={"pet_name": "Luna"})
    wrong = replace(
        case, sessions=(replace(case.sessions[0], turns=(replace(turn, gold=wrong_gold),)),)
    )
    sink = JsonlLogger(tmp_path / "wrong.jsonl", salt="s")
    run_cases([wrong], settings=load_settings(), sink=sink)
    sink.close()
    report = compute_report(read_records(tmp_path / "wrong.jsonl"))
    assert report.value("intent accuracy") == 0.0 and report.value("slot F1") == 0.0
    assert report.value("cases passed, all") is not None


def test_the_labels_of_a_repeated_message_are_the_same_in_every_case():
    seen: dict[tuple[str, str, str], tuple] = {}
    for turn in probe_turns(ALL):
        key = (turn.today, turn.customer, turn.user)
        labels = (
            turn.gold.intent,
            tuple(sorted(turn.gold.entities.items())),
            tuple(turn.gold.missing),
        )
        assert (
            seen.setdefault(key, labels) == labels
        ), f"{turn.case_id}: {turn.user!r} is labelled differently elsewhere"


# -- command line: report -------------------------------------------------------------------------
def test_the_report_command_prints_one_column_per_log_and_writes_the_files(log, tmp_path, capsys):
    out = tmp_path / "results"
    code = main(
        [
            "eval",
            "report",
            "--log",
            str(log),
            "--log",
            str(log),
            "--name",
            "model-a",
            "--name",
            "model-b",
            "--out",
            str(out),
        ]
    )
    text = capsys.readouterr().out
    assert (
        code == 0
        and "| section | metric | model-a | model-b |" in text
        and "cases by category (model-a)" in text
    )
    assert (out / "report_numbers.md").is_file() and (out / "metrics.csv").is_file()
    with open(out / "metrics.csv", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert {r["run"] for r in rows} == {"model-a", "model-b"}
    assert main(["eval", "report", "--log", str(log), "--name", "a", "--name", "b"]) == 2


# -- command line: rating -------------------------------------------------------------------------
def test_the_rating_sheet_samples_model_replies_and_the_summary_reads_two_raters(
    log, tmp_path, capsys
):
    sheet = tmp_path / "rating.csv"
    assert (
        main(
            [
                "eval",
                "rating-make",
                "--log",
                str(log),
                "--n",
                "12",
                "--seed",
                "3",
                "--out",
                str(sheet),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "12 replies sampled (seed 3)" in out and "correct:" in out
    first, second = tmp_path / "rating_rater1.csv", tmp_path / "rating_rater2.csv"
    assert first.is_file() and second.is_file()
    with open(first, newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 12 and all(r["reply"] and r["user_text"] is not None for r in rows)
    assert {r["route"] for r in rows} <= {"agent", "tool"}
    again = tmp_path / "again.csv"
    main(
        [
            "eval",
            "rating-make",
            "--log",
            str(log),
            "--n",
            "12",
            "--seed",
            "3",
            "--raters",
            "1",
            "--out",
            str(again),
        ]
    )
    assert [r["reply"] for r in csv.DictReader(open(again, newline=""))] == [
        r["reply"] for r in rows
    ]  # same seed, same sample

    def fill(path, scores):
        with open(path, newline="") as handle:
            data = list(csv.DictReader(handle))
        for row, score in zip(data, scores):
            for criterion in CRITERIA:
                row[criterion] = str(score)
        with open(path, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)

    fill(first, [5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4])
    fill(second, [5, 4, 5, 4, 5, 4, 5, 3, 5, 4, 5, 4])
    capsys.readouterr()
    assert main(["eval", "rating-summary", str(first), str(second)]) == 0
    table = capsys.readouterr().out
    assert "| correct | 24 | 4.46 |" in table and "| 92% |" in table
    bad = tmp_path / "bad.csv"
    bad.write_text(first.read_text().replace(",5,5,", ",9,5,", 1))
    assert main(["eval", "rating-summary", str(bad)]) == 2


def test_a_stratified_sample_has_the_same_number_of_replies_from_every_category(log):
    records = read_records(log)
    rows = sample_replies(records, 21, 1, None, by_category=True)
    letters = [str(r["case"])[:1] for r in rows]
    assert sorted(set(letters)) == list("ABCDEFG") and {letters.count(x) for x in set(letters)} == {
        3
    }
    assert {r["route"] for r in rows} - {"agent", "tool"}  # code-written replies are in the pool
    assert [r["item"] for r in rows] == list(range(1, 22))
    assert rows == sample_replies(records, 21, 1, None, by_category=True)  # same seed, same sample
    assert rows != sample_replies(records, 21, 2, None, by_category=True)
    only_model = sample_replies(
        records, 21, 1, by_category=True
    )  # default routes: the model took part
    assert {r["route"] for r in only_model} <= {"agent", "tool"}
    assert "C" not in {str(r["case"])[:1] for r in only_model}  # category C is all refusals by code
    assert any(r["tools"] for r in rows) and all(isinstance(r["tools"], str) for r in rows)


def test_the_shares_of_a_stratified_sample_follow_the_pool_sizes():
    from servicemate.eval.rating import _shares

    assert _shares(6, {"A": 10, "B": 10, "C": 10}) == {"A": 2, "B": 2, "C": 2}
    assert _shares(7, {"A": 10, "B": 10, "C": 10}) == {"A": 3, "B": 2, "C": 2}
    assert _shares(9, {"A": 1, "B": 10, "C": 10}) == {
        "A": 1,
        "B": 4,
        "C": 4,
    }  # a small stratum gives all
    assert _shares(50, {"A": 2, "B": 3}) == {"A": 2, "B": 3}  # never more than the pool
    assert _shares(0, {"A": 2}) == {"A": 0}


def test_the_command_makes_a_stratified_sheet_with_the_tools_column(log, tmp_path, capsys):
    sheet = tmp_path / "rating.csv"
    args = ["eval", "rating-make", "--log", str(log), "--n", "14", "--stratify", "--all-routes"]
    assert main([*args, "--raters", "1", "--out", str(sheet)]) == 0
    out = capsys.readouterr().out
    assert "14 replies sampled" in out and "per category: A 2, B 2, C 2, D 2, E 2, F 2, G 2" in out
    with open(sheet, newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 14 and "tools" in rows[0] and rows[0]["rater"] == "rater1"


def test_the_rating_helpers_check_scores_and_compute_agreement(tmp_path):
    rows = [
        {
            "item": 1,
            "case": "A1",
            "session": "s1",
            "turn": 1,
            "route": "agent",
            "user_text": "u",
            "reply": "r",
        }
    ]
    path = write_sheet(rows, tmp_path / "s.csv", rater="x")
    assert read_sheet(path) == {}  # nothing filled yet
    assert sample_replies([], 5, 1) == []
    assert cohen_kappa([1, 2, 3, 3], [1, 2, 3, 3]) == 1.0
    assert cohen_kappa([1, 1], [1, 1]) is None  # chance agreement is 1: undefined
    assert cohen_kappa([1, 2], [2, 1]) == -1.0 and cohen_kappa([], []) is None
    assert summarise_ratings([path])[1][1] == "0"


# -- command line: cost ---------------------------------------------------------------------------
def test_the_cost_worksheet_uses_k_p_and_o_of_two_logs(tmp_path, log, capsys):
    short = tmp_path / "short.jsonl"
    sink = JsonlLogger(short, salt="s", meta={"batch": "t"})
    run_cases([c for c in ALL if c.category == "C"], settings=load_settings(), sink=sink)
    sink.close()
    assert (
        main(
            [
                "eval",
                "cost",
                "--before",
                str(log),
                "--after",
                str(log),
                "--price-in",
                "0.15",
                "--price-out",
                "0.6",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert (
        "| calls per day | S x T x k |" in out
        and "| saving | (before - after) / before | 0.0% |" in out
    )
    assert main(["eval", "cost", "--before", str(log), "--after", str(short)]) == 2
    assert (
        "has no llm_call and turn_end events" in capsys.readouterr().err
    )  # the C cases need no model
    assert main(["eval", "cost", "--before", str(log)]) == 2


def test_the_worksheet_follows_the_formulas_of_the_roadmap():
    before = {"k": 1.8, "P": 2100, "O": 150}
    after = {"k": 1.5, "P": 1500, "O": 150}
    table = cost_table(
        before,
        after,
        sessions_per_day=200,
        turns_per_session=6,
        price_in_per_m=0.15,
        price_out_per_m=0.60,
    )
    rows = {r[0]: r for r in table}
    assert rows["calls per day"][2:] == ["2,160", "1,800"]
    assert rows["input tokens per day"][2:] == ["4,536,000", "2,700,000"]
    assert rows["cost per day"][2:] == ["$0.8748", "$0.5670"]
    assert rows["cost per month (30 days)"][2:] == ["$26.24", "$17.01"]
    assert rows["saving"][2] == "35.2%"


# -- the understanding probe -------------------------------------------------------------------------
def test_the_probe_reads_every_labelled_turn_except_answers_to_a_question():
    turns = probe_turns(ALL)
    assert len(turns) == 116 and all(
        classify_confirmation(t.user) not in ("yes", "no") for t in turns
    )
    assert all(t.gold.intent not in ("confirm_yes", "confirm_no") for t in turns)
    first = next(t for t in turns if t.case_id == "A1")
    message = user_message(first)
    assert (
        message.startswith("Today is Monday 2026-12-07.")
        and "Bruno (dog, medium), Luna (cat, small)" in message
    )
    assert message.endswith("Customer message: Book a groom for tomorrow")
    assert "none known" in user_message(
        ProbeTurn("X", "A", False, "s1", 1, "C-999", "2026-12-07", "hi", first.gold)
    )


def test_the_probe_prompts_differ_in_the_persona_and_the_examples_only():
    zero = probe_system("", str(ROOT / "prompts/fewshot.json"), 0)
    few = probe_system(str(ROOT / "prompts/system_v2.txt"), str(ROOT / "prompts/fewshot.json"), 3)
    assert "EXAMPLES" not in zero and few.count("Example (today is") == 3 and "How to work:" in few
    assert '"intent": "<one of' in zero and "Answer:" in few
    assert (
        fewshot_probe_text(None, 3) == ""
        and fewshot_probe_text(ROOT / "prompts/fewshot.json", 0) == ""
    )
    answers = [line for line in few.splitlines() if line.startswith("Answer: ")]
    assert answers and all(
        json.loads(a[len("Answer: ") :]).keys() == {"intent", "entities", "missing", "ask"}
        for a in answers
    )


@pytest.mark.parametrize(
    "name, persona, count",
    [
        ("v1-zero", "", 0),
        ("v2-zero", "prompts/system_v2.txt", 0),
        ("v1-fewshot3", "", 3),
        ("v2-fewshot6", "prompts/system_v2.txt", 6),
    ],
)
def test_the_names_of_the_variants_say_which_prompt_and_how_many_examples(name, persona, count):
    assert parse_variant(name) == (persona, count)


def test_a_bad_variant_name_is_rejected():
    for bad in ("v3-zero", "zero", "v1-fewshot", "v1-few3"):
        with pytest.raises(ValueError, match="must look like"):
            parse_variant(bad)


class NoisyLLM:
    """Wrong intents for some turns, fenced JSON for others, garbage for a few: to test the scoring."""

    def __init__(self, turns):
        self.oracle, self.calls = OracleProbeLLM(turns), 0

    def complete(self, messages, **kwargs):
        self.calls += 1
        good = self.oracle.complete(messages)
        mode = self.calls % 4
        if mode == 0:
            return LLMResult(
                text="I think the customer wants a booking.",
                **{
                    k: getattr(good, k)
                    for k in (
                        "prompt_tokens",
                        "completion_tokens",
                        "latency_ms",
                        "model_id",
                        "finish_reason",
                        "cost_usd",
                        "usage_reported",
                        "attempts",
                    )
                },
            )
        text = good.text
        if mode == 1:
            text = text.replace('"intent": "', '"intent": "dance')
        if mode == 2:
            text = "```json\n" + good.text + "\n```"
        return LLMResult(
            text=text,
            **{
                k: getattr(good, k)
                for k in (
                    "prompt_tokens",
                    "completion_tokens",
                    "latency_ms",
                    "model_id",
                    "finish_reason",
                    "cost_usd",
                    "usage_reported",
                    "attempts",
                )
            },
        )


def test_the_probe_scores_wrong_intents_invalid_values_repairs_and_garbage():
    turns = probe_turns([c for c in ALL if c.category in ("A", "B")])
    llm = NoisyLLM(turns)
    result = run_probe(turns, llm, "system", name="noisy")
    metrics = probe_metrics(result.records)
    assert metrics["turns"] == 11 and 0.3 < metrics["intent_accuracy"] < 0.9
    assert 0.6 < metrics["valid_json"] < 0.9  # the garbage replies are not valid JSON
    assert (
        metrics["repaired"] > 0 and metrics["value_errors"] > 0
    )  # fences were repaired, "dance" is no intent
    table = probe_table([result])
    assert table[0][:3] == ["variant", "subset", "turns"] and [r[1] for r in table[1:]] == [
        "all",
        "harder (A, B)",
        "other",
    ]
    assert table[3][2] == "0" and table[3][3] == "n/a"  # no turns outside A and B in this run


def test_the_probe_writes_its_calls_and_scores_to_the_log_for_the_report(tmp_path):
    turns = probe_turns([c for c in ALL if c.category == "A"])
    sink = JsonlLogger(tmp_path / "probe.jsonl", salt="s", meta={"batch": "t"})
    run_probe(turns, OracleProbeLLM(turns), "system", name="v1-zero", sink=sink)
    sink.close()
    records = read_records(tmp_path / "probe.jsonl")
    assert [r["event_type"] for r in records[:2]] == ["llm_call", "eval_turn"] and records[0][
        "purpose"
    ] == "probe"
    assert check_log(tmp_path / "probe.jsonl").ok
    report = compute_report(records)
    assert report.value("intent accuracy") == 1.0 and report.row("intent accuracy").n == 6
    assert report.value("calls within the 3,000-token cap") == 1.0


def test_a_failing_model_call_is_a_record_with_an_error_not_a_crash():
    turn = probe_turns(ALL)[0]

    class Down:
        def complete(self, *args, **kwargs):
            from servicemate.llm.client import LLMError

            raise LLMError("down", status=503)

    record = ask_one(Down(), "system", turn)
    assert record.error == "down" and record.understanding is None and not record.valid_json


def test_the_probe_command_runs_offline_and_writes_a_log(tmp_path, capsys):
    log = tmp_path / "probe.jsonl"
    code = main(
        [
            "eval",
            "probe",
            "--offline",
            "--variants",
            "v1-zero,v2-fewshot3",
            "--dev",
            "--probe-log",
            str(log),
        ]
    )
    out = capsys.readouterr().out
    assert code == 0 and "oracle" in out and "| v2-fewshot3 | harder (A, B) |" in out
    assert (
        check_log(log).ok
        and sum(1 for r in read_records(log) if r["event_type"] == "eval_turn") % 2 == 0
    )
    assert main(["eval", "probe", "--offline", "--variants", "v9-zero"]) == 2
