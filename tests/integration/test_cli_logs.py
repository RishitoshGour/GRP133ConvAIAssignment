import json
from pathlib import Path

from servicemate.__main__ import main
from servicemate.observability.jsonl import read_records
from servicemate.observability.schema import check_log

CASES_DIR = str(Path(__file__).resolve().parents[1] / "cases")


def run_cases(tmp_path, *extra):
    log = tmp_path / "logs" / "run.jsonl"
    code = main(
        [
            "cases",
            "run",
            "--dir",
            CASES_DIR,
            "--case",
            "D1",
            "--case",
            "E1",
            "--log",
            str(log),
            *extra,
        ]
    )
    return code, log


def test_cases_run_with_log_writes_a_clean_log_with_a_header_and_a_footer(tmp_path, capsys):
    code, log = run_cases(tmp_path)
    assert code == 0 and "Log written to" in capsys.readouterr().out
    records = read_records(log)
    assert records[0]["event_type"] == "run_start" and records[-1]["event_type"] == "run_end"
    start, end = records[0], records[-1]
    assert start["mode"] == "scripted" and start["cases"] == ["D1", "E1"]
    assert start["free_text"] == "redacted" and start["salt_source"] in ("env", "random")
    assert end["passed"] == 2 and end["total"] == 2
    assert all(r["batch"] == start["batch"] and r["git_commit"] for r in records)
    turn_events = [r for r in records if "run_id" in r and r["event_type"] != "eval_case"]
    assert {r["run_id"] for r in turn_events} == {"D1/s1", "E1/s1"}
    cases = [r for r in records if r["event_type"] == "eval_case"]
    assert [(c["case_id"], c["passed"]) for c in cases] == [("D1", True), ("E1", True)]
    assert (
        sum(1 for r in records if r["event_type"] == "eval_turn") == 4
    )  # D1 has 3 turns, E1 has 1
    result = check_log(log)
    assert result.ok, (result.problems[:3], result.personal[:3])


def test_a_log_file_is_never_appended_to_by_a_second_run(tmp_path):
    code, log = run_cases(tmp_path)
    assert code == 0
    try:
        run_cases(tmp_path)
    except FileExistsError as exc:
        assert "never appended to" in str(exc)
    else:
        raise AssertionError("the second run must refuse to append to a final-run log")


def test_log_check_command_says_ok_or_lists_the_problem(tmp_path, capsys):
    _, log = run_cases(tmp_path)
    capsys.readouterr()
    assert main(["log", "check", str(log)]) == 0
    assert "OK" in capsys.readouterr().out
    records = read_records(log)
    records[3]["reply"] = "write to a@b.test"
    log.write_text("".join(json.dumps(r) + "\n" for r in records))
    assert main(["log", "check", str(log)]) == 1
    out = capsys.readouterr().out
    assert "personal detail" in out and "email" in out and "NOT OK" in out


def test_manifest_command_writes_and_verifies_and_sees_a_change(tmp_path, capsys):
    manifest_dir = tmp_path / "logs"
    code, log = run_cases(tmp_path, "--manifest-dir", str(manifest_dir))
    assert code == 0 and (manifest_dir / "MANIFEST.sha256").is_file()
    data = json.loads((manifest_dir / "run_manifest.json").read_text())
    assert data["logs"]["run.jsonl"]["records"] > 10 and "config_hash" in data
    sums = str(manifest_dir / "MANIFEST.sha256")
    capsys.readouterr()
    assert main(["manifest", "verify", sums]) == 0
    assert "OK" in capsys.readouterr().out
    with open(log, "a", encoding="ascii") as handle:
        handle.write('{"edited": true}\n')
    assert main(["manifest", "verify", sums]) == 1
    assert "changed" in capsys.readouterr().err

    second = tmp_path / "other"
    assert main(["manifest", "write", str(log), "--out", str(second)]) == 0
    assert (second / "MANIFEST.sha256").is_file()
    assert main(["manifest", "write", str(tmp_path / "missing.jsonl"), "--out", str(second)]) == 2
