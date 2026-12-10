import json

import pytest

from servicemate.app.bootstrap import build_offline_app
from servicemate.observability.jsonl import JsonlLogger, TeeLogger
from servicemate.observability.logger import ListLogger
from servicemate.observability.redact import Redactor
from servicemate.observability.schema import REQUIRED, check_log, validate_record
from servicemate.testing.fakes import act, final


def good_log(tmp_path, name="good.jsonl"):
    logger = JsonlLogger(tmp_path / name, salt="s", meta={"batch": "t", "git_commit": "abc"})
    script = [
        act("list_pets", {}),
        act("check_slots", {"date": "2026-12-12", "service_type": "full_groom", "pet_id": "P-1"}),
        final("There is a free slot on Saturday at 09:00 for your dog."),
    ]
    app = build_offline_app(script, logger=TeeLogger(ListLogger(), logger))
    logger.use_clock(app.clock)
    app.manager.handle_turn("C-101", "s1", "Is a slot free on Saturday for Bruno's full groom?")
    app.manager.handle_turn("C-101", "s1", "What are your opening hours?")
    logger.close()
    return tmp_path / name


def rewrite(path, change):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    records = change(records)
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


def test_a_log_written_by_the_system_passes_the_check(tmp_path):
    result = check_log(good_log(tmp_path))
    assert result.ok, (result.problems, result.personal)
    assert result.records > 10


@pytest.mark.parametrize("kind", sorted(REQUIRED))
def test_every_event_type_has_a_required_field_list(kind):
    assert isinstance(REQUIRED[kind], tuple)


def test_a_missing_required_field_is_reported():
    base = {"seq": 0, "ts_wall": "t", "ts_sim": "s", "event_type": "llm_call"}
    problems = validate_record(base)
    assert any("llm_call: missing model_id" in p for p in problems)
    assert any("missing run_id" in p for p in problems)
    assert validate_record({**base, "event_type": "nonsense"}) == ["unknown event_type 'nonsense'"]
    assert validate_record({"event_type": "error"})[:4] == [
        "missing seq",
        "missing ts_wall",
        "missing ts_sim",
        "error: missing kind",
    ]
    run_start = {"seq": 0, "ts_wall": "t", "ts_sim": "", "event_type": "run_start", "batch": "b"}
    assert validate_record(run_start) == []  # no turn fields for the run records
    assert any(
        "rung or kind" in p for p in validate_record({**run_start, "event_type": "recovery"})
    )


def test_a_deleted_line_breaks_the_sequence(tmp_path):
    path = good_log(tmp_path)
    rewrite(path, lambda rs: rs[:3] + rs[4:])
    assert any("seq is" in p for p in check_log(path).problems)


def test_a_log_whose_time_goes_back_is_reported(tmp_path):
    path = good_log(tmp_path)

    def back(rs):
        rs[5]["ts_wall"] = "2000-01-01T00:00:00.000+00:00"
        return rs

    rewrite(path, back)
    assert any("goes back in time" in p for p in check_log(path).problems)


def test_a_raw_customer_id_is_reported_twice_over(tmp_path):
    path = good_log(tmp_path)

    def leak(rs):
        rs[2]["customer_id"] = "C-101"
        rs[3]["reply"] = "Hello C-101"
        return rs

    rewrite(path, leak)
    result = check_log(path)
    assert any("raw customer_id" in p for p in result.problems)
    assert any("customer_id" in p for p in result.personal)


def test_personal_details_in_the_text_are_reported(tmp_path):
    path = good_log(tmp_path)

    def leak(rs):
        for r in rs:
            if r["event_type"] == "turn_end":
                r["reply"] = "Call Anita Rao on 9876543210 or mail a@b.test"
                return rs
        raise AssertionError("no turn_end")

    rewrite(path, leak)
    result = check_log(path)
    assert not result.ok
    found = " ".join(result.personal)
    assert "owner_name" in found and "phone" in found and "email" in found


def test_a_log_that_is_not_json_or_does_not_exist_is_a_problem_not_a_crash(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text("oops\n")
    assert any("not valid JSON" in p for p in check_log(bad).problems)
    assert any("No such file" in p for p in check_log(tmp_path / "none.jsonl").problems)


def test_the_check_uses_the_names_it_is_given(tmp_path):
    path = good_log(tmp_path)
    assert check_log(path, Redactor(pets=["Saturday"])).personal  # the word is in the replies
    assert not check_log(path, Redactor.default()).personal
