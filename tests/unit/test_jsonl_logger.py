import json
import threading

import pytest

from servicemate.app.bootstrap import build_offline_app
from servicemate.clock import FrozenClock
from servicemate.observability.jsonl import (
    JsonlLogger,
    TeeLogger,
    customer_hash,
    read_records,
)
from servicemate.observability.logger import EVENT_TYPES, REDACTED_FIELDS, BoundLogger, ListLogger
from servicemate.observability.redact import Redactor
from servicemate.testing.fakes import act, final


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="ascii").splitlines()]


def make(tmp_path, **kw):
    kw.setdefault("clock", FrozenClock("2026-12-07", "09:00"))
    kw.setdefault("salt", "test-salt")
    return JsonlLogger(tmp_path / "run.jsonl", **kw)


def test_every_record_has_sequence_times_event_type_and_the_fixed_meta(tmp_path):
    logger = make(tmp_path, meta={"batch": "b1", "git_commit": "abc123", "config_hash": "ff00"})
    logger.event("error", kind="x", message="m")
    logger.event("error", kind="y", message="n")
    logger.close()
    first, second = lines(tmp_path / "run.jsonl")
    assert (first["seq"], second["seq"]) == (0, 1)
    assert first["event_type"] == "error" and first["kind"] == "x"
    assert first["ts_sim"] == "2026-12-07T09:00:00"
    assert first["ts_wall"].endswith("+00:00")
    assert (first["batch"], first["git_commit"], first["config_hash"]) == ("b1", "abc123", "ff00")
    assert second["batch"] == "b1"


def test_the_customer_id_is_replaced_by_a_salted_hash_and_never_written(tmp_path):
    logger = make(tmp_path)
    logger.event("memory_op", op="list", customer_id="C-101", count=2)
    logger.close()
    record = lines(tmp_path / "run.jsonl")[0]
    assert "customer_id" not in record
    assert record["customer_hash"] == customer_hash("C-101", "test-salt")
    assert len(record["customer_hash"]) == 12
    assert record["customer_hash"] != customer_hash("C-101", "other-salt")
    assert record["customer_hash"] != customer_hash("C-102", "test-salt")
    assert b"C-101" not in (tmp_path / "run.jsonl").read_bytes()


def test_only_the_free_text_fields_are_redacted(tmp_path):
    logger = make(tmp_path, redactor=Redactor(pets=["Bruno"]))
    logger.event(
        "llm_call",
        text="mail a@b.test about Bruno",
        tool_args={"note": "call 9876543210", "pet_id": "P-1"},
        thought="Bruno is a dog",
        model_id="Bruno-model",
        prompt_tokens_api=10,
    )
    logger.event("turn_end", reply="Hi Bruno, a@b.test", user_text="9876543210")
    logger.close()
    first, second = lines(tmp_path / "run.jsonl")
    assert first["text"] == "mail [EMAIL] about [PET]"
    assert first["tool_args"] == {"note": "call [PHONE]", "pet_id": "P-1"}
    assert first["thought"] == "[PET] is a dog"
    assert first["model_id"] == "Bruno-model" and first["prompt_tokens_api"] == 10
    assert second["reply"] == "Hi [PET], [EMAIL]" and second["user_text"] == "[PHONE]"
    assert {"text", "reply", "user_text", "tool_args", "thought"} <= set(REDACTED_FIELDS)


def test_memory_keys_and_validator_messages_repeat_the_customer_and_are_redacted_too(tmp_path):
    logger = make(tmp_path, redactor=Redactor(pets=["Bruno"]))
    message = 'check_slots: "pet_id" is "Bruno", use an id from list_pets such as P-1'
    logger.event("memory_op", op="propose", key="Bruno has sensitive skin", kind="pet")
    logger.event("memory_op", op="save", key="bruno_has_sensitive_skin", kind="pet")
    logger.event("memory_op", op="forget", keys=["time_preference", "Bruno_fear"], removed=2)
    logger.event(
        "validation",
        ok=False,
        errors=[message],
        warnings=["Bruno: 2026-12-13 is a Sunday, the centre is closed"],
    )
    logger.event("recovery", rung=2, errors=["pet_id is Bruno"])
    logger.close()
    propose, save, forget, validation, recovery = lines(tmp_path / "run.jsonl")
    assert propose["key"] == "[PET] has sensitive skin"
    assert save["key"] == "[PET]_has_sensitive_skin" and save["op"] == "save"
    assert forget["keys"] == ["time_preference", "[PET]_fear"] and forget["removed"] == 2
    assert validation["errors"] == [message.replace("Bruno", "[PET]")]
    assert validation["warnings"] == ["[PET]: 2026-12-13 is a Sunday, the centre is closed"]
    assert recovery["errors"] == ["pet_id is [PET]"]
    assert {"key", "keys", "errors", "warnings"} <= set(REDACTED_FIELDS)
    assert b"bruno" not in (tmp_path / "run.jsonl").read_bytes().lower()


def test_the_file_is_plain_ascii_even_for_other_scripts(tmp_path):
    logger = make(tmp_path)
    logger.event(
        "error", kind="x", message="caf\u00e9 \u0928\u092e\u0938\u094d\u0924\u0947 \u20b9500"
    )
    logger.close()
    raw = (tmp_path / "run.jsonl").read_bytes()
    raw.decode("ascii")  # does not raise
    assert (
        lines(tmp_path / "run.jsonl")[0]["message"]
        == "caf\u00e9 \u0928\u092e\u0938\u094d\u0924\u0947 \u20b9500"
    )


def test_an_unknown_event_type_is_a_programming_error(tmp_path):
    logger = make(tmp_path)
    with pytest.raises(ValueError, match="unknown event type"):
        logger.event("llm_cal", purpose="typo")
    assert set(EVENT_TYPES) >= {"llm_call", "claim_check", "run_start", "run_end", "turn_end"}


def test_the_file_is_append_only_and_the_sequence_continues_after_a_restart(tmp_path):
    first = make(tmp_path)
    first.event("error", kind="a")
    first.event("error", kind="b")
    first.close()
    second = make(tmp_path)
    second.event("error", kind="c")
    second.close()
    assert [r["kind"] for r in lines(tmp_path / "run.jsonl")] == ["a", "b", "c"]
    assert [r["seq"] for r in lines(tmp_path / "run.jsonl")] == [0, 1, 2]
    with pytest.raises(FileExistsError):
        make(tmp_path, exclusive=True)


def test_many_threads_write_whole_lines_with_unique_numbers(tmp_path):
    logger = make(tmp_path)

    def work(worker):
        for n in range(50):
            logger.event("error", kind="t", worker=worker, n=n)

    threads = [threading.Thread(target=work, args=(w,)) for w in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    logger.close()
    records = read_records(tmp_path / "run.jsonl")
    assert len(records) == 400
    assert sorted(r["seq"] for r in records) == list(range(400))


def test_the_clock_can_change_between_processes_and_meta_can_grow(tmp_path):
    logger = make(tmp_path)
    logger.event("error", kind="a")
    logger.use_clock(FrozenClock("2026-12-08", "10:30"))
    logger.set_meta(batch="later")
    logger.event("error", kind="b")
    logger.close()
    a, b = lines(tmp_path / "run.jsonl")
    assert a["ts_sim"].startswith("2026-12-07") and b["ts_sim"].startswith("2026-12-08T10:30")
    assert "batch" not in a and b["batch"] == "later"


def test_the_salt_comes_from_the_argument_then_the_environment_else_it_is_random(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("SERVICEMATE_LOG_SALT", "from-env")
    assert JsonlLogger(tmp_path / "a.jsonl").salt_source == "env"
    assert JsonlLogger(tmp_path / "b.jsonl", salt="x").salt_source == "argument"
    monkeypatch.delenv("SERVICEMATE_LOG_SALT")
    one, two = JsonlLogger(tmp_path / "c.jsonl"), JsonlLogger(tmp_path / "d.jsonl")
    assert one.salt_source == "random" and one._salt != two._salt


def test_a_bound_logger_adds_the_ids_and_the_customer_hash(tmp_path):
    logger = make(tmp_path)
    bound = BoundLogger(logger, run_id="r1", session_id="s1", turn_id=2, customer_id="C-101")
    bound.event("memory_op", op="list")
    logger.close()
    record = lines(tmp_path / "run.jsonl")[0]
    assert (record["run_id"], record["session_id"], record["turn_id"]) == ("r1", "s1", 2)
    assert record["customer_hash"] == customer_hash("C-101", "test-salt")


def test_the_tee_logger_feeds_a_list_and_a_file(tmp_path):
    listing, file = ListLogger(), make(tmp_path)
    tee = TeeLogger(listing, file)
    tee.event("error", kind="a")
    tee.event("memory_op", op="list")
    assert [e["event_type"] for e in tee.events] == ["error", "memory_op"]
    assert tee.of_type("memory_op") == [listing.events[1]]
    tee.close()
    assert len(lines(tmp_path / "run.jsonl")) == 2
    assert TeeLogger(file).events == []  # no list logger inside


def test_read_records_names_the_bad_line(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"a":1}\n\nnot json\n', encoding="ascii")
    with pytest.raises(ValueError, match=r"bad.jsonl:3: not valid JSON"):
        read_records(path)
    path.write_text("[1,2]\n", encoding="ascii")
    with pytest.raises(ValueError, match="must be a JSON object"):
        read_records(path)


def test_a_whole_offline_turn_writes_a_log_that_has_every_kind_of_event(tmp_path):
    logger = make(tmp_path, meta={"batch": "t"})
    script = [
        act(
            "check_slots", {"date": "2026-12-12", "service_type": "bath", "time_window": "morning"}
        ),
        final("Saturday morning has a free slot at 09:00."),
    ]
    app = build_offline_app(script, logger=TeeLogger(ListLogger(), logger))
    logger.use_clock(app.clock)
    result = app.manager.handle_turn("C-101", "s1", "Is there a free slot on Saturday morning?")
    logger.close()
    assert result.reply
    kinds = {r["event_type"] for r in read_records(tmp_path / "run.jsonl")}
    assert {
        "route_decision",
        "llm_call",
        "trim_event",
        "tool_call",
        "validation",
        "turn_end",
    } <= kinds
    assert b"C-101" not in (tmp_path / "run.jsonl").read_bytes()
