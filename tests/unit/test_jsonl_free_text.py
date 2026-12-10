import json

import pytest

from servicemate.observability.jsonl import JsonlLogger


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_with_free_text_off_no_text_reaches_the_file_only_its_length_and_a_hash(tmp_path):
    logger = JsonlLogger(tmp_path / "off.jsonl", salt="s", free_text="off")
    logger.event(
        "turn_end",
        reply="I prefer mornings with Asha",
        user_text="Book Bruno at 9",
        text="raw model output",
        thought="think",
        tool_args={"pet_id": "P-1", "date": "2026-12-12"},
        route="agent",
    )
    logger.close()
    raw = (tmp_path / "off.jsonl").read_text()
    for secret in ("mornings", "Asha", "Bruno", "raw model", "think"):
        assert secret not in raw
    record = records(tmp_path / "off.jsonl")[0]
    assert record["reply"].startswith("[27 chars sha256:")
    assert record["tool_args"] == {"pet_id": "P-1", "date": "2026-12-12"}  # ids and dates stay
    assert record["route"] == "agent"


def test_the_same_text_gets_the_same_marker_inside_one_salt_and_another_one_outside(tmp_path):
    def marker(salt, text):
        logger = JsonlLogger(tmp_path / f"{salt}.jsonl", salt=salt, free_text="off")
        logger.event("error", kind="k", text=text)
        logger.close()
        return records(tmp_path / f"{salt}.jsonl")[-1]["text"]

    assert marker("a", "yes") == marker("a", "yes")
    assert marker("a", "yes") != marker("b", "yes")
    assert marker("a", "yes") != marker("a", "no")


def test_an_unknown_mode_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="free_text must be one of"):
        JsonlLogger(tmp_path / "x.jsonl", free_text="full")
