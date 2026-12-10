import json
import urllib.error
from pathlib import Path

import pytest

from servicemate.__main__ import main
from servicemate.config import ConfigError, load_settings
from servicemate.smoke import clean, hint, run_smoke
from servicemate.testing.fakes import FakeBackend, act

SETTINGS_FILE = Path(__file__).resolve().parents[2] / "configs" / "settings.yaml"
SECRET = "sk-test-secret-1234567890"
ENV = {
    "SERVICEMATE_LLM_BASE_URL": "https://llm.example.test/v1",
    "SERVICEMATE_LLM_MODEL": "model-x",
    "SERVICEMATE_LLM_API_KEY": SECRET,
}
SAT_9_ASHA = FakeBackend.slot_id("2026-12-12", "09:00", "Asha")
FRI_3PM_ASHA = FakeBackend.slot_id("2026-12-11", "15:00", "Asha")
CHECK = {
    "date": "2026-12-12",
    "service_type": "full_groom",
    "pet_id": "P-1",
    "time_window": "morning",
}


class FakeServer:
    """Plays an OpenAI-compatible chat endpoint: answers the smoke test's prompts and records requests."""

    def __init__(
        self,
        *,
        usage=True,
        chars_per_token=3.6,
        prompt_extra=0,
        reject_json=False,
        vary=False,
        prose=False,
        cut=False,
        status=200,
        error_text="",
        slot_id=SAT_9_ASHA,
    ):
        self.usage, self.chars_per_token, self.prompt_extra = usage, chars_per_token, prompt_extra
        self.reject_json, self.vary, self.prose = reject_json, vary, prose
        self.cut = cut
        self.status, self.error_text, self.slot_id = status, error_text, slot_id
        self.requests, self.auth, self.calls = [], [], 0

    def reply(self, messages):
        last = messages[-1]["content"]
        if last.startswith("Reply with the single word"):
            return "pong"
        if self.prose:
            return "Sure, I can help with that booking!"
        if last.startswith("OBSERVATION"):
            if '"tool":"list_pets"' in last:
                return act("check_slots", CHECK)
            if '"tool":"check_slots"' in last:
                book = {"pet_id": "P-1", "service_type": "full_groom", "slot_id": self.slot_id}
                return act("book_grooming", book)
        return act("list_pets", thought=f"call {self.calls}" if self.vary else "")

    def __call__(self, method, url, headers, body, timeout_s):
        if method == "GET":
            return 200, {}, b"{}"
        payload = json.loads(body)
        self.requests.append(payload)
        self.auth.append(headers.get("Authorization"))
        if self.status != 200:
            error = {"error": {"message": self.error_text}}
            return self.status, {}, json.dumps(error).encode()
        if payload.get("response_format") and self.reject_json:
            error = {"error": {"message": "response_format is not supported"}}
            return 400, {}, json.dumps(error).encode()
        self.calls += 1
        messages = payload["messages"]
        chars = sum(len(m["content"]) for m in messages)
        data = {
            "model": "model-x-2026-01-01",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "" if self.cut else self.reply(messages),
                    },
                    "finish_reason": "length" if self.cut else "stop",
                }
            ],
        }
        if self.usage:
            prompt = int(chars / self.chars_per_token) + self.prompt_extra
            data["usage"] = {"prompt_tokens": prompt, "completion_tokens": 30}
        headers_out = {
            "x-ratelimit-remaining-requests": "4999",
            "x-ratelimit-limit-tokens": "200000",
            "content-type": "application/json",
        }
        return 200, headers_out, json.dumps(data).encode()


def smoke(server, settings=None, env=ENV, **kwargs):
    lines = []
    code = run_smoke(
        settings or load_settings(),
        env,
        transport=server,
        sleep=lambda seconds: None,
        write=lines.append,
        **kwargs,
    )
    return code, "\n".join(lines)


def row(text, name):
    return next(line for line in text.splitlines() if line.startswith(name))


def test_a_cooperative_server_passes_every_check():
    server = FakeServer()
    code, text = smoke(server)
    assert code == 0 and "SMOKE TEST PASSED" in text and "FAIL" not in text
    for name in ("connection", "token usage", "step protocol", "token cap", "agent booking"):
        assert " ok " in row(text, name), name
    assert "x-ratelimit-remaining-requests=4999" in text
    assert "react_step" in text and "Totals: 7 model calls" in text
    assert (
        "tool calls: list_pets ok; check_slots ok; book_grooming pending_confirmation; "
        "book_grooming ok (confirmation); list_bookings ok (read_back)"
    ) in text
    assert len(server.requests) == 7
    assert set(server.auth) == {"Bearer " + SECRET}  # the key is sent ...
    assert SECRET not in text  # ... and never printed


def test_a_rejected_key_stops_at_the_first_check_and_is_never_printed():
    error = "Incorrect API key provided: sk-test-****7890. Find your key at https://platform.example.test/keys."
    server = FakeServer(status=401, error_text=error)
    code, text = smoke(server)
    assert code == 1 and "SMOKE TEST FAILED: connection" in text
    assert "Check the key in .env" in text
    assert "sk-test" not in text and "7890" not in text and SECRET not in text
    assert len(server.requests) == 1 and "step protocol" not in text


def test_known_provider_complaints_come_with_the_fix():
    max_tokens = (
        "Unsupported parameter: 'max_tokens' is not supported. Use 'max_completion_tokens'."
    )
    _, text = smoke(FakeServer(status=400, error_text=max_tokens))
    assert "llm.max_tokens_param: max_completion_tokens" in text
    temperature = "Unsupported value: 'temperature' does not support 0.0 with this model."
    _, text = smoke(FakeServer(status=400, error_text=temperature))
    assert "llm.send_temperature: false" in text
    _, text = smoke(FakeServer(status=404, error_text="model not found"))
    assert "SERVICEMATE_LLM_BASE_URL" in text
    thinking = "Thinking level MINIMAL is not supported for this model."
    _, text = smoke(FakeServer(status=400, error_text=thinking))
    assert "llm.reasoning_effort" in text


def test_missing_usage_numbers_are_a_warning_not_a_failure():
    code, text = smoke(FakeServer(usage=False))
    assert code == 0 and " warn " in row(text, "token usage")
    assert "no usage numbers" in text


def test_prose_instead_of_the_json_step_fails_the_protocol_and_the_booking():
    code, text = smoke(FakeServer(prose=True))
    assert code == 1 and " FAIL " in row(text, "step protocol")
    assert " FAIL " in row(text, "agent booking")
    assert "SMOKE TEST FAILED: step protocol, agent booking" in text


def test_a_reply_cut_off_at_the_token_limit_points_to_reasoning_models():
    code, text = smoke(FakeServer(cut=True))
    assert code == 1 and " warn " in row(text, "connection")
    assert " FAIL " in row(text, "step protocol") and "reasoning model" in text
    assert "llm.reasoning_effort" in text


def test_a_prompt_that_breaks_the_token_cap_fails():
    code, text = smoke(FakeServer(prompt_extra=2500))
    assert code == 1 and " FAIL " in row(text, "token cap")
    assert " FAIL " in row(text, "agent token cap")


def test_an_estimator_that_undercounts_is_only_a_warning():
    code, text = smoke(FakeServer(chars_per_token=2.5))
    assert code == 0 and " warn " in row(text, "estimate gap")
    assert "raise budget.safety_margin" in text


def test_json_mode_is_reported_either_way_without_failing():
    code, text = smoke(FakeServer(reject_json=True))
    assert code == 0 and "not accepted" in row(text, "json mode")
    code, text = smoke(FakeServer(), settings=_with(json_mode=True))
    assert code == 0 and "already on" in row(text, "json mode")


def test_replies_that_differ_at_temperature_zero_are_a_warning():
    code, text = smoke(FakeServer(vary=True))
    assert code == 0 and " warn " in row(text, "repeatability")
    code, text = smoke(FakeServer(), repeats=1)
    assert "repeatability" not in text


def test_a_booking_on_the_wrong_day_is_a_warning():
    code, text = smoke(FakeServer(slot_id=FRI_3PM_ASHA))
    assert code == 0 and " warn " in row(text, "agent booking")
    assert "Saturday morning slot" in text


def test_the_local_provider_checks_that_the_server_is_up_first():
    def down(method, url, headers, body, timeout_s):
        raise OSError("refused")

    settings = load_settings()
    settings.llm.provider = "local"
    code, text = smoke(down, settings=settings, env={"SERVICEMATE_LOCAL_MODEL": "llama3"})
    assert code == 1 and "no answer from the local server" in text


def test_missing_variables_are_a_config_error_not_a_traceback():
    with pytest.raises(ConfigError, match="SERVICEMATE_LLM_BASE_URL"):
        smoke(FakeServer(), env={})


def test_clean_removes_keys_and_anything_that_looks_like_one():
    assert clean("bad key sk-abc12345678 here") == "bad key [redacted] here"
    assert (
        clean("the value hunter2-hunter2 is secret", "hunter2-hunter2")
        == "the value [key] is secret"
    )
    assert clean("provided: ****7890.") == "provided: [redacted]."
    assert "[redacted]" in clean("token " + "a1" * 20)
    assert clean("HTTP 429: rate limit\nreached") == "HTTP 429: rate limit reached"


def test_hints():
    assert ".env" in hint(401, "")
    assert "SERVICEMATE_LLM_BASE_URL" in hint(404, "")
    assert hint(500, "oops") == ""


def _with(**changes):
    settings = load_settings()
    for name, value in changes.items():
        setattr(settings.llm, name, value)
    return settings


def test_the_command_line_reports_missing_variables_with_exit_code_2(monkeypatch, capsys):
    for name in ENV:
        monkeypatch.delenv(name, raising=False)
    args = ["smoke", "--config", str(SETTINGS_FILE), "--env-file", "/no/such/file.env"]
    assert main(args) == 2
    assert "SERVICEMATE_LLM_BASE_URL" in capsys.readouterr().err


def test_the_command_line_prints_the_report_and_exits_1_when_the_connection_fails(
    tmp_path, monkeypatch, capsys
):
    path = tmp_path / "settings.yaml"
    path.write_text("llm:\n  max_retries: 0\n", encoding="utf-8")
    for name, value in ENV.items():
        monkeypatch.setenv(name, value)

    def refuse(request, timeout=None):
        raise urllib.error.URLError(ConnectionRefusedError("refused"))

    monkeypatch.setattr("urllib.request.urlopen", refuse)
    code = main(["smoke", "--config", str(path), "--env-file", "/no/such/file.env"])
    out = capsys.readouterr().out
    assert code == 1 and "SMOKE TEST FAILED: connection" in out
    assert "llm.example.test" in out and SECRET not in out
