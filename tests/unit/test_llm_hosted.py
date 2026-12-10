import json
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from servicemate.llm.client import (
    LLMBadResponse,
    LLMClient,
    LLMError,
    LLMRateLimited,
    LLMTimeout,
    Message,
)
from servicemate.llm.hosted import HostedConfig, OpenAICompatClient
from servicemate.llm.local import LocalClient, local_config

MESSAGES = [Message("system", "be brief"), Message("user", "ping")]


class ScriptedTransport:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, method, url, headers, body, timeout):
        self.calls.append({"method": method, "url": url, "headers": headers, "body": body})
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def reply(text="pong", usage=True, model="model-x", status=200, headers=None, finish="stop"):
    payload = {"model": model, "choices": [{"message": {"content": text}, "finish_reason": finish}]}
    if usage:
        payload["usage"] = {"prompt_tokens": 120, "completion_tokens": 7}
    return status, headers or {}, json.dumps(payload).encode("utf-8")


def make_client(transport, **overrides):
    config = HostedConfig(
        base_url="https://llm.example/v1/", model="model-x", api_key="k-secret", **overrides
    )
    sleeps = []
    client = OpenAICompatClient(
        config, transport=transport, sleep=sleeps.append, perf_counter=iter(range(0, 1000)).__next__
    )
    return client, sleeps


def test_success_builds_the_request_and_reads_provider_usage():
    transport = ScriptedTransport(reply())
    client, _ = make_client(transport, price_in_per_m=1.0, price_out_per_m=2.0)
    result = client.complete(MESSAGES, max_tokens=300, temperature=0.2)

    call = transport.calls[0]
    body = json.loads(call["body"])
    assert call["method"] == "POST"
    assert call["url"] == "https://llm.example/v1/chat/completions"
    assert call["headers"]["Authorization"] == "Bearer k-secret"
    assert body["model"] == "model-x"
    assert body["max_tokens"] == 300 and body["temperature"] == 0.2 and body["stream"] is False
    assert body["messages"] == [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "ping"},
    ]

    assert result.text == "pong"
    assert (result.prompt_tokens, result.completion_tokens) == (120, 7)
    assert result.usage_reported is True and result.attempts == 1
    assert result.model_id == "model-x" and result.finish_reason == "stop"
    assert result.cost_usd == pytest.approx(120 / 1e6 * 1.0 + 7 / 1e6 * 2.0)
    assert result.latency_ms == pytest.approx(1000.0)  # fake perf counter ticks 1 s per call


def test_response_format_is_sent_only_in_json_mode():
    fmt = {"type": "json_object"}
    transport = ScriptedTransport(reply(), reply())
    on, _ = make_client(transport, json_mode=True)
    on.complete(MESSAGES, max_tokens=10, temperature=0, response_format=fmt)
    off, _ = make_client(transport, json_mode=False)
    off.complete(MESSAGES, max_tokens=10, temperature=0, response_format=fmt)
    assert json.loads(transport.calls[0]["body"])["response_format"] == fmt
    assert "response_format" not in json.loads(transport.calls[1]["body"])


def test_parameter_names_can_be_adapted_for_newer_hosted_models():
    transport = ScriptedTransport(reply())
    client, _ = make_client(
        transport, max_tokens_param="max_completion_tokens", send_temperature=False, seed=7
    )
    client.complete(MESSAGES, max_tokens=50, temperature=0.5)
    body = json.loads(transport.calls[0]["body"])
    assert body["max_completion_tokens"] == 50 and "max_tokens" not in body
    assert "temperature" not in body and body["seed"] == 7


def test_reasoning_effort_is_sent_only_when_set():
    transport = ScriptedTransport(reply(), reply())
    on, _ = make_client(transport, reasoning_effort="minimal")
    on.complete(MESSAGES, max_tokens=10, temperature=0)
    off, _ = make_client(transport)
    off.complete(MESSAGES, max_tokens=10, temperature=0)
    assert json.loads(transport.calls[0]["body"])["reasoning_effort"] == "minimal"
    assert "reasoning_effort" not in json.loads(transport.calls[1]["body"])


def test_hidden_thinking_tokens_count_as_output_tokens():
    payload = {
        "choices": [{"message": {"content": "pong"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 5, "total_tokens": 160},
    }
    client, _ = make_client(
        ScriptedTransport((200, {}, json.dumps(payload).encode())),
        price_in_per_m=1.0,
        price_out_per_m=2.0,
    )
    result = client.complete(MESSAGES, max_tokens=10, temperature=0)
    assert (result.prompt_tokens, result.completion_tokens) == (100, 60)
    assert result.cost_usd == pytest.approx(100 / 1e6 * 1.0 + 60 / 1e6 * 2.0)
    assert result.raw_usage["completion_tokens"] == 5  # the provider's own number stays visible


def test_missing_usage_falls_back_to_estimates_and_is_flagged():
    client, _ = make_client(ScriptedTransport(reply(text="x" * 70, usage=False)))
    result = client.complete(MESSAGES, max_tokens=10, temperature=0)
    assert result.usage_reported is False
    assert result.prompt_tokens > 0 and result.completion_tokens == 20


def test_content_parts_are_joined():
    payload = {"choices": [{"message": {"content": [{"text": "po"}, {"text": "ng"}]}}]}
    client, _ = make_client(ScriptedTransport((200, {}, json.dumps(payload).encode())))
    assert client.complete(MESSAGES, max_tokens=10, temperature=0).text == "pong"


def test_rate_limit_waits_for_retry_after_then_succeeds():
    transport = ScriptedTransport((429, {"retry-after": "2"}, b"slow down"), reply())
    client, sleeps = make_client(transport)
    result = client.complete(MESSAGES, max_tokens=10, temperature=0)
    assert sleeps == [2.0] and result.attempts == 2


def test_server_errors_back_off_exponentially():
    transport = ScriptedTransport((503, {}, b"busy"), (502, {}, b"bad gateway"), reply())
    client, sleeps = make_client(transport, backoff_s=1.0, max_retries=2)
    assert client.complete(MESSAGES, max_tokens=10, temperature=0).attempts == 3
    assert sleeps == [1.0, 2.0]


def test_retries_are_bounded_and_the_error_type_is_kept():
    transport = ScriptedTransport(*[(429, {}, b"no")] * 3)
    client, sleeps = make_client(transport, max_retries=2)
    with pytest.raises(LLMRateLimited):
        client.complete(MESSAGES, max_tokens=10, temperature=0)
    assert len(transport.calls) == 3 and len(sleeps) == 2


def test_client_errors_are_not_retried_and_never_leak_the_key():
    transport = ScriptedTransport((401, {}, b'{"error": "bad key"}'))
    client, sleeps = make_client(transport)
    with pytest.raises(LLMError) as info:
        client.complete(MESSAGES, max_tokens=10, temperature=0)
    assert info.value.status == 401 and info.value.retryable is False
    assert sleeps == [] and len(transport.calls) == 1
    assert "k-secret" not in str(info.value) and "k-secret" not in repr(client.config)


def test_timeouts_are_retried_then_reported_as_timeouts():
    transport = ScriptedTransport(TimeoutError(), TimeoutError())
    client, _ = make_client(transport, max_retries=1)
    with pytest.raises(LLMTimeout):
        client.complete(MESSAGES, max_tokens=10, temperature=0)
    assert len(transport.calls) == 2


def test_connection_errors_are_retryable_llm_errors():
    transport = ScriptedTransport(urllib.error.URLError("connection refused"), reply())
    client, sleeps = make_client(transport)
    assert client.complete(MESSAGES, max_tokens=10, temperature=0).attempts == 2
    assert sleeps == [1.0]


def test_malformed_success_body_is_a_bad_response():
    client, _ = make_client(ScriptedTransport((200, {}, b"<html>not json</html>")))
    with pytest.raises(LLMBadResponse):
        client.complete(MESSAGES, max_tokens=10, temperature=0)


def test_client_satisfies_the_llm_protocol():
    client, _ = make_client(ScriptedTransport())
    assert isinstance(client, LLMClient)


def test_local_client_health_check():
    config = local_config("llama3")
    assert config.timeout_s == 300.0 and config.max_retries == 0 and config.api_key == ""
    assert LocalClient(config, transport=ScriptedTransport((200, {}, b"{}"))).is_up() is True
    assert LocalClient(config, transport=ScriptedTransport(OSError("down"))).is_up() is False
    assert LocalClient(config, transport=ScriptedTransport((503, {}, b""))).is_up() is False


class _Handler(BaseHTTPRequestHandler):
    seen = []

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length))
        _Handler.seen.append((self.path, self.headers.get("Authorization"), body))
        if self.headers.get("Authorization") != "Bearer good-key":
            self.send_response(401)
            self.end_headers()
            self.wfile.write(b'{"error": "unauthorized"}')
            return
        payload = json.dumps(
            {
                "model": "served-model",
                "choices": [{"message": {"content": "pong"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 2},
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


@pytest.fixture
def local_server():
    _Handler.seen = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    server.shutdown()
    server.server_close()


def test_real_http_round_trip_with_the_stdlib_transport(local_server):
    config = HostedConfig(base_url=local_server, model="m", api_key="good-key", timeout_s=5)
    result = OpenAICompatClient(config).complete(MESSAGES, max_tokens=5, temperature=0)
    assert result.text == "pong" and result.model_id == "served-model"
    assert (result.prompt_tokens, result.completion_tokens) == (11, 2)
    path, auth, body = _Handler.seen[0]
    assert path == "/v1/chat/completions" and auth == "Bearer good-key" and body["model"] == "m"


def test_real_http_error_status_is_raised(local_server):
    config = HostedConfig(base_url=local_server, model="m", api_key="wrong", timeout_s=5)
    with pytest.raises(LLMError) as info:
        OpenAICompatClient(config).complete(MESSAGES, max_tokens=5, temperature=0)
    assert info.value.status == 401
