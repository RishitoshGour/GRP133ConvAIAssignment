"""Local model servers (Ollama, llama.cpp server, vLLM) speak the same OpenAI-compatible protocol."""

from __future__ import annotations

from typing import Any

from servicemate.llm.hosted import HostedConfig, OpenAICompatClient

DEFAULT_LOCAL_BASE_URL = "http://127.0.0.1:11434/v1"  # Ollama; llama.cpp server uses :8080/v1


def local_config(
    model: str, base_url: str = DEFAULT_LOCAL_BASE_URL, **overrides: Any
) -> HostedConfig:
    """Defaults for a CPU/GPU model on the same machine: long timeout, no retries, no key."""
    values: dict[str, Any] = {"timeout_s": 300.0, "max_retries": 0, "json_mode": False}
    values.update(overrides)
    return HostedConfig(base_url=base_url, model=model, **values)


class LocalClient(OpenAICompatClient):
    def is_up(self, timeout_s: float = 3.0) -> bool:
        """True when GET <base_url>/models answers with a 2xx status."""
        url = self.config.base_url.rstrip("/") + "/models"
        try:
            status, _, _ = self._transport(
                "GET", url, {"Accept": "application/json"}, None, timeout_s
            )
        except Exception:
            return False
        return 200 <= status < 300
