"""Settings: configs/settings.yaml merged over defaults, with environment variables for secrets.

Secrets never live in the YAML file: it only names the environment variables that hold them.
Unknown keys are rejected so a typo cannot silently fall back to a default.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml

from servicemate.llm.client import LLMClient
from servicemate.llm.hosted import HostedConfig, OpenAICompatClient
from servicemate.llm.local import DEFAULT_LOCAL_BASE_URL, LocalClient, local_config
from servicemate.llm.tokens import TokenCounter


class ConfigError(ValueError):
    pass


@dataclass
class BudgetSettings:
    context_total: int = 3000
    reply_reserve: int = 400
    safety_margin: int = 100
    memory_tokens: int = 300
    packer: str = "priority"  # priority | window | summary_only (Task 4(e))

    @property
    def prompt_max(self) -> int:
        return self.context_total - self.reply_reserve

    @property
    def prompt_target(self) -> int:
        return self.prompt_max - self.safety_margin


@dataclass
class MemorySettings:
    short_term: str = "s1"  # s1 window | s2 rolling summary | s3 slots and last pair (Task 4(b))
    summariser: str = "llm"  # llm | extractive: how S2 writes the summary
    s2_recent_pairs: int = 2
    summary_every: int = 2  # S2 refreshes the summary every this many turns
    summary_tokens: int = 250
    top_k: int = 5  # facts retrieved at most
    ranking: str = "hybrid"  # hybrid | recency | embedding (Task 4(c))
    weight_relevance: float = 0.5
    weight_recency: float = 0.3
    weight_importance: float = 0.2
    recency_days: float = 30.0
    min_relevance: float = 0.0


@dataclass
class LLMSettings:
    provider: str = "hosted"  # hosted | local
    base_url_env: str = "SERVICEMATE_LLM_BASE_URL"
    api_key_env: str = "SERVICEMATE_LLM_API_KEY"
    model_env: str = "SERVICEMATE_LLM_MODEL"
    local_base_url_env: str = "SERVICEMATE_LOCAL_BASE_URL"
    local_model_env: str = "SERVICEMATE_LOCAL_MODEL"
    timeout_s: float = 60.0
    max_retries: int = 2
    backoff_s: float = 1.0
    json_mode: bool = False
    max_tokens_param: str = "max_tokens"
    send_temperature: bool = True
    reasoning_effort: str = ""
    seed: int | None = None
    price_in_per_m: float = 0.0
    price_out_per_m: float = 0.0
    tokenizer: str = "heuristic"


@dataclass
class AgentSettings:
    kind: str = "react"  # react | baseline
    max_steps: int = 6
    temperature: float = 0.0
    max_tokens: int = 300
    tool_retry_wait_s: float = 0.5
    recent_turn_pairs: int = 3


@dataclass
class ConfirmationSettings:
    expiry_minutes: int = 10
    read_back: bool = True


@dataclass
class SessionSettings:
    start_time: str = "09:00"


@dataclass
class OptimisationSettings:
    # refusals, hours, prices, own bookings and pets, small talk: answered by code, not by the agent
    fast_path: bool = True
    # the agent sees only the tools of the intent of the request
    tool_pruning: bool = True


@dataclass
class ChecksSettings:
    validators: bool = True  # check every model step (format, business rules) before it is used
    recovery_rungs: int = 4  # 1 repair | 2 re-ask | 3 plain-text rescue | 4 safe reply
    claim_verifier: bool = True  # replace a reply that claims a change no tool made
    max_reply_chars: int = 700


@dataclass
class PromptSettings:
    persona_file: str = ""  # "" = the built-in v1 text; prompts/system_v2.txt is the improved one
    fewshot_file: str = "prompts/fewshot.json"
    fewshot: int = 0  # how many few-shot examples go into the system prompt (0 = zero-shot)


@dataclass
class LogSettings:
    dir: str = "logs"
    free_text: str = "redacted"  # redacted: personal details removed | off: no free text at all
    salt_env: str = "SERVICEMATE_LOG_SALT"


@dataclass
class Settings:
    budget: BudgetSettings = field(default_factory=BudgetSettings)
    memory: MemorySettings = field(default_factory=MemorySettings)
    llm: LLMSettings = field(default_factory=LLMSettings)
    agent: AgentSettings = field(default_factory=AgentSettings)
    confirmation: ConfirmationSettings = field(default_factory=ConfirmationSettings)
    session: SessionSettings = field(default_factory=SessionSettings)
    optimisations: OptimisationSettings = field(default_factory=OptimisationSettings)
    checks: ChecksSettings = field(default_factory=ChecksSettings)
    prompt: PromptSettings = field(default_factory=PromptSettings)
    log: LogSettings = field(default_factory=LogSettings)


def _merge(target: Any, values: Mapping[str, Any], path: str) -> None:
    known = {f.name: f for f in fields(target)}
    for key, value in values.items():
        if key not in known:
            raise ConfigError(f"unknown setting {path}{key}")
        current = getattr(target, key)
        if is_dataclass(current):
            if not isinstance(value, Mapping):
                raise ConfigError(f"setting {path}{key} must be a mapping")
            _merge(current, value, f"{path}{key}.")
        else:
            setattr(target, key, value)


def merge_settings(settings: Settings, values: Mapping[str, Any]) -> Settings:
    """Apply a mapping of overrides (for example from a test case) to settings; unknown keys are errors."""
    _merge(settings, values, "")
    return settings


def load_settings(path: str | Path | None = None) -> Settings:
    """Defaults, overridden by the YAML file when given."""
    settings = Settings()
    if path is not None:
        try:
            data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        except OSError as exc:
            raise ConfigError(f"cannot read the settings file {path}: {exc.strerror}") from exc
        except yaml.YAMLError as exc:
            raise ConfigError(f"the settings file {path} is not valid YAML: {exc}") from exc
        if not isinstance(data, Mapping):
            raise ConfigError(f"{path} must contain a mapping at the top level")
        _merge(settings, data, "")
    return settings


def load_env_file(
    path: str | Path = ".env", environ: MutableMapping[str, str] | None = None
) -> list[str]:
    """Read KEY=VALUE lines from a .env file into the environment; variables already set win.

    Returns the names that were set (never the values). A missing file is not an error.
    """
    target = os.environ if environ is None else environ
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    names: list[str] = []
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        name, sep, value = line.partition("=")
        name, value = name.strip(), value.strip()
        if not sep or not name.replace("_", "").isalnum():
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if name not in target:
            target[name] = value
            names.append(name)
    return names


def make_llm_config(settings: Settings, env: Mapping[str, str] | None = None) -> HostedConfig:
    """Connection settings of the configured provider; the environment variable names come from the settings."""
    env = os.environ if env is None else env
    cfg = settings.llm

    def need(name: str) -> str:
        value = env.get(name, "")
        if not value:
            raise ConfigError(f"environment variable {name} is not set (see .env.example)")
        return value

    common: dict[str, Any] = {
        "timeout_s": cfg.timeout_s,
        "max_retries": cfg.max_retries,
        "backoff_s": cfg.backoff_s,
        "json_mode": cfg.json_mode,
        "max_tokens_param": cfg.max_tokens_param,
        "send_temperature": cfg.send_temperature,
        "reasoning_effort": cfg.reasoning_effort,
        "seed": cfg.seed,
        "price_in_per_m": cfg.price_in_per_m,
        "price_out_per_m": cfg.price_out_per_m,
    }
    if cfg.provider == "hosted":
        return HostedConfig(
            base_url=need(cfg.base_url_env),
            model=need(cfg.model_env),
            api_key=env.get(cfg.api_key_env, ""),
            **common,
        )
    if cfg.provider == "local":
        return local_config(
            need(cfg.local_model_env),
            env.get(cfg.local_base_url_env, DEFAULT_LOCAL_BASE_URL),
            **common,
        )
    raise ConfigError(f"unknown llm.provider '{cfg.provider}' (use hosted or local)")


def make_llm_client(
    settings: Settings,
    env: Mapping[str, str] | None = None,
    counter: TokenCounter | None = None,
) -> LLMClient:
    """Build the hosted or local client for the configured provider."""
    config = make_llm_config(settings, env)
    client_class = LocalClient if settings.llm.provider == "local" else OpenAICompatClient
    return client_class(config, counter=counter)
