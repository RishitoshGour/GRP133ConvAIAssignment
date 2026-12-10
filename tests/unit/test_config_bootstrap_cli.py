from pathlib import Path

import pytest

from servicemate.__main__ import main
from servicemate.app.bootstrap import (
    MissingComponent,
    build_app,
    build_dev_app,
    build_offline_app,
)
from servicemate.config import ConfigError, load_env_file, load_settings, make_llm_client
from servicemate.demo import run_demo
from servicemate.llm.hosted import OpenAICompatClient
from servicemate.llm.local import DEFAULT_LOCAL_BASE_URL, LocalClient
from servicemate.observability.logger import ListLogger
from servicemate.testing.fakes import (
    FakeLLM,
    FakeToolRegistry,
    InMemoryMemoryStore,
    InMemoryStateStore,
)

REPO = Path(__file__).resolve().parents[2]
SETTINGS_FILE = REPO / "configs" / "settings.yaml"
LLM_ENV = {
    "SERVICEMATE_LLM_BASE_URL": "https://llm.example.test/v1",
    "SERVICEMATE_LLM_MODEL": "model-x",
    "SERVICEMATE_LLM_API_KEY": "secret-key",
}


def write(tmp_path, text):
    path = tmp_path / "settings.yaml"
    path.write_text(text, encoding="utf-8")
    return path


# -- settings ------------------------------------------------------------------
def test_the_shipped_yaml_documents_the_defaults():
    shipped, defaults = load_settings(SETTINGS_FILE), load_settings()
    assert (
        shipped.llm.price_in_per_m > 0 and shipped.llm.price_out_per_m > 0
    )  # set for the chosen model
    shipped.llm.price_in_per_m, shipped.llm.price_out_per_m = (
        defaults.llm.price_in_per_m,
        defaults.llm.price_out_per_m,
    )
    assert shipped == defaults


def test_the_budget_adds_up_to_the_three_thousand_token_limit():
    budget = load_settings().budget
    assert budget.context_total == 3000 and budget.reply_reserve == 400
    assert (budget.prompt_max, budget.prompt_target) == (2600, 2500)


def test_a_yaml_file_overrides_only_the_keys_it_names(tmp_path):
    settings = load_settings(write(tmp_path, "agent:\n  max_steps: 4\n  kind: baseline\n"))
    assert settings.agent.max_steps == 4 and settings.agent.kind == "baseline"
    assert settings.agent.max_tokens == 300 and settings.budget.context_total == 3000


@pytest.mark.parametrize(
    "text,message",
    [
        ("llm:\n  timout_s: 5\n", "unknown setting llm.timout_s"),
        ("agnt:\n  kind: react\n", "unknown setting agnt"),
        ("llm: 3\n", "must be a mapping"),
        ("- a\n- b\n", "mapping at the top level"),
        ("a: [\n", "not valid YAML"),
    ],
)
def test_bad_settings_are_rejected_with_a_clear_message(tmp_path, text, message):
    with pytest.raises(ConfigError, match=message):
        load_settings(write(tmp_path, text))


def test_a_missing_settings_file_is_a_config_error(tmp_path):
    with pytest.raises(ConfigError, match="cannot read the settings file"):
        load_settings(tmp_path / "nope.yaml")


# -- model clients -------------------------------------------------------------
def test_an_env_file_fills_missing_variables_and_never_overrides_set_ones(tmp_path):
    path = tmp_path / ".env"
    path.write_text(
        "# comment\n\nA=1\nexport B = two \nC='quoted value'\nD=\"double\"\nnot a line\nE=\nbad-name=x\n",
        encoding="utf-8",
    )
    environ = {"A": "already"}
    names = load_env_file(path, environ)
    assert names == ["B", "C", "D", "E"]  # names only, never values
    assert environ == {"A": "already", "B": "two", "C": "quoted value", "D": "double", "E": ""}


def test_a_missing_env_file_is_ignored(tmp_path):
    environ = {}
    assert load_env_file(tmp_path / "absent.env", environ) == [] and environ == {}


def test_the_hosted_client_reads_its_values_from_the_named_variables():
    client = make_llm_client(load_settings(), LLM_ENV)
    assert type(client) is OpenAICompatClient
    assert client.config.base_url == "https://llm.example.test/v1"
    assert client.config.model == "model-x" and client.config.api_key == "secret-key"
    assert "secret-key" not in repr(client.config)


def test_reasoning_effort_comes_from_the_settings_and_is_off_by_default():
    assert make_llm_client(load_settings(), LLM_ENV).config.reasoning_effort == ""
    settings = load_settings()
    settings.llm.reasoning_effort = "minimal"
    assert make_llm_client(settings, LLM_ENV).config.reasoning_effort == "minimal"


def test_a_missing_variable_is_named_in_the_error():
    with pytest.raises(ConfigError, match="SERVICEMATE_LLM_MODEL"):
        make_llm_client(load_settings(), {"SERVICEMATE_LLM_BASE_URL": "https://x/v1"})


def test_the_local_provider_needs_only_a_model_name():
    settings = load_settings()
    settings.llm.provider = "local"
    client = make_llm_client(settings, {"SERVICEMATE_LOCAL_MODEL": "llama3"})
    assert isinstance(client, LocalClient)
    assert client.config.base_url == DEFAULT_LOCAL_BASE_URL and client.config.model == "llama3"
    other = make_llm_client(
        settings,
        {"SERVICEMATE_LOCAL_MODEL": "llama3", "SERVICEMATE_LOCAL_BASE_URL": "http://gpu:8080/v1"},
    )
    assert other.config.base_url == "http://gpu:8080/v1"


def test_an_unknown_provider_is_rejected():
    settings = load_settings()
    settings.llm.provider = "carrier-pigeon"
    with pytest.raises(ConfigError, match="unknown llm.provider"):
        make_llm_client(settings, LLM_ENV)


# -- wiring --------------------------------------------------------------------
def test_build_app_names_the_missing_components_and_their_owners():
    with pytest.raises(MissingComponent) as caught:
        build_app(load_settings(), session_date="2026-12-07")
    text = str(caught.value)
    for part in ("tools", "state_store", "memory", "logger", "M2", "M3", "M4"):
        assert part in text


def test_build_app_wires_the_real_pieces_around_supplied_components():
    app = build_app(
        load_settings(),
        session_date="2026-12-07",
        tools=FakeToolRegistry(),
        state_store=InMemoryStateStore(),
        memory=InMemoryMemoryStore(),
        logger=ListLogger(),
        llm=FakeLLM(),
        run_id="r1",
    )
    assert app.clock.now().date().isoformat() == "2026-12-07"
    reply = app.manager.handle_turn("C-101", "S1", "What are your opening hours?")
    assert "Mon-Sat" in reply.reply and reply.llm_calls == 0
    assert app.logger.events[0]["run_id"] == "r1"


def test_the_dev_app_uses_the_real_client_but_a_greeting_needs_no_network():
    app = build_dev_app(load_settings(), session_date="2026-12-07", env=LLM_ENV)
    assert isinstance(app.llm, OpenAICompatClient)
    assert app.manager.handle_turn("C-101", "S1", "hello").reply.startswith("Hello")


def test_the_offline_app_needs_nothing_and_exposes_its_parts():
    app = build_offline_app()
    assert isinstance(app.llm, FakeLLM) and isinstance(app.logger, ListLogger)
    assert app.settings.agent.kind == "react" and app.run_id == "offline"


# -- demo and command line --------------------------------------------------------
def test_the_offline_demo_books_exactly_one_visit_within_the_token_limit():
    lines = []
    assert run_demo(lines.append) == 0
    text = "\n".join(lines)
    assert "Done. Your booking is confirmed" in text
    assert "Bookings in the fake database: 1." in text and "of 3000 tokens" in text


def test_the_command_line_demo_returns_zero(capsys):
    assert main(["demo"]) == 0
    assert "ServiceMate demo" in capsys.readouterr().out


def test_the_command_line_needs_a_command(capsys):
    assert main([]) == 2
    assert "usage" in capsys.readouterr().err


def chat_args(*extra):
    return [
        "chat",
        "--customer",
        "C-101",
        "--session-date",
        "2026-12-07",
        "--config",
        str(SETTINGS_FILE),
        "--env-file",
        "/no/such/file.env",
        *extra,
    ]


def test_plain_chat_uses_the_real_stores_and_writes_a_dev_log(monkeypatch, capsys, tmp_path):
    for name, value in LLM_ENV.items():
        monkeypatch.setenv(name, value)
    monkeypatch.chdir(tmp_path)
    lines = iter(["What are your opening hours?", "/quit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(lines))
    assert main(chat_args("--agent", "baseline")) == 0
    assert "Log written to logs/dev/chat_" in capsys.readouterr().out
    assert (tmp_path / "data" / "grooming.db").exists() and (
        tmp_path / "data" / "state.db"
    ).exists()
    assert len(list((tmp_path / "logs" / "dev").glob("chat_*.jsonl"))) == 1


def test_chat_with_a_bad_config_path_fails_cleanly(capsys):
    assert (
        main(
            [
                "chat",
                "--customer",
                "C-101",
                "--session-date",
                "2026-12-07",
                "--config",
                "/no/such.yaml",
            ]
        )
        == 2
    )
    assert "cannot read the settings file" in capsys.readouterr().err


def test_chat_with_fake_backend_runs_a_session(monkeypatch, capsys):
    for name, value in LLM_ENV.items():
        monkeypatch.setenv(name, value)
    lines = iter(["hello", "What are your opening hours?", "/quit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(lines))
    assert main(chat_args("--fake-backend", "--agent", "baseline")) == 0
    out = capsys.readouterr().out
    assert "ServiceMate (baseline agent)" in out and "ServiceMate: Hello!" in out
    assert "Mon-Sat 09:00-17:00" in out and "Model calls: 0" in out


def test_chat_with_fake_backend_needs_the_model_variables(monkeypatch, capsys):
    for name in LLM_ENV:
        monkeypatch.delenv(name, raising=False)
    assert main(chat_args("--fake-backend")) == 2
    assert "SERVICEMATE_LLM_BASE_URL" in capsys.readouterr().err
