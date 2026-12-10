import json
import shutil
import subprocess

import pytest

from servicemate.config import Settings, load_settings
from servicemate.observability.jsonl import JsonlLogger
from servicemate.observability.manifest import (
    config_hash,
    git_info,
    log_summary,
    sha256_file,
    verify_manifest,
    write_manifest,
)


def make_log(tmp_path, name="run.jsonl", model="m-1", n=3):
    logger = JsonlLogger(tmp_path / name, salt="s", meta={"batch": "b1"})
    for i in range(n):
        logger.event("llm_call", model_id=model, purpose="react_step", step_id=i)
    logger.event("error", kind="x")
    logger.close()
    return tmp_path / name


def test_the_manifest_lists_every_log_in_sha256sum_format(tmp_path):
    log = make_log(tmp_path)
    sums, manifest = write_manifest([log], tmp_path / "out", settings=Settings())
    line = sums.read_text().strip()
    assert line == f"{sha256_file(log)}  ../run.jsonl"  # relative to the manifest folder
    assert len(sha256_file(log)) == 64
    data = json.loads(manifest.read_text())
    entry = data["logs"]["../run.jsonl"]
    assert entry["sha256"] == sha256_file(log) and entry["records"] == 4
    assert entry["events"] == {"llm_call": 3, "error": 1}
    assert entry["models"] == {"m-1": 3} and entry["batches"] == ["b1"]
    assert data["python"] and data["packages"].get("pyyaml")
    assert len(data["config_hash"]) == 12 and "git_commit" in data and "platform" in data


def test_a_changed_or_missing_log_is_detected(tmp_path):
    log = make_log(tmp_path)
    sums, _ = write_manifest([log], tmp_path / "out")
    assert verify_manifest(sums) == []
    with open(log, "a") as handle:
        handle.write("{}\n")
    assert verify_manifest(sums) == ["../run.jsonl: sha256 differs, the file was changed"]
    log.unlink()
    assert verify_manifest(sums) == ["../run.jsonl: file is missing"]
    sums.write_text("garbage\n")
    assert "not '<sha256>  <file>'" in verify_manifest(sums)[0]


def test_the_manifest_next_to_the_logs_uses_plain_names(tmp_path):
    log = make_log(tmp_path)
    sums, _ = write_manifest([log], tmp_path)
    assert sums.read_text().strip().endswith("  run.jsonl")
    assert verify_manifest(sums) == []


def test_the_config_hash_follows_the_settings():
    a, b = load_settings(), load_settings()
    assert config_hash(a) == config_hash(b)
    b.agent.temperature = 0.5
    assert config_hash(a) != config_hash(b)


def test_no_secret_value_enters_the_manifest(tmp_path, monkeypatch):
    monkeypatch.setenv("SERVICEMATE_LLM_API_KEY", "sk-very-secret-value")
    log = make_log(tmp_path)
    _, manifest = write_manifest([log], tmp_path / "out", settings=load_settings())
    text = manifest.read_text()
    assert "sk-very-secret-value" not in text
    assert "SERVICEMATE_LLM_API_KEY" in text  # only the name of the variable


def test_extra_files_and_notes_are_recorded_with_their_hashes(tmp_path):
    log = make_log(tmp_path)
    prompt = tmp_path / "system_v2.txt"
    prompt.write_text("rules")
    _, manifest = write_manifest(
        [log],
        tmp_path / "out",
        extra_files=[prompt, tmp_path / "missing.txt"],
        notes={"suite": "dev"},
    )
    data = json.loads(manifest.read_text())
    assert data["files"] == {str(prompt): sha256_file(prompt)}  # a missing file is skipped
    assert data["notes"] == {"suite": "dev"}


def test_git_info_outside_a_repository_says_unknown(tmp_path):
    info = git_info(tmp_path)
    assert info["git_commit"] == "unknown" or len(info["git_commit"]) == 12
    assert set(info) == {"git_commit", "git_dirty"}


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_git_info_counts_changes_to_tracked_files_but_not_the_log_of_the_run(tmp_path):
    def git(*args):
        who = ["-c", "user.name=Test", "-c", "user.email=test@example.test"]
        subprocess.run(["git", *who, *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "code.py").write_text("one\n")
    git("add", "code.py")
    git("commit", "-q", "-m", "first")
    info = git_info(tmp_path)
    assert info["git_dirty"] is False and len(info["git_commit"]) == 12
    (tmp_path / "run.jsonl").write_text("{}\n")  # the log of the run is a new, untracked file
    assert git_info(tmp_path)["git_dirty"] is False
    (tmp_path / "code.py").write_text(
        "two\n"
    )  # a tracked file that is no longer what was committed
    assert git_info(tmp_path)["git_dirty"] is True


def test_log_summary_counts_events_models_and_batches(tmp_path):
    log = make_log(tmp_path, model="m-2", n=2)
    assert log_summary(log) == {
        "records": 3,
        "events": {"llm_call": 2, "error": 1},
        "models": {"m-2": 2},
        "batches": ["b1"],
    }
