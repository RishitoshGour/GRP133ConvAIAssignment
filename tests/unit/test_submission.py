"""The submission ZIP: report.pdf plus the repository at a tag, built only when the checks pass."""

from __future__ import annotations

import os
import subprocess
import zipfile
from pathlib import Path

import pytest

from servicemate.__main__ import main
from servicemate.submission import PackageError, build_package, package_name

BITS_ID = "2025AA05064"
PDF = b"%PDF-1.4\n" + b"report text " * 400 + b"\n%%EOF\n"
FILES = {
    "README.md": "# ServiceMate\n",
    ".env.example": "SERVICEMATE_LLM_API_KEY=put-your-key-here\n",
    "requirements.txt": "pyyaml>=6\n",
    "requirements-dev.txt": "-r requirements.txt\n",
    "Makefile": "test:\n\techo ok\n",
    "src/servicemate/a.py": "VALUE = 1\n",
    "tests/cases/A.yaml": "id: A1\n",
    "prompts/system_v1.txt": "You are ServiceMate.\n",
    "configs/settings.yaml": "llm: {}\n",
    "docs/notes.md": "notes\n",
    "logs/final.jsonl": '{"type": "turn_end"}\n',
}


def git(repo: Path, *args: str) -> None:
    env = dict(
        os.environ,
        GIT_AUTHOR_NAME="Test",
        GIT_AUTHOR_EMAIL="test@example.org",
        GIT_COMMITTER_NAME="Test",
        GIT_COMMITTER_EMAIL="test@example.org",
        GIT_AUTHOR_DATE="2026-12-10T10:00:00+00:00",
        GIT_COMMITTER_DATE="2026-12-10T10:00:00+00:00",
    )
    subprocess.run(["git", *args], cwd=repo, env=env, check=True, capture_output=True)


def write_files(repo: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def make_repo(tmp_path: Path, files: dict[str, str] | None = None, tag: bool = True) -> Path:
    repo = tmp_path / "Course_Repo"
    repo.mkdir()
    git(repo, "init", "-q")
    write_files(repo, FILES if files is None else files)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "first")
    if tag:
        git(repo, "tag", "-a", "assignment-1", "-m", "final")
    return repo


@pytest.fixture
def report(tmp_path: Path) -> Path:
    path = tmp_path / "report.pdf"
    path.write_bytes(PDF)
    return path


def names(path: Path) -> list[str]:
    with zipfile.ZipFile(path) as archive:
        return archive.namelist()


def test_package_name_follows_the_assignment() -> None:
    assert package_name(BITS_ID) == "2025AA05064_V26_MP1.zip"


def test_zip_holds_the_report_and_the_repository_at_the_tag(tmp_path: Path, report: Path) -> None:
    repo = make_repo(tmp_path)
    result = build_package(repo, report, BITS_ID, out_dir=tmp_path / "out")
    assert result.path == tmp_path / "out" / "2025AA05064_V26_MP1.zip"
    assert result.files == len(FILES) and result.warnings == []
    assert names(result.path)[0] == "report.pdf"
    assert sorted(names(result.path)[1:]) == sorted(f"Course_Repo/{n}" for n in FILES)
    with zipfile.ZipFile(result.path) as archive:
        assert archive.read("report.pdf") == PDF
        assert archive.read("Course_Repo/README.md") == b"# ServiceMate\n"


def test_the_copy_comes_from_the_tag_not_from_the_working_tree(
    tmp_path: Path, report: Path
) -> None:
    repo = make_repo(tmp_path)
    (repo / "README.md").write_text("changed after the tag\n", encoding="utf-8")
    (repo / "notes_after_tag.txt").write_text("new file\n", encoding="utf-8")
    result = build_package(repo, report, BITS_ID, out_dir=tmp_path / "out")
    with zipfile.ZipFile(result.path) as archive:
        assert archive.read("Course_Repo/README.md") == b"# ServiceMate\n"
    assert "Course_Repo/notes_after_tag.txt" not in names(result.path)
    assert any("uncommitted changes" in w for w in result.warnings)


def test_a_commit_after_the_tag_is_a_warning(tmp_path: Path, report: Path) -> None:
    repo = make_repo(tmp_path)
    write_files(repo, {"docs/later.md": "later\n"})
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "second")
    result = build_package(repo, report, BITS_ID, out_dir=tmp_path / "out")
    assert any("1 commit(s) ahead" in w for w in result.warnings)
    assert "Course_Repo/docs/later.md" not in names(result.path)


def test_the_same_tag_and_report_give_the_same_bytes(tmp_path: Path, report: Path) -> None:
    repo = make_repo(tmp_path)
    first = build_package(repo, report, BITS_ID, out_dir=tmp_path / "one")
    second = build_package(repo, report, BITS_ID, out_dir=tmp_path / "two")
    assert first.sha256 == second.sha256
    assert first.path.read_bytes() == second.path.read_bytes()


def test_check_only_writes_nothing(tmp_path: Path, report: Path) -> None:
    repo = make_repo(tmp_path)
    result = build_package(repo, report, BITS_ID, out_dir=tmp_path / "out", check_only=True)
    assert result.path is None and not (tmp_path / "out").exists()


def test_a_missing_tag_stops_the_build(tmp_path: Path, report: Path) -> None:
    repo = make_repo(tmp_path, tag=False)
    with pytest.raises(PackageError) as caught:
        build_package(repo, report, BITS_ID, out_dir=tmp_path / "out")
    assert "assignment-1 does not exist" in str(caught.value)
    assert not (tmp_path / "out").exists()


def test_a_report_that_is_not_a_pdf_stops_the_build(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    fake = tmp_path / "report.pdf"
    fake.write_text("this is text, not a pdf " * 200, encoding="utf-8")
    with pytest.raises(PackageError) as caught:
        build_package(repo, fake, BITS_ID, out_dir=tmp_path / "out")
    assert "is not a PDF" in str(caught.value)
    with pytest.raises(PackageError) as caught:
        build_package(repo, tmp_path / "nope.pdf", BITS_ID, out_dir=tmp_path / "out")
    assert "does not exist" in str(caught.value)


def test_a_bad_bits_id_is_refused(tmp_path: Path, report: Path) -> None:
    repo = make_repo(tmp_path)
    with pytest.raises(PackageError) as caught:
        build_package(repo, report, "2025 AA", out_dir=tmp_path / "out")
    assert "BITS ID" in str(caught.value)


def test_missing_files_of_the_package_are_listed(tmp_path: Path, report: Path) -> None:
    files = {k: v for k, v in FILES.items() if k not in (".env.example", "logs/final.jsonl")}
    repo = make_repo(tmp_path, files)
    with pytest.raises(PackageError) as caught:
        build_package(repo, report, BITS_ID, out_dir=tmp_path / "out")
    text = str(caught.value)
    assert "no .env.example" in text and "no log" in text


def test_an_env_file_in_the_tag_stops_the_build(tmp_path: Path, report: Path) -> None:
    repo = make_repo(tmp_path, {**FILES, ".env": "SERVICEMATE_LLM_API_KEY=x\n"})
    with pytest.raises(PackageError) as caught:
        build_package(repo, report, BITS_ID, out_dir=tmp_path / "out")
    assert ".env is in the tag" in str(caught.value)


def test_a_key_shaped_text_stops_the_build_and_is_never_printed(
    tmp_path: Path, report: Path
) -> None:
    key = "AIza" + "x" * 35
    repo = make_repo(tmp_path, {**FILES, "docs/notes.md": f"my key is {key}\n"})
    with pytest.raises(PackageError) as caught:
        build_package(repo, report, BITS_ID, out_dir=tmp_path / "out")
    assert "docs/notes.md looks like it holds a Google API key" in str(caught.value)
    assert key not in str(caught.value)


def test_short_fake_keys_of_the_tests_do_not_block_the_build(tmp_path: Path, report: Path) -> None:
    files = {**FILES, "tests/unit/test_x.py": 'SECRET = "sk-test-secret-1234567890"\n'}
    repo = make_repo(tmp_path, files)
    assert build_package(repo, report, BITS_ID, out_dir=tmp_path / "out").path is not None
    long_key = "sk-" + "a1B2" * 12
    (tmp_path / "second").mkdir()
    repo2 = make_repo(tmp_path / "second", {**FILES, "docs/notes.md": f"{long_key}\n"})
    with pytest.raises(PackageError) as caught:
        build_package(repo2, report, BITS_ID, out_dir=tmp_path / "out2")
    assert "API key (sk-)" in str(caught.value) and long_key not in str(caught.value)


def test_command_line_builds_and_reports_failures(
    tmp_path: Path, report: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = make_repo(tmp_path)
    out = tmp_path / "out"
    base = ["package", "--repo", str(repo), "--report", str(report), "--out", str(out)]
    assert main([*base, "--bits-id", BITS_ID]) == 0
    printed = capsys.readouterr().out
    assert "Written:" in printed and "2025AA05064_V26_MP1.zip" in printed and "sha256:" in printed
    assert (out / "2025AA05064_V26_MP1.zip").is_file()
    assert main([*base, "--bits-id", BITS_ID, "--tag", "no-such-tag"]) == 1
    assert "no-such-tag does not exist" in capsys.readouterr().err
