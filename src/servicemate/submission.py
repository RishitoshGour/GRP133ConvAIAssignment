"""The submission package: one ZIP with report.pdf and a copy of the repository at a tag.

The assignment asks for `<BITS_ID>_V<variant>_MP1.zip` (the BITS ID of the member who uploads it) that holds the
PDF report and a copy of the repository at the `assignment-1` tag. The copy is taken from the tag, never from the
working tree, so a file that was changed or added after the tag cannot slip in; the ZIP of the same tag and the
same report is byte for byte the same (the file dates are the commit date).

Before anything is written the build checks that the BITS ID has the right shape, that the report is a PDF, that
the tag exists, that the tag holds the files the assignment names (README.md, .env.example, requirements, the
test cases, prompts, configs, docs and at least one log), that no `.env` file is in it and that nothing in it
looks like a key or a token. A failed check stops the build. A warning (HEAD is ahead of the tag, tracked files
with uncommitted changes) does not: it says what the ZIP does NOT contain.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import re
import subprocess
import sys
import tarfile
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_TAG = "assignment-1"
DEFAULT_VARIANT = "V26"
REQUIRED_FILES = (
    "README.md",
    ".env.example",
    "requirements.txt",
    "requirements-dev.txt",
    "Makefile",
)
REQUIRED_DIRS = ("src/", "tests/cases/", "prompts/", "configs/", "docs/")
SECRET_PATTERNS: dict[str, re.Pattern[bytes]] = {
    "Google API key": re.compile(rb"AIza[0-9A-Za-z_\-]{35}"),
    "Google AI Studio key": re.compile(rb"\bAQ\.[0-9A-Za-z_\-]{30,}"),
    "API key (sk-)": re.compile(rb"\bsk-(?:proj-|svcacct-|admin-)?[0-9A-Za-z_\-]{40,}"),
    "GitHub token": re.compile(
        rb"\b(?:ghp|gho|ghu|ghs|ghr)_[0-9A-Za-z]{30,}|github_pat_[0-9A-Za-z_]{30,}"
    ),
    "private key": re.compile(rb"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
}
MAX_SCAN_BYTES = 5_000_000
ZIP_WARN_BYTES = 25_000_000
MAX_SECRET_FINDINGS = 10


class PackageError(Exception):
    """One or more checks failed; `problems` lists all of them."""

    def __init__(self, problems: Sequence[str]) -> None:
        super().__init__("; ".join(problems))
        self.problems = list(problems)


@dataclass
class PackageResult:
    path: Path | None  # None for check_only
    size: int
    sha256: str
    files: int
    tag: str
    commit: str
    warnings: list[str] = field(default_factory=list)


def package_name(bits_id: str, variant: str = DEFAULT_VARIANT) -> str:
    return f"{bits_id}_{variant}_MP1.zip"


def _git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, check=check, timeout=120)


def _text(done: subprocess.CompletedProcess[bytes]) -> str:
    return done.stdout.decode("utf-8", "replace").strip()


def _tag_files(top: Path, tag: str) -> list[tuple[str, int, bytes]]:
    """(path, mode, content) of every regular file of the tag, sorted by path."""
    data = _git(top, "archive", "--format=tar", f"refs/tags/{tag}").stdout
    items: list[tuple[str, int, bytes]] = []
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tar:
        for member in tar:
            if not member.isfile():
                continue
            handle = tar.extractfile(member)
            items.append((member.name, member.mode, handle.read() if handle else b""))
    return sorted(items)


def _file_problems(files: list[tuple[str, int, bytes]]) -> list[str]:
    names = [name for name, _mode, _data in files]
    problems: list[str] = []
    for required in REQUIRED_FILES:
        if required not in names:
            problems.append(f"the tag has no {required}")
    for prefix in REQUIRED_DIRS:
        if not any(name.startswith(prefix) for name in names):
            problems.append(f"the tag has no {prefix}")
    if not any(name.startswith("logs/") and name.endswith(".jsonl") for name in names):
        problems.append(
            "the tag has no log (logs/*.jsonl): the unedited log of the final run belongs in it"
        )
    for name in names:
        base = name.rsplit("/", 1)[-1]
        if base.startswith(".env") and base != ".env.example":
            problems.append(f"{name} is in the tag: an .env file holds keys")
    findings = 0
    for name, _mode, data in files:
        if len(data) > MAX_SCAN_BYTES:
            continue
        for kind, pattern in SECRET_PATTERNS.items():
            if pattern.search(data):
                findings += 1
                if findings <= MAX_SECRET_FINDINGS:
                    problems.append(
                        f"{name} looks like it holds a {kind} (the text is not shown here)"
                    )
    if findings > MAX_SECRET_FINDINGS:
        problems.append(
            f"{findings - MAX_SECRET_FINDINGS} more files look like they hold a key or token"
        )
    return problems


def build_package(
    repo: str | Path,
    report: str | Path,
    bits_id: str,
    *,
    tag: str = DEFAULT_TAG,
    variant: str = DEFAULT_VARIANT,
    out_dir: str | Path = "dist",
    check_only: bool = False,
) -> PackageResult:
    """Check, then write `<out_dir>/<bits_id>_<variant>_MP1.zip`; raises PackageError when a check fails."""
    problems: list[str] = []
    warnings: list[str] = []
    if not re.fullmatch(r"[A-Za-z0-9]{5,20}", bits_id):
        problems.append(
            f"the BITS ID {bits_id!r} must be 5 to 20 letters and digits, for example 2025AA05064"
        )
    if not re.fullmatch(r"V\d{1,3}", variant):
        problems.append(f"the variant {variant!r} must look like V26")
    report_path = Path(report)
    pdf = b""
    if not report_path.is_file():
        problems.append(f"the report {report_path} does not exist")
    else:
        pdf = report_path.read_bytes()
        if not pdf.startswith(b"%PDF-"):
            problems.append(f"{report_path} is not a PDF file")
        elif len(pdf) < 2000:
            problems.append(f"{report_path} is smaller than 2 KB: is it the real report?")
    try:
        top = Path(_text(_git(Path(repo), "rev-parse", "--show-toplevel")))
        found = _git(
            top, "rev-parse", "--verify", "--quiet", f"refs/tags/{tag}^{{commit}}", check=False
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        raise PackageError(
            [f"{repo} is not a git repository, or git is not installed", *problems]
        ) from None
    if found.returncode != 0:
        raise PackageError(
            [
                f"the tag {tag} does not exist: create it with git tag -a {tag} -m ... and push it",
                *problems,
            ]
        )
    commit = _text(found)
    files = _tag_files(top, tag)
    problems.extend(_file_problems(files))
    if problems:
        raise PackageError(problems)

    ahead = int(_text(_git(top, "rev-list", "--count", f"{commit}..HEAD", check=False)) or 0)
    if ahead:
        warnings.append(
            f"HEAD is {ahead} commit(s) ahead of {tag}: the ZIP holds the tag, not HEAD"
        )
    if _text(_git(top, "status", "--porcelain", "--untracked-files=no", check=False)):
        warnings.append("tracked files have uncommitted changes: they are not in the ZIP")

    stamp = datetime.fromtimestamp(
        int(_text(_git(top, "show", "-s", "--format=%ct", commit))), tz=timezone.utc
    )
    date_time = (
        max(stamp.year, 1980),
        stamp.month,
        stamp.day,
        stamp.hour,
        stamp.minute,
        stamp.second & ~1,
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:

        def add(arcname: str, data: bytes, mode: int) -> None:
            info = zipfile.ZipInfo(arcname, date_time)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = (0o100000 | (mode & 0o777)) << 16
            archive.writestr(info, data)

        add("report.pdf", pdf, 0o644)
        for name, mode, data in files:
            add(f"{top.name}/{name}", data, mode)
    payload = buffer.getvalue()
    if len(payload) > ZIP_WARN_BYTES:
        warnings.append(
            f"the ZIP is {len(payload) / 1e6:.1f} MB; the size limit of the LMS is not known"
        )
    digest = hashlib.sha256(payload).hexdigest()
    if check_only:
        return PackageResult(None, len(payload), digest, len(files), tag, commit, warnings)
    target = Path(out_dir) / package_name(bits_id, variant)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)
    with zipfile.ZipFile(target) as written:
        if written.testzip() is not None or written.read("report.pdf") != pdf:
            raise PackageError([f"{target} was written but does not read back correctly"])
    return PackageResult(target, len(payload), digest, len(files), tag, commit, warnings)


def run_package(args: argparse.Namespace) -> int:
    """Command `servicemate package`: 0 = built (or checked), 1 = a check failed."""
    try:
        result = build_package(
            args.repo,
            args.report,
            args.bits_id,
            tag=args.tag,
            variant=args.variant,
            out_dir=args.out,
            check_only=args.check_only,
        )
    except PackageError as exc:
        print("servicemate: the package was not built:", file=sys.stderr)
        for problem in exc.problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1
    print(f"Tag: {result.tag} ({result.commit[:12]})")
    print(f"Contents: report.pdf and the repository at the tag ({result.files} files)")
    if result.path is None:
        print(
            f"Checks passed; would write {package_name(args.bits_id, args.variant)} ({result.size} bytes)"
        )
    else:
        print(f"Written: {result.path} ({result.size} bytes)")
    print(f"sha256: {result.sha256}")
    for warning in result.warnings:
        print(f"warning: {warning}")
    return 0
