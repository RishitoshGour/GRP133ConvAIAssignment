"""Run manifest and sha256 manifest of the logs: what makes a log "unedited" and a number traceable.

`MANIFEST.sha256` has one line per file in the format of `sha256sum` (so `sha256sum -c MANIFEST.sha256` works);
the file names are relative to the folder of the manifest.
`run_manifest.json` records what is needed to reproduce a run: the commit, the settings, the prompt and case
files with their hashes, the models that were called, the Python and package versions, and the size of every log.
Secrets never enter it: the settings only hold the names of environment variables.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import secrets
import subprocess
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

from servicemate.config import Settings
from servicemate.observability.jsonl import read_records


def new_batch_id(prefix: str = "run") -> str:
    """A name for one run, for example run_20261211T093000_a3f9: sortable and unique enough."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    return f"{prefix}_{stamp}_{secrets.token_hex(2)}"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def config_hash(settings: Settings) -> str:
    """12 hex characters of the canonical JSON of the settings."""
    text = json.dumps(asdict(settings), sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def git_info(cwd: str | Path | None = None) -> dict[str, Any]:
    """The commit of the code and whether a tracked file has uncommitted changes.

    Untracked files do not count: the log of the run itself is one, and it would make every run dirty.
    """

    def run(*args: str) -> str | None:
        try:
            done = subprocess.run(
                ["git", *args], cwd=cwd, capture_output=True, text=True, timeout=10, check=True
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip()

    commit = run("rev-parse", "--short=12", "HEAD")
    status = run("status", "--porcelain", "--untracked-files=no")
    return {
        "git_commit": commit or "unknown",
        "git_dirty": bool(status) if status is not None else None,
    }


def package_versions(names: tuple[str, ...] = ("pyyaml", "tiktoken", "pytest")) -> dict[str, str]:
    found = {}
    for name in names:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return found


def file_hashes(paths: list[str | Path]) -> dict[str, str]:
    return {str(p): sha256_file(p) for p in sorted(map(Path, paths)) if p.is_file()}


def log_summary(path: str | Path) -> dict[str, Any]:
    records = read_records(path)
    models = Counter(r["model_id"] for r in records if r.get("event_type") == "llm_call")
    return {
        "records": len(records),
        "events": dict(Counter(r.get("event_type", "?") for r in records)),
        "models": dict(models),
        "batches": sorted({str(r["batch"]) for r in records if "batch" in r}),
    }


def write_manifest(
    log_paths: list[str | Path],
    out_dir: str | Path,
    *,
    settings: Settings | None = None,
    extra_files: Sequence[str | Path] = (),
    notes: dict[str, Any] | None = None,
    repo_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    """Write MANIFEST.sha256 and run_manifest.json into out_dir; return both paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    logs = [Path(p) for p in log_paths]
    names = {
        p: os.path.relpath(p, out).replace(os.sep, "/") for p in logs
    }  # relative to the manifest
    hashes = {names[p]: sha256_file(p) for p in logs}
    sums = out / "MANIFEST.sha256"
    sums.write_text(
        "".join(f"{h}  {name}\n" for name, h in sorted(hashes.items())), encoding="ascii"
    )
    manifest: dict[str, Any] = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **git_info(repo_dir),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": package_versions(),
        "logs": {
            names[p]: {"sha256": hashes[names[p]], "bytes": p.stat().st_size, **log_summary(p)}
            for p in logs
        },
        "files": file_hashes(list(extra_files)),
    }
    if settings is not None:
        manifest["config_hash"] = config_hash(settings)
        manifest["settings"] = asdict(settings)
    if notes:
        manifest["notes"] = notes
    target = out / "run_manifest.json"
    target.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n", encoding="ascii"
    )
    return sums, target


def verify_manifest(sums_path: str | Path) -> list[str]:
    """Recompute the hashes listed in a MANIFEST.sha256 (files are looked up next to it)."""
    base = Path(sums_path).parent
    problems = []
    for number, line in enumerate(Path(sums_path).read_text(encoding="ascii").splitlines(), 1):
        if not line.strip():
            continue
        try:
            expected, name = line.split("  ", 1)
        except ValueError:
            problems.append(f"line {number}: not '<sha256>  <file>'")
            continue
        target = base / name
        if not target.is_file():
            problems.append(f"{name}: file is missing")
        elif sha256_file(target) != expected:
            problems.append(f"{name}: sha256 differs, the file was changed")
    return problems
