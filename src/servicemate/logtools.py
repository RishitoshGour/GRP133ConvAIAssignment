"""Command line helpers for logs: `log check` and `manifest write|verify`, and the run header and footer events."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from servicemate.config import Settings
from servicemate.observability.jsonl import JsonlLogger
from servicemate.observability.manifest import (
    config_hash,
    git_info,
    verify_manifest,
    write_manifest,
)
from servicemate.observability.schema import check_log


def run_log_check(path: str) -> int:
    """Validate a finished log; print a short report; exit code 0 when it is clean."""
    result = check_log(path)
    print(f"{result.path}: {result.records} records")
    for problem in result.problems[:20]:
        print(f"  schema: {problem}")
    for problem in result.personal[:20]:
        print(f"  personal detail: {problem}")
    extra = len(result.problems) + len(result.personal) - 40
    if extra > 0:
        print(f"  ... and {extra} more")
    print("OK" if result.ok else "NOT OK")
    return 0 if result.ok else 1


def run_manifest(
    action: str,
    paths: Sequence[str],
    out_dir: str,
    settings: Settings | None = None,
    extra_files: Sequence[str] = (),
) -> int:
    if action == "write":
        sums, manifest = write_manifest(
            list(paths), out_dir, settings=settings, extra_files=list(extra_files)
        )
        print(f"wrote {sums} and {manifest}")
        return 0
    problems: list[str] = []
    for target in paths:
        found = verify_manifest(target)
        problems += [f"{target}: {p}" for p in found]
        print(f"{target}: {'OK' if not found else 'CHANGED'}")
    for problem in problems:
        print(f"  {problem}", file=sys.stderr)
    return 0 if not problems else 1


def start_run(logger: JsonlLogger, settings: Settings, batch: str, **fields: Any) -> None:
    """The first record of a run: what was run, with which settings and code version."""
    info = git_info(Path.cwd())
    logger.set_meta(batch=batch, git_commit=info["git_commit"], config_hash=config_hash(settings))
    logger.event(
        "run_start",
        git_dirty=info["git_dirty"],
        prompt=settings.prompt.persona_file or "builtin-v1",
        fewshot=settings.prompt.fewshot,
        agent=settings.agent.kind,
        temperature=settings.agent.temperature,
        free_text=logger.free_text,
        salt_source=logger.salt_source,
        **fields,
    )


def end_run(logger: JsonlLogger, **fields: Any) -> None:
    logger.event("run_end", **fields)
