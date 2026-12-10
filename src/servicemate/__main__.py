"""Command line: python -m servicemate demo | chat | models | cases | smoke | experiment | trace.

demo        runs the scripted offline demo (no network, no key).
chat        talks to the assistant in the terminal; --fake-backend uses the fake tools and in-memory stores
            with the real model (set the SERVICEMATE_LLM_* variables, see .env.example); --db FILE uses the
            real SQLite tools (the file is created and seeded when missing); --state-db FILE keeps the
            conversation state and the memory in SQLite between runs. Without any of the three flags it uses
            data/grooming.db and data/state.db and writes a log to logs/dev/ (--log FILE picks the file).
models      list | download <id> | verify <id>: the local model files of configs/models.yaml (resumable,
            sha256 checked).
cases       list | run: the test cases of tests/cases. run plays them with the scripted model replies
            (no network) or, with --live, with the real model; both against the real SQLite tools.
smoke       checks a real model endpoint: connection, token usage, the 3,000-token cap, the JSON steps and
            one booking through the agent. The output never contains the key.
experiment  compare: ReAct against the baseline (Task 3(c)); optimise: the optimisations off and on
            (Task 5(b)). Runs the real model against fake tools and prints the tables.
trace       prints the lifecycle of one request from a JSON-lines log (Task 1(d)).
package     builds <BITS_ID>_V26_MP1.zip: report.pdf and the repository at the assignment-1 tag, after checks.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from servicemate.app.bootstrap import build_dev_app
from servicemate.config import ConfigError, load_env_file, load_settings, make_llm_client
from servicemate.demo import run_demo
from servicemate.eval.cases import CATEGORIES, CaseError, load_cases
from servicemate.eval.effects import recovery_table, scripted_llm_for
from servicemate.eval.runner import format_report, run_cases
from servicemate.evalcli import (
    run_cost,
    run_probe_command,
    run_rating_make,
    run_rating_summary,
    run_report,
    run_trim,
)
from servicemate.experiments import EXPERIMENTS, run_experiment
from servicemate.llm.tokens import make_counter
from servicemate.logtools import end_run, run_log_check, run_manifest, start_run
from servicemate.models import (
    DEFAULT_CATALOG,
    HF_BASE,
    DownloadError,
    ModelCatalogError,
    run_models,
)
from servicemate.observability.jsonl import JsonlLogger, TeeLogger
from servicemate.observability.logger import ListLogger
from servicemate.observability.manifest import new_batch_id, write_manifest
from servicemate.smoke import run_smoke
from servicemate.submission import DEFAULT_TAG, DEFAULT_VARIANT, run_package
from servicemate.trace import lifecycle, pick_turn, read_jsonl, to_markdown

DEFAULT_CONFIG = "configs/settings.yaml"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="servicemate", description="ServiceMate grooming assistant"
    )
    commands = parser.add_subparsers(dest="command")

    demo = commands.add_parser("demo", help="scripted offline demo")
    demo.add_argument("--session-date", default="2026-12-07", help="simulated today, YYYY-MM-DD")

    chat = commands.add_parser("chat", help="talk to the assistant in the terminal")
    chat.add_argument("--customer", required=True, help="customer id, for example C-101")
    chat.add_argument("--session-id", default="cli-1")
    chat.add_argument("--session-date", required=True, help="simulated today, YYYY-MM-DD")
    chat.add_argument("--config", default=DEFAULT_CONFIG)
    chat.add_argument(
        "--env-file", default=".env", help="KEY=VALUE file; variables already set win"
    )
    chat.add_argument("--agent", choices=("react", "baseline"), help="overrides agent.kind")
    chat.add_argument(
        "--fake-backend",
        action="store_true",
        help="fake tools and in-memory stores with the real model",
    )
    chat.add_argument(
        "--db",
        help="SQLite file for the real tools (created and seeded when missing)",
    )
    chat.add_argument(
        "--state-db",
        help="SQLite file for the conversation state and the memory; they stay between runs",
    )
    chat.add_argument(
        "--log", help="write the audit log (JSON lines, personal details removed) here"
    )

    smoke = commands.add_parser("smoke", help="check a real model endpoint")
    smoke.add_argument("--config", default=DEFAULT_CONFIG)
    smoke.add_argument(
        "--env-file", default=".env", help="KEY=VALUE file; variables already set win"
    )
    smoke.add_argument("--session-date", default="2026-12-07", help="simulated today, YYYY-MM-DD")
    smoke.add_argument("--repeats", type=int, default=2, help="runs of the repeatability check")

    experiment = commands.add_parser(
        "experiment",
        help="compare | optimise | verify | prompts | generation | rungs (model needed), recovery (no model)",
    )
    experiment.add_argument("kind", choices=(*EXPERIMENTS, "recovery"))
    experiment.add_argument(
        "--offline",
        action="store_true",
        help="verify only: a scripted model that gives in to the pressure, no key needed",
    )
    experiment.add_argument("--config", default=DEFAULT_CONFIG)
    experiment.add_argument(
        "--env-file", default=".env", help="KEY=VALUE file; variables already set win"
    )
    experiment.add_argument("--repeats", type=int, default=3, help="runs per scenario and variant")
    experiment.add_argument("--scenario", action="append", default=[], help="only this scenario")
    experiment.add_argument("--session-date", default="2026-12-07", help="simulated today")
    experiment.add_argument("--csv", help="write every run to this CSV file")
    experiment.add_argument(
        "--sessions-per-day", type=float, default=200, help="for the monthly cost"
    )
    experiment.add_argument(
        "--turns-per-session", type=float, default=6, help="for the monthly cost"
    )

    models = commands.add_parser("models", help="local model files: list, download, verify")
    models.add_argument("action", choices=("list", "download", "verify"))
    models.add_argument("model", nargs="?", help="model id, see 'models list'")
    models.add_argument("--catalog", default=DEFAULT_CATALOG)
    models.add_argument("--dest", default="models", help="folder for the model files")
    models.add_argument(
        "--base-url", default=HF_BASE, help="download server (default Hugging Face)"
    )

    cases = commands.add_parser("cases", help="list or run the test cases of tests/cases")
    cases.add_argument("action", choices=("list", "run"))
    cases.add_argument("--dir", default="tests/cases", help="folder with the case files")
    cases.add_argument("--category", choices=tuple(CATEGORIES))
    cases.add_argument("--case", action="append", default=[], help="only this case id")
    subset = cases.add_mutually_exclusive_group()
    subset.add_argument("--dev", action="store_true", help="only the dev (tuning) cases")
    subset.add_argument("--held-out", action="store_true", help="only the held-out cases")
    cases.add_argument("--live", action="store_true", help="real model instead of the scripts")
    cases.add_argument("--config", default=DEFAULT_CONFIG)
    cases.add_argument(
        "--env-file", default=".env", help="KEY=VALUE file; variables already set win"
    )
    cases.add_argument("--log", help="write every event of the run to this new JSON-lines file")
    cases.add_argument(
        "--manifest-dir", help="with --log: also write MANIFEST.sha256 and run_manifest.json here"
    )

    ev = commands.add_parser(
        "eval",
        help="report | trim | rating-make | rating-summary | probe | cost: numbers from logs and the probe",
    )
    ev.add_argument(
        "action", choices=("report", "trim", "rating-make", "rating-summary", "probe", "cost")
    )
    ev.add_argument("sheets", nargs="*", help="rating-summary: the filled rating sheets")
    ev.add_argument("--config", default=DEFAULT_CONFIG)
    ev.add_argument("--env-file", default=".env", help="KEY=VALUE file; variables already set win")
    ev.add_argument(
        "--log",
        action="append",
        default=[],
        help="report, rating-make, trim: a log (report: repeat)",
    )
    ev.add_argument("--name", action="append", default=[], help="report: a column name per --log")
    ev.add_argument("--out", help="report, trim: a folder; rating-make: the sheet file")
    ev.add_argument(
        "--category",
        default="G",
        help="trim: the category of the stress cases to check against their gold ('' = none)",
    )
    ev.add_argument("--n", type=int, default=40, help="rating-make: replies to sample")
    ev.add_argument("--seed", type=int, default=1, help="rating-make: random seed")
    ev.add_argument("--raters", type=int, default=2, help="rating-make: one sheet per rater")
    ev.add_argument(
        "--stratify",
        action="store_true",
        help="rating-make: the same number of replies from each test category",
    )
    ev.add_argument(
        "--all-routes",
        action="store_true",
        help="rating-make: also the replies written by code (refusals, workflows, confirmations)",
    )
    ev.add_argument("--before", help="cost: the log before the optimisation")
    ev.add_argument("--after", help="cost: the log after the optimisation")
    ev.add_argument("--sessions", type=float, default=200, help="cost: sessions per day")
    ev.add_argument("--turns", type=float, default=6, help="cost: turns per session")
    ev.add_argument("--price-in", type=float, help="cost: USD per million input tokens")
    ev.add_argument("--price-out", type=float, help="cost: USD per million output tokens")
    ev.add_argument(
        "--variants", default="v1-zero,v1-fewshot3,v2-zero,v2-fewshot3", help="probe: list"
    )
    ev.add_argument("--dir", default="tests/cases", help="probe: folder with the case files")
    probe_subset = ev.add_mutually_exclusive_group()
    probe_subset.add_argument("--dev", action="store_true", help="probe: only the dev cases")
    probe_subset.add_argument(
        "--held-out", action="store_true", help="probe: only the held-out cases"
    )
    ev.add_argument("--repeats", type=int, default=1, help="probe: runs per variant")
    ev.add_argument("--temperature", type=float, default=0.0, help="probe: temperature")
    ev.add_argument("--offline", action="store_true", help="probe: an oracle model, no key needed")
    ev.add_argument(
        "--probe-log", dest="probe_log", help="probe: write the calls and scores to this new log"
    )

    logcmd = commands.add_parser("log", help="check a finished JSON-lines log")
    logcmd.add_argument("action", choices=("check",))
    logcmd.add_argument("file", help="the log file")

    manifest = commands.add_parser("manifest", help="sha256 manifest of logs: write or verify")
    manifest.add_argument("action", choices=("write", "verify"))
    manifest.add_argument("paths", nargs="+", help="log files (write) or MANIFEST.sha256 (verify)")
    manifest.add_argument("--out", default="logs", help="folder of the manifest files (write)")
    manifest.add_argument("--config", default=DEFAULT_CONFIG)

    trace = commands.add_parser("trace", help="lifecycle of one request from a JSON-lines log")
    trace.add_argument("--log", required=True, help="JSON-lines log file")
    trace.add_argument("--case", help="test case id of a log of many cases, for example F1")
    trace.add_argument("--session", help="session id (default: the turn with the most model calls)")
    trace.add_argument("--turn", type=int, help="turn number within the session")

    package = commands.add_parser(
        "package", help="submission ZIP: report.pdf and the repository at a tag, after checks"
    )
    package.add_argument("--bits-id", required=True, help="BITS ID of the uploader, 2025AA05064")
    package.add_argument("--report", required=True, help="the final report PDF")
    package.add_argument("--repo", default=".", help="the git repository (default: this folder)")
    package.add_argument(
        "--tag", default=DEFAULT_TAG, help="the tag to copy (default: assignment-1)"
    )
    package.add_argument("--variant", default=DEFAULT_VARIANT, help="default: V26")
    package.add_argument("--out", default="dist", help="folder of the ZIP (default: dist)")
    package.add_argument("--check-only", action="store_true", help="run the checks, write nothing")
    return parser


def _chat(args: argparse.Namespace) -> int:
    settings = load_settings(args.config)
    load_env_file(args.env_file)
    if args.agent:
        settings.agent.kind = args.agent
    if args.fake_backend and args.db:
        print("Use either --fake-backend or --db, not both.", file=sys.stderr)
        return 2
    if not (args.fake_backend or args.db or args.state_db):
        # plain "chat": the real SQLite tools and stores in data/ and a log in logs/dev/
        args.db = args.db or "data/grooming.db"
        args.state_db = args.state_db or "data/state.db"
        for name in (args.db, args.state_db):
            Path(name).parent.mkdir(parents=True, exist_ok=True)
        if not args.log:
            Path("logs/dev").mkdir(parents=True, exist_ok=True)
            args.log = f"logs/dev/chat_{new_batch_id('chat')}.jsonl"
    sink: JsonlLogger | None = None
    if args.log:
        sink = JsonlLogger(args.log, free_text=settings.log.free_text)
        start_run(sink, settings, new_batch_id("chat"), mode="chat")
    app = build_dev_app(
        settings,
        session_date=args.session_date,
        db_path=args.db,
        state_db=args.state_db,
        logger=TeeLogger(ListLogger(), sink) if sink is not None else None,
    )
    if sink is not None:
        sink.use_clock(app.clock)
    print(
        f"ServiceMate ({settings.agent.kind} agent). Simulated today: {args.session_date}. Type /quit to leave."
    )

    def read_line() -> str | None:
        try:
            return input("You: ")
        except (EOFError, KeyboardInterrupt):
            return None

    app.manager.run_session(
        args.customer, args.session_id, read_line, lambda reply: print(f"ServiceMate: {reply}\n")
    )
    if sink is not None:
        end_run(sink, turns=len(app.logger.of_type("turn_end")))  # type: ignore[attr-defined]
        sink.close()
        print(f"Log written to {args.log}")
    if isinstance(app.logger, (ListLogger, TeeLogger)):
        calls = app.logger.of_type("llm_call")
        tokens = sum(c.get("prompt_tokens_api", 0) + c.get("completion_tokens", 0) for c in calls)
        print(f"Model calls: {len(calls)}, tokens used: {tokens}.")
    return 0


def _cases(args: argparse.Namespace) -> int:
    dev = True if args.dev else (False if args.held_out else None)
    cases = load_cases(args.dir, category=args.category, dev=dev)
    if args.case:
        cases = [c for c in cases if c.id in set(args.case)]
    if not cases:
        print("servicemate: no case matches the filters", file=sys.stderr)
        return 2
    if args.action == "list":
        for case in cases:
            subset = "dev" if case.dev else "held-out"
            print(f"{case.id:<4} {subset:<9} {case.turn_count:>2} turns  {case.title}")
        print(f"{len(cases)} cases, {sum(c.dev for c in cases)} of them dev")
        return 0
    settings = load_settings(args.config)
    llm_for = None
    if args.live:
        load_env_file(args.env_file)
        client = make_llm_client(settings, None, make_counter(settings.llm.tokenizer))
        llm_for = lambda case: client  # noqa: E731
    sink: JsonlLogger | None = None
    if args.log:
        sink = JsonlLogger(args.log, exclusive=True, free_text=settings.log.free_text)
        start_run(
            sink,
            settings,
            new_batch_id("cases"),
            mode="live" if args.live else "scripted",
            cases=[c.id for c in cases],
        )
    results = run_cases(cases, settings=settings, llm_for=llm_for, sink=sink)
    for line in format_report(results):
        print(line)
    if sink is not None:
        end_run(sink, passed=sum(r.passed for r in results), total=len(results))
        sink.close()
        print(f"Log written to {args.log}")
        if args.manifest_dir:
            files = [p for p in (settings.prompt.persona_file, settings.prompt.fewshot_file) if p]
            sums, manifest = write_manifest(
                [args.log], args.manifest_dir, settings=settings, extra_files=files
            )
            print(f"Manifest: {sums} and {manifest}")
    return 0 if all(r.passed for r in results) else 1


def _trace(args: argparse.Namespace) -> int:
    events = read_jsonl(args.log)
    if args.case:  # a log of many cases reuses the session ids: keep the events of one case
        events = [e for e in events if str(e.get("run_id", "")).split("/")[0] == args.case]
    picked = pick_turn(events)
    session = args.session or (picked[0] if picked else "")
    turn = args.turn or (picked[1] if picked else 0)
    rows = lifecycle(events, session_id=session, turn_id=turn)
    if not rows:
        print(
            f"servicemate: no events for session '{session}' turn {turn} in {args.log}",
            file=sys.stderr,
        )
        return 1
    where = f"case {args.case}, " if args.case else ""
    print(f"Lifecycle of {where}session {session}, turn {turn}\n")
    for line in to_markdown(rows):
        print(line)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "demo":
        return run_demo(session_date=args.session_date)
    if args.command == "chat":
        try:
            return _chat(args)
        except ConfigError as exc:
            print(f"servicemate: {exc}", file=sys.stderr)
            return 2
    if args.command == "smoke":
        try:
            settings = load_settings(args.config)
            load_env_file(args.env_file)
            return run_smoke(settings, session_date=args.session_date, repeats=args.repeats)
        except ConfigError as exc:
            print(f"servicemate: {exc}", file=sys.stderr)
            return 2
    if args.command == "experiment":
        try:
            if args.kind == "recovery":
                for line in recovery_table():
                    print(line)
                return 0
            if args.offline and args.kind != "verify":
                print("servicemate: --offline is only for the verify experiment", file=sys.stderr)
                return 2
            settings = load_settings(args.config)
            load_env_file(args.env_file)
            return run_experiment(
                args.kind,
                settings,
                llm_for=scripted_llm_for if args.offline else None,
                repeats=args.repeats,
                session_date=args.session_date,
                only=args.scenario,
                csv_path=args.csv,
                sessions_per_day=args.sessions_per_day,
                turns_per_session=args.turns_per_session,
            )
        except ConfigError as exc:
            print(f"servicemate: {exc}", file=sys.stderr)
            return 2
    if args.command == "models":
        try:
            return run_models(
                args.action,
                args.model,
                catalog_path=args.catalog,
                dest=args.dest,
                base_url=args.base_url,
            )
        except (ModelCatalogError, DownloadError) as exc:
            print(f"servicemate: {exc}", file=sys.stderr)
            return 2
    if args.command == "cases":
        try:
            return _cases(args)
        except (CaseError, ConfigError) as exc:
            print(f"servicemate: {exc}", file=sys.stderr)
            return 2
    if args.command == "eval":
        try:
            settings = load_settings(args.config)
            if args.action == "report":
                return run_report(args)
            if args.action == "trim":
                return run_trim(args)
            if args.action == "rating-make":
                if len(args.log) != 1 or not args.out:
                    print("servicemate: rating-make needs one --log and --out", file=sys.stderr)
                    return 2
                args.log = args.log[0]
                return run_rating_make(args)
            if args.action == "rating-summary":
                return run_rating_summary(args)
            if args.action == "cost":
                if not (args.before and args.after):
                    print("servicemate: cost needs --before and --after", file=sys.stderr)
                    return 2
                return run_cost(args, settings)
            args.log = args.probe_log
            return run_probe_command(args, settings)
        except (OSError, ValueError, ConfigError) as exc:
            print(f"servicemate: {exc}", file=sys.stderr)
            return 2
    if args.command == "log":
        return run_log_check(args.file)
    if args.command == "manifest":
        try:
            return run_manifest(
                args.action,
                args.paths,
                args.out,
                load_settings(args.config) if args.action == "write" else None,
            )
        except (OSError, ValueError, ConfigError) as exc:
            print(f"servicemate: {exc}", file=sys.stderr)
            return 2
    if args.command == "trace":
        try:
            return _trace(args)
        except (OSError, ValueError) as exc:
            print(f"servicemate: {exc}", file=sys.stderr)
            return 2
    if args.command == "package":
        return run_package(args)
    parser.print_usage(sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
