# ServiceMate

Tool-using conversational agent with memory for a pet grooming centre. BITS WILP AIMLCZG521
Conversational AI, Assignment 1, group 133, variant V26, special challenge 1: the whole prompt plus
the reply must stay within 3,000 tokens on every model call.

The assistant answers price and slot questions, books, cancels and reschedules visits, remembers
preferences only with the customer's consent, and forgets on request. A change is only made after an
explicit yes, and success is only claimed after reading the data back.

## Quick start

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements-dev.txt

.venv/bin/python -m pytest -q                       # unit, contract and integration tests, no network
PYTHONPATH=src .venv/bin/python -m servicemate demo # scripted offline demo, exit code 0
```

`make setup`, `make test`, `make lint` and `make demo` do the same (the Makefile also has `cases`, `final-run`, `check-log`, `report-numbers`, `experiments`, `probe` and `trim`; `CONFIG=...` picks the settings file of `cases`, `final-run`, `experiments` and `probe`). After `pip install -e .` the
`PYTHONPATH=src` prefix is not needed.

The demo books Bruno's full groom for Saturday 12 December 2026 (the simulated today is Monday 7
December), shows the confirmation question, answers yes, and prints how many model calls and tokens
were used.

## Try the real model

All four modules are in: the real tools and database (M2), the state and memory stores (M3), and the JSON-lines
log with the checks and the evaluation (M4). Plain `chat` uses the real SQLite tools and stores and writes a log:

```bash
cp .env.example .env          # then edit: SERVICEMATE_LLM_BASE_URL, SERVICEMATE_LLM_MODEL, SERVICEMATE_LLM_API_KEY
.venv/bin/python -m pip install -e .
python -m servicemate smoke   # about ten small calls: connection, tokens, JSON steps, one booking
python -m servicemate chat --customer C-101 --session-date 2026-12-07   # data/grooming.db, data/state.db, logs/dev/chat_<batch>.jsonl
python -m servicemate chat --customer C-101 --session-date 2026-12-07 --log logs/dev/my_chat.jsonl
python -m servicemate chat --customer C-101 --session-date 2026-12-07 --fake-backend --agent baseline
```

`--db FILE` uses the SQLite tools; the file is created and filled with the synthetic seed data when it does
not exist (delete it to start again). `--state-db FILE` keeps the conversation state and the facts the customer
agreed to in SQLite, so a second run with the same `--customer` continues the conversation and remembers (delete
the file to forget everything). `--fake-backend` uses the in-memory fake tools. With `--db` or `--state-db` alone,
the other store stays in memory; `--log FILE` writes the audit log (`docs/log_schema.md`).
`smoke` prints a table of checks (connection and key, token usage, the 3,000-token cap, the JSON step
protocol, JSON mode, repeatability, rate-limit headers, and one booking through the agent with fake tools)
and the model calls of that booking with their tokens. It never prints the key, so the output can be
pasted into a chat or a report. Exit code 0 means no check failed; warnings are listed.

The experiments of Tasks 2, 3, 5 and 6 and the lifecycle table of Task 1(d) use the same setup:

```bash
python -m servicemate experiment compare     # ReAct against the plan-then-execute baseline, 3 repeats
python -m servicemate experiment optimise    # fast path and tool pruning, off and on
python -m servicemate experiment verify      # claim guard observing against enforcing (--offline: no key)
python -m servicemate experiment prompts     # prompt v1 and v2, with and without few-shot examples
python -m servicemate experiment generation  # temperature and max tokens
python -m servicemate experiment rungs       # what each rung of the recovery ladder buys
python -m servicemate experiment recovery    # scripted bad outputs through the ladder, no key
python -m servicemate trace --log logs/final_run.jsonl   # one request as Step | Output | tokens
```

Each experiment runs scripted conversations (booking, a slot taken by someone else, a read tool that
times out, cancel, reschedule, a missing detail, refusals) on a fresh fake database and checks the end
state. It prints success, model calls, tokens, seconds, false success claims and the monthly cost of
Task 5(c) per variant; `--csv FILE` keeps every run. `trace` reads a JSON-lines log in the format of
contract C3 and prints the numbers of one request by script.

Gemini through its OpenAI-compatible route (key from Google AI Studio): `SERVICEMATE_LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai`
and a pinned model id from the provider's list (`gemini-3.5-flash-lite` passed `smoke` on 2026-12-05; a `*-latest` alias moves and was overloaded).
Gemini models think before they answer and the hidden tokens count against `agent.max_tokens`; if steps come back empty, try
`llm.reasoning_effort: minimal` in `configs/settings.yaml` (empty by default, so nothing is sent). The prices in that file are those of
`gemini-3.5-flash-lite`: change `llm.price_in_per_m` and `llm.price_out_per_m` together with the model (0 means unset and the cost rows stay at 0).

`.env` is git-ignored; never commit a real key. For a local model server (Ollama, llama.cpp server,
vLLM) set `llm.provider: local` in `configs/settings.yaml` and `SERVICEMATE_LOCAL_MODEL` in `.env`.
Local models are slow on a CPU: also set `llm.timeout_s: 300` and `llm.max_retries: 0`.

Test customers in the database: `C-101` Anita Rao (Bruno the beagle, Luna the cat) and `C-102` Vikram Shah
(Max the labrador, Coco the unvaccinated poodle). Slots exist Monday to Saturday, 09:00 to 16:00, with the
groomers Asha and Ravi. The rules and the data are in `docs/business_rules.md`.

## Local models

`configs/models.yaml` lists four Q4_K_M GGUF models with their sizes and sha256. The downloader resumes after
a break and refuses a file whose checksum does not match; `docs/local_model_runbook.md` explains how to serve
one with the llama.cpp server on the lab machine and what to record for the run manifest.

```bash
python -m servicemate models list
python -m servicemate models download llama-3.2-3b-instruct --dest models
python -m servicemate models verify llama-3.2-3b-instruct --dest models
```

## Test cases

The test plan (roadmap, Appendix A) is stored as data in `tests/cases/`, one YAML file per category, with gold
labels per turn and the expected end state of the database: A missing details (6), B several asks (5), C out of
scope (5), D (8), E (5), F (8) and G (6): 43 cases, 15 of them dev and 28 held out. F covers memory over several sessions (consent, a changed
fact, isolation between customers, forgetting with a residue check) and G covers the 3,000-token stress
(25 turns, a 600-token message, 30 bookings, a pending confirmation under 12 side questions, 20 stored facts,
a summary after the window slid). `cases run` plays them against the real SQLite tools and stores: offline with
the scripted model replies (this is what CI does), or with `--live` and a real model.

```bash
python -m servicemate cases list
python -m servicemate cases run                  # all cases, scripted, no network
python -m servicemate cases run --category F --dev
python -m servicemate cases run --live           # the real model of configs/settings.yaml and .env
python -m servicemate cases run --log logs/run.jsonl --manifest-dir logs   # with the audit log and its manifest
python -m servicemate log check logs/run.jsonl   # schema, order, no raw id, no personal detail
python -m servicemate eval report --log logs/run.jsonl --out results       # every metric from the log
```

The metrics, the experiments, the rating sheet, the cost worksheet and the order of the final run are in
`docs/evaluation.md`; the log format is in `docs/log_schema.md`.

## The run behind the report

The report uses one run (decision D20 in `docs/decisions.md`): the Gemini run on all 43 cases made in
Prayogshala on 8 Dec 2026, with `make final-run CONFIG=configs/settings_model_a.yaml LOG=logs/t5_model_a.jsonl
MANIFEST_DIR=logs/t5_a`. Its log is `logs/t5_model_a.jsonl` and is never edited. Every number of the report is
rebuilt from the committed logs without a key; `docs/evaluation.md` ("Where each number of the report comes
from") lists the command and the file for each one. Examples:

```bash
make check-log LOG=logs/t5_model_a.jsonl MANIFEST_DIR=logs/t5_a   # manifest OK; the log check names two synthetic pet names (D20)
python -m servicemate trace --log logs/t5_model_a.jsonl --case F1 --session s1 --turn 1   # Task 1(d), tokens per step
make trim LOG=logs/t5_model_a.jsonl TRIM_OUT=results/task6_live    # Task 6: what was cut, stress cases against their gold
python -m servicemate cases run --category G --log logs/task6/g_scripted.jsonl --manifest-dir logs/task6   # the stress cases, no key
python -m servicemate eval rating-summary results/rating/rating_rater1.csv results/rating/rating_rater2.csv  # Task 7(a)
```

Known limits of that run, all in D20: its manifest has no git commit (the lab copy was not a checkout), two
log records hold a synthetic pet name in a memory key (fixed in the code afterwards, a log is never rewritten),
and the thinking tokens of Gemini are not in its token and cost figures (they are a lower bound).

A case passes when every turn matches its gold labels (tools called, tool error codes, state, words in the
reply, and for F and G the prompt size, the cuts, the words in the prompt), the memory after each session is
exactly the expected one, nothing forgotten is left in any store or file, and the database equals the expected
end state without duplicates. The format is described at the top of `src/servicemate/eval/cases.py` and in
`docs/memory_and_budget.md`.

## The submission ZIP

The LMS takes one ZIP named `<BITS_ID>_V26_MP1.zip` (the BITS ID of the member who uploads it) with the PDF report and
a copy of the repository at the `assignment-1` tag. After the tag is created and pushed:

```bash
make package BITS_ID=2025AA05064 REPORT=path/to/report.pdf CHECK=--check-only   # checks only, writes nothing
make package BITS_ID=2025AA05064 REPORT=path/to/report.pdf                      # writes dist/2025AA05064_V26_MP1.zip
```

The copy comes from the tag, never from the working tree. The build stops when the tag is missing, the report is
not a PDF, a file the assignment names is missing from the tag (README.md, .env.example, the requirements, the test
cases, prompts, configs, docs, a log), a `.env` file or a key-shaped text is in the tag. It only warns when HEAD is
ahead of the tag or tracked files have uncommitted changes (they are not in the ZIP). The same tag and report give
the same bytes (`sha256` is printed). Source: `src/servicemate/submission.py`.

## How a turn works

```mermaid
flowchart TD
    U["customer message"] --> L["load state and memory"]
    L --> E{"pending write expired?"}
    E -- yes --> X["mark expired, report once"]
    E -- no --> R["intent router: rules, no model"]
    X --> R
    R -- refuse --> T1["templated refusal, 0 model calls"]
    R -- workflow --> T2["hours, prices, own bookings and pets, memory read, forget, small talk"]
    R -- confirm --> C["yes: execute with token, read back. no: drop. unclear: ask again"]
    R -- consent --> M["yes: save the fact. no: discard"]
    R -- tool or agent --> A["ReAct agent or plan-then-execute baseline"]
    A --> P["pending confirmation or answer"]
    T1 --> V["claim verifier hook"]
    T2 --> V
    C --> V
    M --> V
    P --> V
    V --> S["save state, log turn_end"]
```

| Route | Used for | Model calls |
|---|---|---|
| `refuse` | medical advice, other customers' data, prompt extraction, payments, off topic | 0 |
| `workflow` | opening hours and prices, "my bookings", "my pets", "what do you remember", "forget ...", greetings | 0 |
| `confirm` | yes or no to a pending booking, cancellation or change | 0 |
| `consent` | yes or no to "shall I remember ...?" | 0 |
| `tool` | availability questions (one read tool, at most 3 steps) | 1 to 3 |
| `agent` | booking, cancelling, rescheduling and anything unclear | up to 6 steps |

## Layout

```
configs/settings.yaml      budget, model, agent and confirmation settings (secrets only as variable names)
configs/models.yaml        local GGUF models with size and sha256
docs/contracts.md          the five interface contracts C1 to C5
docs/decisions.md          dated decisions and assumptions
docs/architecture.md       architecture figure (Task 1(b)) and pattern table (Task 1(c))
docs/business_rules.md     prices, hours, rules, error codes, seed data
docs/local_model_runbook.md  serving a local model with llama.cpp in the lab
docs/memory_and_budget.md  state and memory stores, ranking, forgetting, budget manager, strategies, cases F and G
docs/log_schema.md         the audit log: fields, event types, redaction, manifest
docs/evaluation.md         metrics, experiments, probe, rating sheet, cost worksheet, final-run order
prompts/                   system prompt v1 and v2, few-shot examples
logs/                      final-run log and manifest (dev logs in logs/dev/ are git-ignored)
results/                   tables written by `eval report` and the experiments
src/servicemate/
  llm/                     OpenAI-compatible client (hosted and local), token counters, result types
  db/                      SQLite schema, repository functions, deterministic seed data (M2)
  tools/registry.py        C1: tool specs, result and error types, two-phase write contract
  tools/grooming.py        the real C1 implementation on SQLite (M2)
  tools/confirm.py         confirmation tokens and pending actions; idempotency.py: no double writes
  tools/faults.py          FaultInjector: seeded failures, lost replies, simulated crashes
  models.py                local model catalog, resumable downloader with checksum check
  memory/store.py          C2: memory contract
  memory/sqlite_store.py   the real memory store: consent, ranked retrieval under the memory budget, forget (M3)
  memory/ranking.py        hybrid, recency and embedding rankers
  memory/forget.py         forget needles and the ForgetAuditor
  observability/          C3: logger.py (contract, list logger), jsonl.py (JSON-lines writer), redact.py, schema.py (log check), manifest.py
  logtools.py              run header and footer, `log check`, manifest commands
  core/state.py            C4: conversation state, state machine, pending action, scrubbing
  core/state_store.py      the real state store: one SQLite row per customer and session (M3)
  core/router.py           intent router
  core/workflows.py        fixed code paths, refusals, forget planning
  core/manager.py          conversation manager: one turn end to end, confirmation, consent, forget
  core/prompt.py           prompt segments and the simple builder
  core/budget.py           ContextBudgetManager: the cut order under the 2,500-token prompt target (M3)
  core/shortterm.py        short-term strategies S1 to S3; core/summary.py: extractive and model summaries
  agent/                   ReAct agent, plan-then-execute baseline, step parsing, error adaptation
  checks/                  validators.py (form and grounding), recovery.py (ladder), verifier.py (claim guard)
  agent/schema.py          TurnUnderstanding: 13 intents, entity keys, parsing and checks
  eval/                    cases, runner, metrics.py, report.py, understanding.py (probe), rating.py, effects.py; evalcli.py is the `eval` command
  app/bootstrap.py         wiring: real, development (real or fake tools) and offline (all fakes)
  testing/fakes.py         scripted model, in-memory tools, memory and state
  config.py, clock.py, demo.py, smoke.py, experiments.py, trace.py, __main__.py
tests/                     unit, contract and integration tests
tests/cases/               the test plan as YAML (categories A to G, 43 cases)
```

## Who owns what

| Member | Area | In this repository |
|---|---|---|
| M1 | Agent core and integration lead | `llm/`, `core/manager.py`, `core/router.py`, `core/workflows.py`, `agent/` (except `agent/schema.py`), `app/`, `testing/`, repo, CI, contracts, fakes, `experiments.py`, `trace.py`, `smoke.py`, `submission.py` |
| M2 | Tools and database | done: `db/`, `tools/` (the real C1 on SQLite in `grooming.py`, confirmation, idempotency, fault injection), `models.py`, cases D and E, local model runbook, the Prayogshala runs and experiments of Tasks 2 to 5 (their logs and results), the evidence screenshots (`docs/evidence/`) and the Task 5 cost study |
| M3 | State, memory and budget | done: `core/state_store.py` and `memory/` behind C4 and C2 (consent, ranking, forgetting with an audit), `core/budget.py`, `core/shortterm.py`, `core/summary.py` behind `PromptBuilder`, cases F and G, `docs/memory_and_budget.md`, the Task 6 tables and figures (`eval/trims.py`, `logs/task6/`, `results/task6_live/`, `results/task6_scripted/`) |
| M4 | Observability, checks and evaluation | done: JSON-lines logger, redaction and manifest behind C3, validators, recovery ladder, claim guard, prompts v1 and v2, understanding schema, the `eval/` package and the `eval` command (case runner, metrics, report, probe, rating sheet, cost worksheet; `eval/trims.py` is M3's), experiments, cases A, B and C, `docs/log_schema.md`, `docs/evaluation.md` |

A member's module is integrated when the contract tests in `tests/contract/` pass for it (add it to the
`params` of the fixture) and `build_app` can be called with it.

## Development history

The code was developed in the original repository https://github.com/BoiAkay/Conversational_AI_Assignment1
(52 commits, mostly with typed messages, CI runs, tag `contracts-v1`). This repository holds the same files, uploaded
by their owners as listed above; the commit ids that `docs/decisions.md` quotes are from the original repository.

## Settings and environment

`configs/settings.yaml` holds the numbers (context limit 3,000, reply reserve 400, safety margin 100,
memory budget 300 tokens, agent step limit 6, confirmation expiry 10 minutes) and the memory block
(`memory.short_term` s1, s2 or s3, `memory.summariser`, `memory.ranking` hybrid, recency or embedding,
`memory.top_k`, `budget.packer` priority, window or summary_only). Unknown keys are
rejected. The two optimisations (`optimisations.fast_path` and `optimisations.tool_pruning`, both on)
can be switched off for the before/after experiment. Variables, names set in the YAML:

| Variable | Meaning |
|---|---|
| `SERVICEMATE_LLM_BASE_URL`, `SERVICEMATE_LLM_MODEL`, `SERVICEMATE_LLM_API_KEY` | hosted OpenAI-compatible endpoint |
| `SERVICEMATE_LOCAL_BASE_URL`, `SERVICEMATE_LOCAL_MODEL` | local model server |
| `SERVICEMATE_CONFIRM_SECRET` | signs the confirmation tokens (tool layer) |
| `SERVICEMATE_LOG_SALT` | salt for the customer hash in the log; without it a random salt is used and the log header says so |

## Reproducibility

* Temperature 0 and, where the provider supports it, a fixed `llm.seed` (set it in the YAML); the exact
  model id and the provider-reported token usage are logged on every call.
* The simulated date is an argument (`--session-date`), so a run does not depend on the real day.
* The final run should record the package versions (`pip freeze`) next to its log; `MANIFEST.sha256` and `run_manifest.json` (commit, `git_dirty`, config hash, prompt file hashes) come from `--manifest-dir`.
* All tests use a scripted model and run without a network; results to be reported must be reproduced
  in Prayogshala.
