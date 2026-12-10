# Decisions and assumptions

Dated, so the report can quote them. "Assumption" means we chose it without an outside confirmation.

Commit ids quoted here (D20) are those of the original development repository,
https://github.com/BoiAkay/Conversational_AI_Assignment1. This repository holds the same files, uploaded by
their owners (see "Development history" in the README).

## Confirmed by the coordinator (reported by the team on 2026-12-05)

| Topic | Decision |
|---|---|
| Deadline | Friday 11 December 2026 |
| Simulated dates | Accepted: the session date is given with `--session-date` (simulated today) |
| Lab | Prayogshala supports calling a model API |
| Status at submission | Faculty access: the repository is public, so faculty can open it without an account. The four BITS ids are on the first page of the report. Still open: the LMS upload size limit (not stated; the ZIP is about 15 MB) and whether authoring may happen outside the lab (question not answered) |

## Architecture

| # | Decision | Why |
|---|---|---|
| D1 | One JSON object per model step (`thought`, then `action` or `final`) in plain text, not the provider's native function calling | Works the same for every hosted and local model, one parser, a deterministic repair for fences and trailing commas, easy to script in tests |
| D2 | Model client on the Python standard library (`urllib`), OpenAI-compatible, transport injectable | No SDK to install in the lab, the same code for hosted and local servers, tests run without a network |
| D3 | The intent router is rule based | Refusals, prices, hours and memory questions cost zero model tokens, are testable, and cannot be talked out of a refusal; mixed messages go to the agent |
| D4 | Writes are proposed by the agent and executed by the conversation manager | The model never holds the confirmation token and can never claim a change that no tool made; see contracts C1 |
| D5 | Only an explicit yes confirms; "ok", "sure", "maybe" are asked again; "yes, but make it 11" is a change of detail | Assumption A20: an ambiguous answer must never book |
| D6 | After a confirmed write the manager reads the data back before saying it is done | The reply is then evidence based; a failed read-back gives an honest "could not verify" |
| D7 | A message that is not an answer while a write is pending: a change or new request invalidates the proposal; a question or refusal keeps it and appends a reminder | Nothing runs on a stale proposal, and a side question does not lose the booking |
| D8 | An expired proposal is detected at the start of the next turn, reported once, and the state returns to idle | Expiry is measured with the simulated-date clock plus real elapsed time |
| D9 | Memory is saved only after a yes; the question is asked after the answer to the current request and never while a write waits; an unanswered question counts as no | Consent first, and the two yes/no questions never compete |
| D10 | Forgetting removes the fact from the store and from every saved session of the customer (transcript lines, rolling summary, slots, proposals); the forget turn is stored as a placeholder; past bookings stay as business records | The value must not survive in a derived copy; the reply says what stays |
| D11 | `ClaimVerifier` is a hook with a pass-through default | M4's false-success-claim experiment compares with and without it |
| D12 | `SimplePromptBuilder` is a temporary builder with a reduced cut order | M3's budget manager replaces it behind the same `PromptBuilder` interface |
| D13 | Token accounting: provider-reported usage is the truth, a heuristic counter (3.5 characters per token) gives the pre-flight estimate, both are logged; every call is checked `prompt + 400 reply tokens <= 3000` | Challenge V26; the estimate error can be reported |
| D14 | Secrets only through environment variables (names in `configs/settings.yaml`, values in a git-ignored `.env`) | Nothing secret in git or in the report; `.env.example` has placeholders only |
| D15 | Fakes define the reference behaviour; contract tests run against the fakes today and against M2 and M3 later | Four people can work in parallel and integrate without surprises |
| D16 | The two optimisations of Task 5(b), the router fast path and per-intent tool pruning, are settings (`optimisations.*`), and the experiment switches them one at a time. With the fast path off, memory answers, forgetting and the "nothing to confirm" reply stay in code because the agent has no tool for them | A before and after table needs the same code with one change; the ablation must not remove a safety rule |
| D17 | The hosted model for development and the first live runs is Gemini 3.5 Flash-Lite through its OpenAI-compatible route, with the pinned id and never a `*-latest` alias | The alias moves, which breaks reproducibility, and `gemini-flash-latest` was overloaded on 2026-12-05 (30 to 55 s per call, HTTP 503); the pinned id passed `smoke` with calls of 1 to 3 s. The older 2.5 models answer 404 for new users |
| D18 | `llm.reasoning_effort` is a setting and empty by default, so nothing is sent | Every current Gemini model thinks before it answers and the hidden tokens count against `max_tokens`, so a step can come back empty (1 of 4 calls in one smoke run, 4 of 24 in a live run of six cases). The knob is an experiment variable; the recovery ladder handles what is left. `minimal` is accepted by 3.5 Flash-Lite, `none` is not, and `gemini-flash-latest` rejects `minimal` |
| D19 | The cost numbers use USD 0.30 per million input tokens and USD 2.50 per million output tokens: the paid Standard tier of `gemini-3.5-flash-lite` on Google's price page (text input, output including thinking tokens), read 2026-12-05. Hidden thinking tokens are billed as output, so `completion_tokens` is the provider's total minus the prompt tokens | Task 5(c) needs real prices. On the free tier the real bill is 0 and the log shows what the same calls cost on the paid tier. A changed model needs changed prices (`configs/settings.yaml`) |
| D20 | The final run of the report is the Gemini run on all 43 cases made in Prayogshala on 8 Dec 2026 (`logs/t5_model_a.jsonl`, config `configs/settings_model_a.yaml`, manifest in `logs/t5_a`). It is not repeated. Four changes were made after it (commit ids of the original development repository). They change logging and token accounting, not what the assistant says or does: redaction of memory keys, validator messages and names joined by underscores (2b7f317), Gemini's hidden thinking tokens counted as output (a0a33fe), `git_dirty` ignoring untracked files (b9e4e95), and the window fields of `trim_event` (e00052e). Three limits of that run are disclosed: its manifest says `git_commit: unknown` because the lab copy was not a git checkout; `log check` finds a synthetic pet name in 2 records (memory keys, records 762 and 767); its token and cost figures do not count Gemini's thinking tokens, so they are a lower bound | The roadmap asks for a re-run after any code change. With the deadline this close the run is kept and the changes are listed instead. The test suite and the 43 scripted cases pass on the final code, and the stress cases were also run with the scripted model on the final code (`logs/task6`, clean tree, manifest) |

## Data, tools and reliability (M2)

| # | Decision | Why |
|---|---|---|
| T1 | SQLite through the standard `sqlite3` module, WAL mode, a 3-second busy timeout, one connection per process | No server in the lab; readers do not block the writer; a second process (restart tests) sees the same file |
| T2 | Every write runs in one `BEGIN IMMEDIATE` transaction, and the rules are checked again inside it | Two writers are serialised, so a slot cannot be taken between the check and the write |
| T3 | Constraints are the last line of defence: one active booking per slot and one per pet and day (partial unique indexes). A violation becomes `SLOT_TAKEN` or `ONE_BOOKING_PER_PET_DAY`, a busy database `DB_LOCKED` | Even a missed check cannot double book, and the customer gets an answer instead of a crash |
| T4 | A slot is one hourly start of one groomer; a visit occupies one slot whatever its length. The duration only decides whether the visit ends by 17:00 | A simple model for a synthetic centre (assumption A18); the large-dog rule still has a reason |
| T5 | The confirmation token is an HMAC of customer, tool, arguments and pending action id, valid 10 minutes on the injected clock; the key comes from `SERVICEMATE_CONFIRM_SECRET` | The model never holds it, and a token fits exactly one change by exactly one customer |
| T6 | The idempotency key is a hash of customer, tool, canonical arguments and token; the result is stored in the same transaction as the write. A repeat returns `already_done` with the stored result | A retry after a lost reply, a crash or a repeated yes cannot write twice, and still reports the true outcome |
| T7 | `FaultInjector` wraps any registry with three seeded fault kinds: before (the call fails), lost (the write commits, the reply is a timeout), crash (the write commits, then the process dies) | The failure and restart tests of Task 3(d) are repeatable |
| T8 | The seed data is deterministic (random seed 2026) and synthetic; the test customers C-101 and C-102 start without bookings | Every run starts from a known state; no personal data |
| T9 | Local models are four Q4_K_M GGUF files in `configs/models.yaml` with size and sha256; `python -m servicemate models` downloads them resumably and verifies the checksum, with the standard library only | The lab may be offline or interrupt a 5 GB download; a wrong file is never used |
| T10 | Test cases are YAML files, one per category, with gold labels and an expected database end state. `python -m servicemate cases run` plays them against the real SQLite tools, offline with scripted model replies or live with a model | The same cases serve CI and the experiments; a wrong expectation fails loudly |
| T11 | `build_dev_app(db_path=...)` and `chat --db FILE` use the real tools; plain `chat` uses `data/grooming.db`, `data/state.db` and a log in `logs/dev/` | The same wiring serves the terminal, the cases and the final run |

## State, memory and budget (M3)

| # | Decision | Why |
|---|---|---|
| S1 | The conversation state, the consented facts and the pending proposals share one SQLite file (`--state-db`), separate from the tool database. Both stores use `secure_delete`, and the memory store checkpoints the write-ahead log after a forget | One file to audit after a forget, and the business data (bookings) is never mixed with customer memory |
| S2 | A fact is replaced when customer, pet and key are the same; the value is cut to 240 characters; the key is normalised to lower case with underscores | A changed preference is an update, not a second fact, and the memory segment stays small |
| S3 | Proposals wait in `memory_candidates` and survive a restart, but the next message that is not an answer drops them (an unanswered question is a no) | The customer is not asked again out of the blue, and nothing is stored without a yes (D9) |
| S4 | Retrieval ranks only the facts of the asking customer, takes at most `memory.top_k` (5) under the 300-token memory budget, and orders by 0.5 relevance + 0.3 recency (exp(-days/30)) + 0.2 importance. Recency only (A) and embedding similarity (B, a hashing embedder without download) are kept for the Task 4(c) comparison | The proposed ranking is explainable by hand (worked example 0.795 against 0.4406) and needs no model |
| S5 | Forgetting works on every derived copy: facts, proposals, index entries, and the transcript lines, rolling summary, slots and proposals of every saved session of the customer. The values to remove are the stored value, names and words with digits ("needles"), so a line that only mentions the same name is removed too. `ForgetAuditor` then checks memory, sessions, database files (counts of the text in the file against the live rows) and log files | A value must not survive in a summary or in a free page; over-deleting a transcript line is cheaper than leaving a trace |
| S6 | The budget target is 3,000 - 400 (reply) - 100 (safety) = 2,500 tokens. `ContextBudgetManager` is a pure function: it counts the eight segments and only cuts when over the target, in a fixed order (observations, memory 3/1/0, fold oldest pair, summary 120/60/drop, tool schemas, state slots, last pair to its floor, user message middle). The system rules and the pending action are never cut; if nothing helps it raises `BudgetOverflow` and the agent gives a safe reply | The challenge is a hard cap; a fixed order makes the cuts explainable and testable, and the trim events show which segment paid |
| S7 | The memory is cut before the history (step 2 before step 3) | A long pasted message must not make the assistant forget the open booking; facts can be asked again, a half-dropped turn cannot |
| S8 | Short-term strategies behind one interface: S1 the last 3 turn pairs (default), S2 the last 2 pairs plus a rolling summary of at most 250 tokens refreshed every 2 turns, S3 the slots plus the last pair. The summary comes from the model (one call at temperature 0) or from the extractive summariser (no call); a failed or unusable model summary falls back to the extractive one | Task 4(b) compares the three; the extractive fallback keeps a turn from failing because of a summary |
| S9 | The case format got what the memory and stress cases need: scripted memory proposals, `remember` and `book_series` set-up, `repeat` and `pad_tokens` for long runs and pasted messages, per-session `expected_memory` and `no_residue`, per-case `settings`, and gold checks on the prompt (size, words, cuts, number of facts). Every turn of every case also fails when a call exceeds the 3,000 cap | The F and G categories are then data like D and E, run offline in CI and live with a model |
| S10 | The 15 dev cases are A1, A3, B1, B2, C1, C2, D1, D5, D7, E1, E3, F1, F2, G1 and G2; the other 28 are held out and stay out of every prompt tuning | The report can separate tuned from untouched cases |

## Observability, checks and evaluation (M4)

| # | Decision | Why |
|---|---|---|
| M1 | The log is append-only JSON lines, flushed per line, with `seq`, `ts_wall`, `ts_sim`, batch, commit and config hash on every line; `cases run --log` refuses an existing file | A run can be audited and never mixed with another |
| M2 | Customer ids are written only as `sha256(salt:id)[:12]`; free text is redacted (e-mail, phone, card, address, PIN, ids, known names); `log.free_text: off` keeps only length and hash | Task 4(d): the log may leave the lab without personal details |
| M3 | A manifest (`MANIFEST.sha256`, `run_manifest.json`) records the sha256 of logs and prompt files, the commit and `git_dirty`; `manifest verify` fails on any changed byte | Reported numbers can be traced to unchanged files |
| M4 | `log check` is part of CI: schema, order, no raw id, no personal pattern | A schema or redaction regression fails the build |
| M5 | The model states its understanding in the same JSON step (`intent`, `slots`, `missing`, `later`); 13 intents, 8 entity keys, unknown values are normalised or rejected by the validators | One call per step; the labels feed intent accuracy and slot F1 |
| M6 | Validators check form and grounding (price, time, booking id in the reply must come from tools, the message or the proposal); a request that the tool layer will refuse is a warning, not a model defect | A refusal for a Sunday is an answer, not an error of the model |
| M7 | The ladder has four rungs (repair, re-ask, plain-text rescue, safe reply) and each writes a `recovery` event; `checks.recovery_rungs` limits it | The experiment shows what each rung buys |
| M8 | The claim guard is on by default; the experiments run it observe-only to measure false claims independently | The measured improvement is real, not built into the baseline |
| M9 | A second ask in a message is kept as `later` and offered after the first change is confirmed ("Earlier you also asked ..."); several read-only asks in one message are answered in one agent step | Category B without losing a request or confirming two changes at once |
| M10 | The scripted run is a regression test of the harness (43 of 43); quality numbers in the report come from the live final run only | A scripted model cannot show model quality |
| M11 | The understanding probe has an oracle mode that must score 100% | It tests the harness separately from the model |
| M12 | The plan, the case list and the metrics are fixed before the final run; dev cases are the only ones used to tune prompts | Held-out numbers stay honest |

## Engineering

| # | Decision |
|---|---|
| E1 | Code uses Python 3.9 compatible syntax (`from __future__ import annotations`, no `match`, no PEP 604 unions in runtime type aliases); CI runs 3.10 and 3.12; the suite was also run on 3.9, 3.11 and 3.12 in a local environment. The lab ran Python 3.12.3 (`logs/t5_a/run_manifest.json`) |
| E2 | Black (line length 100) and ruff (E, F, W, I, B, UP; E501 ignored because prompt and message texts are long) run in CI and in pre-commit |
| E3 | Commit messages use the prefixes `feat`, `fix`, `test`, `docs`, `chore`, and `main` stays green (CI runs on every push). The original development repository mostly follows this; in this repository the owners uploaded their files, some with free-text messages |
| E4 | All files are ASCII so that they survive every editor and the lab |

## Known limits

* `--fake-backend` is kept for trying the real model with fake tools and in-memory stores; every other
  mode writes the JSON-lines log of `docs/log_schema.md`.
* No live model run is part of the repository yet: the numbers in `docs/evaluation.md` that name a
  value come from the scripted run and the offline experiments only.
* Token numbers from the heuristic counter are estimates; the report must use the provider-reported
  usage from the final run.
* Test results must be reproduced in Prayogshala (screenshots of the final run) before submission.
* No model was run for the local model runbook: the speed on the lab machine and the lab's permissions
  are not known (see `docs/local_model_runbook.md`).
