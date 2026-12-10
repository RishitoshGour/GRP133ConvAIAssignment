# The audit log

One file of JSON lines per run. Everything the report quotes (tokens, latency, cost, checks, case results)
is computed from this file only (`python -m servicemate eval report --log FILE`), so a reader can repeat
every number from the log and its manifest.

## Writing it

| What | How |
|---|---|
| Scripted run of all cases | `python -m servicemate cases run --log logs/run.jsonl --manifest-dir logs` |
| Final run with the real model | `make final-run` (needs the key in `.env`; run it from a clean `git status`, the manifest records `git_dirty`) |
| One chat session | `python -m servicemate chat --customer C-101 --session-date 2026-12-07 --log FILE`; plain `chat` uses `data/grooming.db`, `data/state.db` and `logs/dev/chat_<batch>.jsonl` |
| Check a finished log | `python -m servicemate log check FILE` (schema, order, raw ids, personal details) |
| Manifest | `python -m servicemate manifest write FILE --out DIR` and `manifest verify DIR/MANIFEST.sha256` |

The file is opened for appending and every line is flushed at once. `--log` on `cases run` refuses to
reuse an existing file, so a final run can never be mixed with an earlier one.

## Fields of every line

| Field | Meaning |
|---|---|
| `seq` | number of the line in this file, 0, 1, 2, ... (must only go up) |
| `ts_wall` | wall-clock time, UTC, ISO 8601 (must not go back) |
| `ts_sim` | the simulated date and time of the session (empty before the first turn) |
| `event_type` | one of the types below |
| `batch`, `git_commit`, `config_hash` | the run: batch id, commit and hash of the effective settings, repeated on every line |
| `run_id`, `session_id`, `turn_id`, `customer_hash` | the turn an event belongs to (not on `run_start`, `run_end`, `eval_case`) |

The raw customer id is never written. `customer_hash` is the first 12 hex characters of
`sha256(salt:customer_id)`; the salt comes from `SERVICEMATE_LOG_SALT` (or is random and then the header says
`salt_source: random`).

## Event types and their required fields

| `event_type` | Required fields besides the common ones |
|---|---|
| `run_start` | `batch`; also mode (`scripted`, `live`, `chat`), prompt, few-shot count, agent, temperature, `free_text`, `salt_source`, case ids |
| `run_end` | `batch`; also passed and total, or turns |
| `route_decision` | `route`, `intent`, `reason` (also `handler`, `answer`, `user_text`) |
| `llm_call` | `purpose`, `model_id`, `prompt_tokens_api`, `completion_tokens`, `latency_ms`, `cost_usd`, `within_cap` (also `text`, `finish_reason`, `attempts`, `usage_reported`) |
| `trim_event` | `purpose`, `prompt_tokens_est`, `limit`, `segments`, `actions` (also `history_messages`, `verbatim_messages`, `summarised_messages`: the window of the short-term strategy, so the messages that left it are `history_messages` minus the other two; logs made before 10 Dec 2026 do not have them) |
| `tool_call` | `tool_name`, `tool_status`, `kind`, `source` (also `tool_args`, `error_code`) |
| `state_change` | `from_mode`, `to_mode`, `reason` |
| `memory_op` | `op` (ids and keys, never values) |
| `validation` | `ok`, `errors`: the check of a model step (see `docs/evaluation.md`) |
| `recovery` | `rung` (1 repair, 2 re-ask, 3 plain-text rescue, 4 safe reply) and `outcome` (`fixed`, `skipped`, `failed`, `safe_reply`, `llm_error`, `budget_overflow`) |
| `claim_check` | `ok`, `claims`, `unsupported`, `action` (`pass` or `replace`; replies written by code are not checked and write no event); also `enforce`, `writes`, `drafted` (the model's own text, only when a claim was unsupported) |
| `forget_audit` | `ok`, `removed` |
| `error` | `kind` |
| `turn_end` | `route`, `stop_reason`, `mode`, `llm_calls`, `tool_calls`, `prompt_tokens`, `completion_tokens`, `reply`; also `understood_intent`, `entity_keys`, `missing` |
| `eval_turn` | `case_id`, `category`, gold and predicted intent, entity true/false positives and false negatives, gold and predicted clarification, `tools_ok`, `refusal_expected`, `refused` |
| `eval_case` | `case_id`, `category`, `passed`, `end_state_ok`, `residue`, `leaks`, `duplicates` |

Names in the roadmap (Appendix B) map to these: `text_redacted` is `text`, `tool_args_redacted` is
`tool_args`.

## What is removed before a line is written

`observability/redact.py` replaces, in `text`, `reply`, `user_text`, `tool_args`, `thought`, `drafted`, `key`,
`keys`, `errors` and `warnings` (the last four repeat what the customer said, for example a memory key such as
`bruno_sensitive_skin` or a validator message that quotes a pet name):
e-mail addresses, phone numbers, card numbers, street addresses, PIN codes, customer ids and the names of
customers and pets (also when an underscore joins the name to other words). Dates, slot ids, booking ids, pet ids and prices stay, so a number can still be traced.
A payment detail typed by a customer is replaced already in the stored conversation text, so it is in no log.

With `log.free_text: off` in `configs/settings.yaml` no text is kept at all: only its length and a salted
hash. Use it for the final run when nothing personal may leave the lab. `log check` applies the same
patterns to a finished file and reports anything that is left.

## Manifest

`MANIFEST.sha256` lists `sha256  name` of every log and of the prompt files, one per line, names relative to
the manifest folder. `run_manifest.json` adds commit, `git_dirty`, config hash, batch ids, event counts and
sizes. `git_dirty` is true when a tracked file differs from the commit; new files, such as the log of the
run itself, do not count (`null`: the folder is not a git checkout, as in the lab copy of 8 Dec 2026).
`manifest verify` fails when a byte of a listed file has changed. Commit both files with the log.
