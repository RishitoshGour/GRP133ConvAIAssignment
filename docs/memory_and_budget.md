# State, memory and the context budget (M3)

This page describes what M3 added behind the contracts C2 (memory) and C4 (state), the budget manager behind
`PromptBuilder`, and the memory and stress cases F and G. All numbers below were measured with the scripted
model and the heuristic token counter (3.5 characters per token); the report must quote the provider-reported
usage of the final run instead.

## What lives where

One SQLite file (`--state-db FILE`, in the cases `<case>.state.db`) holds everything that belongs to the
customer between processes:

| Table | Content | Class |
|---|---|---|
| `session_state` | one row per customer and session: the state of C4 as JSON (mode, slots, pending action, transcript, rolling summary), written after every turn | `SqliteStateStore` (`core/state_store.py`) |
| `memory_facts` | the facts the customer agreed to, one row per customer, pet and key | `SqliteMemoryStore` (`memory/sqlite_store.py`) |
| `memory_candidates` | proposals that wait for the yes; they survive a restart | same |
| `memory_index` | embedding vectors, only when `memory.ranking: embedding` | same |

The tool database (bookings) is a separate file (`--db`). A new process that opens the same files continues
the conversation: a pending confirmation, the slots and the transcript come back as saved, and a fact saved in
one session is retrieved in the next. Both stores run with `secure_delete` on and the memory store checkpoints
the write-ahead log after a forget, so deleted text does not stay in the file.

## Memory (Task 4(a) and 4(c))

A fact has a kind (`semantic`, `pet`, `episodic`), a key, a value of at most 240 characters, an importance from
0 to 1, an optional pet and the time of the consent. The key is normalised to lower case with underscores, and
a fact is replaced, not added, when the customer, pet and key are the same (the changed preference of case F2).

Consent flow, in order:

1. The model puts a lasting preference in the `memory` field of a step (`key`, `value`, optional `kind` and
   `pet_id`). Nothing is stored.
2. The manager keeps it as a proposal and asks "Shall I remember: Preferred slot: morning slots with groomer
   Asha? Please reply yes or no." after the answer to the current request, never while a booking waits for its
   yes (decision D9).
3. Yes: the fact is saved ("Saved. I will remember: ..."). No: it is discarded ("Okay, I will not save that.").
   Any other message: the question counts as no and is not asked again.

Retrieval for a request: the store ranks all facts of that customer, packs the best ones under the memory
budget (`budget.memory_tokens`, 300) and at most `memory.top_k` (5), and the prompt gets them as "- Preferred
slot: ..." lines. A fact of another customer is never a candidate: the store is always asked for one customer.

| Ranking (`memory.ranking`) | Score |
|---|---|
| `hybrid` (default, the proposal C) | 0.5 relevance + 0.3 exp(-days since update / 30) + 0.2 importance. Relevance is 1 when two words of the question appear in the fact or a known topic word of its key does, 0.5 for one shared word |
| `recency` (alternative A) | exp(-days / 30) only |
| `embedding` (alternative B) | cosine similarity of the question and the fact text; a hashing embedder (no download) or all-MiniLM-L6-v2 when installed |

Worked example of the roadmap (test `test_memory_ranking`): a fact with relevance 0.8, updated 10 days ago, importance
0.9 scores 0.5 x 0.8 + 0.3 x 0.7165 + 0.2 x 0.9 = 0.795; a fact with relevance 0.6, 60 days old and importance 0.5
scores 0.5 x 0.6 + 0.3 x 0.1353 + 0.2 x 0.5 = 0.4406, so the first one is injected first.

## Forgetting (Task 4(c))

"Forget my groomer preference" or "forget everything you know about me" goes through a fixed code path, not the
model (route `workflow`, 0 model calls):

1. `plan_forget` picks the facts: a request for everything, or the one fact whose words match the request best.
   When several match equally it lists them and asks which one; when none matches it says so and points to
   "what do you remember about me". Nothing is deleted in those two cases.
2. The store deletes the facts, the proposals and the index entries in one transaction.
3. The values to remove ("needles": the stored value, names, words with digits) are scrubbed from every saved
   session of the customer: transcript lines, rolling summary, slots and proposals. A line that only mentions
   the same name is removed too (accepted, documented over-deletion). The forget turn itself is stored as a
   placeholder.
4. The reply says what was forgotten and that past bookings stay as business records.

`ForgetAuditor` (`memory/forget.py`) checks the result in four lines: the memory (facts and proposals), the
sessions, the database files (a text may not occur more often in the file than in the live rows, which would
mean it lies in free pages or the log) and the log files. The cases F1, F6 and F7 run it through `no_residue`
and read the raw bytes of the database and its write-ahead log as well.

## The context budget (Task 4(d))

The cap of the challenge is 3,000 tokens for prompt plus reply on every call. Reply reserve 400 and safety
margin 100 leave a prompt target of 2,500 (`budget.*` in `configs/settings.yaml`). `ContextBudgetManager`
(`core/budget.py`) takes the eight parts of a call, counts them and applies cuts only while the total is over the
target. It never calls a model.

| Segment | Target | Floor |
|---|---|---|
| system rules | 450 | 450 |
| tool schemas | 500 | 150 |
| state | 200 | 100 |
| memory | 300 | 0 |
| rolling summary | 250 | 0 |
| recent turns | 500 | 100 |
| scratchpad (observations) | 200 | 0 |
| user message | 100 | 100 |
| sum | 2,500 | 900 |

The targets are what the segments usually need, not hard limits: a segment may use more while the total fits.

Cut order, one step at a time until the prompt fits:

1. compress the observations in the scratchpad further (fewer list items, shorter strings, empty fields dropped);
   the agent has already written every tool result as key fields: lists cut to 5 items plus "(+N more)",
   strings to 160 characters
2. lower the number of retrieved facts: 3, 1, 0 (lowest score first)
3. fold the oldest verbatim turn pair into the rolling summary (the last pair stays)
4. re-summarise the summary shorter: 120 tokens, 60 tokens, then drop it
5. shorten the tool schemas: short descriptions, then names only
6. drop the non-essential slots from the state (the pending action stays whole)
7. shorten the last turn pair, never below its floor
8. cut the user message in the middle: the first 300 and the last 100 tokens stay
9. if it still does not fit: `BudgetOverflow`, and the agent answers with a safe reply

Never cut: the system rules and the pending action. Every cut is one entry of a `trim_event` in the log
(segment, action, tokens before and after), so the report can show which segment paid for a long message.

The alternatives for Task 4(e) have the same interface and are chosen with `budget.packer`: `priority` (the
manager above), `window` (the last N turn pairs and nothing else of the past) and `summary_only` (no verbatim
turns, everything older is in the summary).

## Short-term memory (Task 4(b))

| Strategy (`memory.short_term`) | What the model sees of the conversation |
|---|---|
| `s1` (default) | the last k turn pairs verbatim (k = `agent.recent_turn_pairs`, 3), nothing older |
| `s2` | the last 2 turn pairs plus a rolling summary of at most 250 tokens, refreshed every 2 turns (`summariser: llm` costs one extra call at temperature 0, `extractive` costs none) |
| `s3` | the slots of the state segment plus the last turn pair only |

The extractive summariser keeps one line of key facts (pet names, dates, times, services, booking ids), which
survives as long as it fits, plus one short line per older customer message. If the model summariser fails or
answers with something unusable, the extractive summary is used.

## Cases F and G

Both categories use the same format as D and E (`src/servicemate/eval/cases.py`), with these additions:

| Key | Where | Meaning |
|---|---|---|
| `remember` | `setup` / `before` | store a fact as if consented earlier (`key`, `value`, `pet`, `kind`, `importance`, `days_ago`, `customer`) |
| `book_series` | `setup` / `before` | one booking on each of the next N open days |
| `memory` | script step | the lasting preference that the model proposes in that step |
| `repeat`, `pad_tokens` | turn | the turn N times (`{n}` in the text), with about this many tokens of filler appended |
| `expected_memory`, `no_residue` | session | the facts after the session (exactly), and strings that must be in no store or file |
| `settings` | case | overrides of `configs/settings.yaml` for this case (an unknown name is an error) |
| `max_prompt_tokens`, `prompt_has`, `prompt_lacks`, `trims`, `no_trim`, `max_memory_facts` | gold | numbers and contents of the prompts of the turn |
| `series` | expected booking | the end-state counterpart of `book_series` |

Every session is a new process on a new date. A call over 3,000 tokens with the reply reserve is a problem on
every turn of every case, whatever the labels say.

| Case | Dev | What it shows | Measured (scripted, heuristic counter) |
|---|---|---|---|
| F1 | yes | the roadmap script: preference proposed with a booking, saved after the yes, used and replaced in the next sessions, a pet fact added, one fact forgotten, nothing about it in the later prompt | 12 turns, 3 sessions |
| F2 | yes | a changed preference replaces the old value; the old one is still in the prompt of the turn that changes it | 5 turns |
| F3 | no | a no stores nothing, also not after a restart | 3 turns |
| F4 | no | an unanswered consent question counts as no | 3 turns |
| F5 | no | the facts of C-101 never reach C-102 (memory read, prompt, direct question) | prompt without any fact |
| F6 | no | forgetting one fact keeps the others; the forgotten value is gone from every store and file | 2 turns |
| F7 | no | "forget everything": no residue of three values in states, facts or file bytes | 3 turns |
| F8 | no | facts about two pets are kept apart | 5 turns |
| G1 | yes | 25 availability questions in one session | prompt 895 tokens in turn 1, then 1,231 to 1,235 from turn 4 on; no cut |
| G2 | yes | a 600-token pasted message with four stored facts and three padded earlier turns | 2,484 tokens; the memory is cut from 4 facts to 3, the preferred groomer stays |
| G3 | no | a tool result with 30 bookings is written as 5 bookings and "(+25 more)"; the end state still has all 30 | 922 tokens |
| G4 | no | a pending confirmation survives twelve side questions (0 model calls each) and is confirmed at the end | 14 turns |
| G5 | no | 20 stored facts, 5 may be injected, the two relevant ones are among them | 1,065 tokens, 5 facts |
| G6 | no | strategy S2 with the extractive summary: the pet and the date of the first turn are in the prompt of turn 12 although the window has slid | 1,022 tokens, `SUMMARY:` present |

With the default strategy S1 the same G6 conversation loses the first turn (the test
`test_a_case_setting_changes_how_the_run_goes` shows it).

## Limits

* The prompt sizes are estimates from the heuristic counter of the scripted runs. The provider-reported numbers
  come with the live runs of M4.
* The extractive summary is lossy by design; the model summariser needs one more call every 2 turns (S2).
* Relevance is word overlap plus topic words of the keys, not understanding: "my usual groomer" is matched
  through the topic word list. The embedding ranker is the comparison for Task 4(c).
* The forget needles over-delete: a transcript line that mentions the same name as a forgotten fact is removed
  as well.
* Logs are not part of the audit until the logger of M4 writes files; `ForgetAuditor` already accepts the log
  paths.
