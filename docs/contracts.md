# Contracts C1 to C5 (version 1)

These are the interfaces between the four members' modules. The Python definitions are the source of
truth; this page explains the behaviour that the code cannot show. Every contract has a fake in
`src/servicemate/testing/fakes.py` and a contract test in `tests/contract/`; a real implementation is
done when the same contract test passes for it (add it to the `params` list of the fixture).

| Contract | Owner of the real implementation | Python definition | Fake |
|---|---|---|---|
| C1 tools | M2 | `tools/registry.py` (real: `tools/grooming.py`, `SqliteToolRegistry`) | `FakeToolRegistry`, `FakeBackend` |
| C2 memory | M3 | `memory/store.py` (real: `memory/sqlite_store.py`, `SqliteMemoryStore`) | `InMemoryMemoryStore` |
| C3 log events | M4 | `observability/logger.py` (real: `observability/jsonl.py`, `JsonlLogger`) | `ListLogger` |
| C4 state | M3 | `core/state.py` (real: `core/state_store.py`, `SqliteStateStore`) | `InMemoryStateStore` |
| C5 model, tokens, clock | M1 | `llm/`, `clock.py` | `FakeLLM`, `HeuristicCounter`, `FrozenClock` |

Wiring lives in `app/bootstrap.py`: `build_app` takes the real `tools`, `state_store`, `memory` and
`logger` and fails with a message that names what is missing; `build_dev_app` builds all of them from
file names (this is what `chat` and `cases run` use).

## C1 Tools

```python
class ToolRegistry(Protocol):
    def specs(self, intent: str | None = None) -> list[ToolSpec]: ...
    def call(self, name: str, args: dict, ctx: CallContext) -> ToolResult: ...
```

`CallContext(customer_id, session_id, session_date, turn_id, step_id, run_id)` is set by the system.
The tool layer takes the customer from the context, never from the arguments: a `customer_id` argument
that differs from the context returns `NOT_OWNED`.

`ToolResult.status` is one of `ok`, `error`, `pending_confirmation`, `already_done`. On `error`,
`error_code` is one of: `SLOT_TAKEN`, `PET_NOT_FOUND`, `NOT_OWNED`, `PAST_DATE`, `CLOSED_DAY`,
`ONE_BOOKING_PER_PET_DAY`, `VACCINATION_REQUIRED`, `DURATION_MISMATCH`, `BOOKING_NOT_FOUND`,
`NOT_UPCOMING`, `INVALID_ARGS`, `UNKNOWN_TOOL`, `CONFIRM_INVALID`, `CONFIRM_EXPIRED`, `TIMEOUT`,
`DB_LOCKED`, `INTERNAL`.

| Tool | Kind | Arguments (required in bold) | `data` on success |
|---|---|---|---|
| `lookup_services` | read | species, size | `services[]` (service_type, name, pet_size, price, currency, duration_minutes), `opening_hours` |
| `list_pets` | read | none | `pets[]` (pet_id, name, species, breed, size, vaccinated) |
| `check_slots` | read | **date**, **service_type**, pet_id or pet_size, groomer, time_window | `date`, `slots[]` (slot_id, date, start, end, groomer), at most 5 |
| `list_bookings` | read | status (`upcoming`, `past`, `cancelled`, `all`), from_date | `bookings[]` (booking_id, pet_id, pet_name, service_type, slot_id, date, start, groomer, status) |
| `book_grooming` | write | **pet_id**, **service_type**, **slot_id** | `booking` |
| `cancel_booking` | write | **booking_id** | `booking` |
| `reschedule_booking` | write | **booking_id**, **new_slot_id** | `booking` |

Slot ids look like `S-20261212-0900-A` (date, start time, first letter of the groomer).

### Two-phase writes (the confirmation gate)

1. A write tool called **without** `confirm_token` validates the request and changes nothing. It returns
   `pending_confirmation` with `data = {pending_action_id, confirm_token, tool, args, summary, expires_at}`.
2. The customer must answer with an explicit yes. Only then does the **conversation manager** call the
   same tool with the same arguments plus `confirm_token`. The model never sees or writes the token:
   the agent strips `confirm_token` and `customer_id` from model-written arguments.
3. The token is bound to customer, tool and arguments (HMAC with `SERVICEMATE_CONFIRM_SECRET`) and
   expires after 10 minutes. A different customer, tool or argument set gives `CONFIRM_INVALID`; a late
   token gives `CONFIRM_EXPIRED`.
4. Executing the same token again returns `already_done` with the original data and changes nothing
   (idempotency). A repeated proposal for something that already exists also returns `already_done`.
5. After `ok` or `already_done` the manager reads the result back with `list_bookings` and only then
   says it is done (`ManagerConfig.read_back`, default on). A failed read-back gives an honest
   "could not verify" reply, never a success claim.

Business rules that the tool layer enforces (and the model cannot bypass): one booking per pet per day,
a valid vaccination record, the centre is closed on Sunday, the service must end by 17:00, no dates in
the past, ownership of pets and bookings, and a free slot at the moment of the write.

## C2 Memory

```python
class MemoryStore(Protocol):
    def propose(self, customer_id, fact) -> Candidate: ...   # nothing is stored yet
    def save(self, candidate_id) -> Fact: ...                # after consent; upsert on (customer, pet, key)
    def discard(self, candidate_id) -> None: ...             # consent refused or unanswered
    def retrieve(self, customer_id, query, budget_tokens) -> list[Fact]: ...
    def list_all(self, customer_id) -> list[Fact]: ...       # exactly what "what do you remember" prints
    def forget(self, customer_id, selector) -> ForgetReport: ...
```

* A fact is stored only after the customer said yes to "shall I remember ...?". The manager keeps the
  candidate in `state.memory_candidates` (with an `asked` flag), asks after the answer to the current
  request, never while a write waits for its confirmation, and discards it when the next message is not
  an answer (no answer means no consent).
* `retrieve` returns the facts that fit `budget_tokens`, most relevant and most important first. It
  only returns this customer's facts.
* `forget` deletes the selected facts and reports what it removed (`ForgetReport.removed`,
  `derived_cleared`, `audit_ok`). The manager then removes the value from every saved session of the
  customer with `StateStore.scrub_customer` (transcript lines, rolling summary, slots, proposals) and
  logs a `forget_audit` event. The forget turn itself is stored as a placeholder, not as text.
* Past bookings are business records and stay; the reply says so.

## C3 Log events

`AuditLogger.event(event_type, **fields)`. The real writer (`JsonlLogger`) adds `seq`, `ts_wall` and
`ts_sim`, replaces `customer_id` by a salted hash, and redacts personal data in the fields named in
`REDACTED_FIELDS` (`text`, `reply`, `user_text`, `tool_args`, `thought`, `drafted`, `key`, `keys`, `errors`,
`warnings`). Modules always emit
the fixed fields `run_id`, `session_id`, `turn_id`, `customer_id` through `BoundLogger`. The full list of
fields, the checker and the manifest are in `docs/log_schema.md`.

| `event_type` | Emitted by | Main fields |
|---|---|---|
| `route_decision` | manager | route, intent, reason, handler, answer, user_text |
| `llm_call` | agents | step_id, purpose, model_id, temperature, max_tokens, prompt_tokens_api, prompt_tokens_est, completion_tokens, latency_ms, cost_usd, within_cap, finish_reason, attempts, usage_reported, text |
| `trim_event` | agents | step_id, purpose, prompt_tokens_est, limit, segments, actions |
| `tool_call` | agents, manager | step_id, tool_name, tool_args, tool_status, error_code, kind, source (`model`, `adaptation`, `workflow`, `confirmation`, `read_back`) |
| `state_change` | manager | from_mode, to_mode, reason |
| `memory_op` | manager | op (`retrieve`, `propose`, `save`, `discard`, `list`, `forget`), fact ids or keys, never values |
| `forget_audit` | manager | ok, removed, sessions_scrubbed, notes |
| `error` | agents, manager | kind (`llm_error`, `budget_overflow`, `token_cap_exceeded`, `illegal_transition`, ...), message |
| `turn_end` | manager | route, intent, stop_reason, mode, llm_calls, tool_calls, prompt_tokens, completion_tokens, reply |
| `validation` | agents | step_id, ok, errors, warnings, repaired |
| `recovery` | agents | step_id, rung (1 repair, 2 re-ask, 3 plain-text rescue, 4 safe reply), outcome |
| `claim_check` | manager | ok, claims, unsupported, action (`pass`, `replace`), enforce, writes, drafted |
| `run_start`, `run_end` | CLI | batch, mode, cases; passed, total |
| `eval_turn`, `eval_case` | evaluation | labels and scores of a turn or a case |

## C4 State

`ConversationState` is persisted after every turn through `StateStore.load(customer_id, session_id)` and
`save(state)`. It holds the mode, intent, slots, missing slots, the pending action, completed actions,
the last error, memory candidates, the rolling summary, the verbatim history, and a per-turn token
ledger. `to_json` and `from_json` are the storage format, so a second process continues exactly where the
first stopped.

Modes and the legal moves (`ALLOWED_TRANSITIONS`; `advance()` walks the shortest legal path and the
manager logs each step as a `state_change`):

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> COLLECTING
    COLLECTING --> READY
    COLLECTING --> IDLE
    READY --> AWAITING_CONFIRM
    READY --> COLLECTING
    READY --> IDLE
    AWAITING_CONFIRM --> EXECUTING: explicit yes
    AWAITING_CONFIRM --> COLLECTING: customer changes a detail
    AWAITING_CONFIRM --> IDLE: no, or expired
    EXECUTING --> DONE: write ok and read back
    EXECUTING --> ERROR: write failed or not verified
    DONE --> IDLE
    ERROR --> IDLE
```

`PendingAction(id, tool, args, summary, token, expires_at, status)`; `status` is `awaiting`, then one of
`confirmed`, `done`, `failed`, `cancelled`, `expired`, `invalidated`. Only an `awaiting` action can be
confirmed. `StateStore.scrub_customer(customer_id, needles)` must remove the needles from every saved
session of that customer and return how many sessions changed.

## C5 Model, tokens and clock

```python
class LLMClient(Protocol):
    def complete(self, messages, *, max_tokens, temperature, response_format=None) -> LLMResult: ...

class TokenCounter(Protocol):
    def count(self, text_or_messages) -> int: ...

class Clock(Protocol):
    def now(self) -> datetime: ...
```

* `LLMResult(text, prompt_tokens, completion_tokens, latency_ms, model_id, finish_reason, cost_usd,
  usage_reported, attempts, raw_usage)`. `prompt_tokens` is what the provider reported (ground truth);
  `usage_reported=False` marks an estimate. Failures raise `LLMError` (`LLMTimeout`, `LLMRateLimited`,
  `LLMBadResponse`) with `status` and `retryable`; the API key never appears in an error text.
* `OpenAICompatClient` (stdlib `urllib`) serves hosted and local models (`LocalClient`, Ollama, llama.cpp
  server, vLLM). It retries 429, 5xx and timeouts with back-off and honours `Retry-After`.
* The limit of the challenge is checked on every call: `prompt_tokens + reply_reserve <= 3000`, logged as
  `within_cap`. `prompt_max` is 2,600 and the packer targets 2,500 (`BudgetSettings`).
* Dates are simulated: `SessionClock(session_date, start_time)` is the simulated date at 09:00 plus real
  elapsed seconds, so a 10 minute confirmation still expires. `FrozenClock` is for tests and has
  `advance(seconds)`.

## Interfaces inside M1 that others plug into

```python
class Agent(Protocol):
    def run(self, req: AgentRequest) -> AgentResult: ...

class PromptBuilder(Protocol):
    def build(self, inp: PromptInput) -> PackedPrompt: ...      # ContextBudgetManager (core/budget.py) in the real wiring

class ClaimVerifier(Protocol):
    def verify(self, reply, trace, state, ctx) -> str: ...      # M4's verifier; the default passes through
```

`ReActAgent` and `BaselineAgent` (plan all tool calls once, execute, word the reply) implement `Agent`.
`ConversationManager.handle_turn(customer_id, session_id, user_text)` returns a `TurnResult` with the
reply, route, stop reason, mode, model and tool call counts, token counts and the tool trace.

### The step the model writes (ReAct)

One JSON object per step, parsed with a deterministic repair for code fences, surrounding prose and
trailing commas:

```json
{"thought": "one short sentence", "action": {"tool": "check_slots", "args": {"date": "2026-12-12"}}}
{"thought": "...", "final": "message to the customer", "slots": {"pet_id": "P-1"}, "missing": ["date"],
 "memory": {"key": "preferred_time", "value": "morning", "kind": "semantic"}}
```

The loop stops on a final answer, a pending confirmation, the step limit (6), the same call twice in a
row, a budget overflow, or two consecutive errors with the same code.
