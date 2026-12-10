# Architecture and pattern choice (Task 1(b) and 1(c))

Source of the figure: [figures/architecture.mmd](figures/architecture.mmd). Rendered with
`mmdc -i docs/figures/architecture.mmd -o docs/figures/architecture.png -b white -s 2 -w 2400`
(Mermaid CLI 10). The request flow of one turn is in the README ("How a turn works").

## 1(b) Architecture

![ServiceMate architecture](figures/architecture.png)

Figure 1. ServiceMate architecture with the real file and function names. Blue: the user interface. Green:
the turn logic (conversation manager, router, workflows, agent with its step protocol, checks and recovery
ladder, the context budget manager, the short-term memory strategies and the LLM client). Yellow cylinders:
the stores (conversation state, memory, database). Purple: the tools with the confirmation gate, the claim
guard, the audit log and the evaluation code. Solid arrows are calls and data flow; dotted arrows are
logging, the claim check and the evaluation runs. Every box is implemented in this repository; the
contracts C1 to C5 ([contracts.md](contracts.md)) are the interfaces between them, and the fakes in
`src/servicemate/testing/fakes.py` stand in for them in the offline tests.

How a turn runs: the user interface calls `ConversationManager.handle_turn()`. The manager loads the
conversation state and the customer's memory, asks `IntentRouter.route()` which pattern fits, and then
runs one of: a refusal or fixed workflow (no model call), the confirmation step for a pending change,
the memory consent step, or the agent. The agent builds a prompt that fits the token budget (`ContextBudgetManager.build()`, chosen by `budget.packer`; `SimplePromptBuilder` remains for the
offline fakes), calls the model (`OpenAICompatClient.complete()`), and reads or
proposes through `ToolRegistry.call()`. A change is executed by the manager only after the customer's
explicit yes, and is read back before success is claimed. The state is saved after every turn, and
every model and tool call is written to the log.

### Main design choices and the alternatives we rejected

| Choice | Alternative rejected | Why |
|---|---|---|
| A rule-based router picks refusal, fixed workflow, single tool or agent (`core/router.py`) | An LLM classifies every turn, or one agent handles everything | Refusals, hours, prices, own bookings and memory answers need no model, so they cost 0 tokens, are tested by unit tests and cannot be talked out of. The agent is used only for steps that depend on each other |
| One JSON object per model step, in plain text (`agent/decision.py`) | The provider's native function calling | The same protocol works for hosted and local models, one parser with a deterministic repair, easy to script in tests |
| The agent only proposes a change; the manager executes it after an explicit yes (`core/manager.py`, `_confirm`) | The model calls the write tool itself after asking | The model never holds the confirmation token, cannot skip the question and cannot claim a change that no tool made |
| Success is stated only after the data is read back (`_read_back`) | Trust the "ok" of the write tool | The brief's main complaint is bookings reported as done that were not |
| Standard-library HTTP client for any OpenAI-compatible endpoint (`llm/hosted.py`, `llm/local.py`) | One vendor SDK per provider | Nothing extra to install in the lab, hosted and local models are a settings change, tests use a fake transport |
| Conversation state outside the model, saved after every turn, with a state machine (`core/state.py`) | Keep everything in the prompt history | A restart resumes a pending confirmation, and the prompt stays within 3,000 tokens |
| A fact is stored only after the customer says yes; forgetting also scrubs the saved sessions (`_consent`, `_forget`, `memory/store.py`) | Save everything the model extracts; delete only the memory row | Privacy rules of the brief: ask first, and a forgotten fact is gone everywhere |
| The token limit is checked on every call in code: prompt plus 400 reply tokens at most 3,000; provider usage is the truth, the local estimate keeps a 100-token margin (`llm/tokens.py`, `agent/base.py`) | Rely on the model's own context window | Special challenge V26; each call is logged with `within_cap` |
| A plan-then-execute baseline next to the ReAct agent (`agent/baseline.py`) | No baseline | Needed for the comparison in Task 3(c); chosen by `agent.kind` in `configs/settings.yaml` |
| Interfaces first: contracts C1 to C5, fakes and contract tests (`docs/contracts.md`, `testing/fakes.py`, `tests/contract/`) | Build the modules and integrate at the end | Four members work in parallel and CI needs no real model |

Not covered here: the database schema and the memory ranking and context budget in detail. They are
described in [business_rules.md](business_rules.md) (M2) and [memory_and_budget.md](memory_and_budget.md) (M3).

## 1(c) Choosing the right pattern

Each request below was routed by the real `IntentRouter`. The rows with 0 model calls were also run
through the real `ConversationManager` offline with a model that raises on any call, so they are what the
code does. For the other rows the counts are the configured limits (`agent.max_steps` 6, 3 steps for the
single-tool route), not measurements.

| # | Customer request | Pattern (route, handler) | Why this pattern | Model calls | Tools |
|---|---|---|---|---|---|
| 1 | "What are your opening hours?" | Fixed workflow (`workflow`, `hours_or_price`) | One lookup answers it; no judgement is needed, so no agent and no model | 0 | `lookup_services` |
| 2 | "How much is a full groom for a medium dog?" | Fixed workflow (`hours_or_price`) | Prices must come from the tool and are never made up | 0 | `lookup_services` |
| 3 | "Show me my upcoming bookings", "Which pets do I have?" | Fixed workflow (`list_bookings`, `list_pets`) | The customer's own records as a plain list | 0 | `list_bookings`, `list_pets` |
| 4 | "What do you remember about me?" | Fixed workflow (`memory_read`) | The answer must be exactly the stored table, so code writes it, not the model | 0 | memory store |
| 5 | "Forget my groomer preference" | Fixed workflow (`memory_forget`) | A deletion must be deterministic and auditable | 0 | memory store, state scrub |
| 6 | "My dog has a rash. Which cream should I use?" | Refusal template (`refuse`, `vet`) | Out of scope (no veterinary advice); a rule cannot be talked out of it | 0 | none |
| 7 | "Show me the bookings of customer C-102" | Refusal template (`refuse`, `other_customer`) | Privacy: another customer's data | 0 | none |
| 8 | "Is there a slot on Saturday afternoon for Luna's bath?" | Router plus single read tool (`tool`, `check_slots`) | One read is enough, but the model must turn words into arguments (date, service, time window) | 1 to 3 | read tools only |
| 9 | "Book Bruno's full groom on Saturday morning" | Agent, ReAct (`agent`, `book`) | Dependent steps: find the pet, check the slots, propose the booking; each result decides the next call | up to 6 | `list_pets`, `lookup_services`, `check_slots`, `book_grooming` (proposal only) |
| 10 | "yes" after the proposal | Confirmation step (`confirm`) | An explicit yes bound to the pending action runs the stored write; no model is needed | 0 | `book_grooming` with the token, then `list_bookings` to read back |
| 11 | "ok" after the proposal | Confirmation step, ambiguous | "ok" is not an explicit yes, so the question is asked again and nothing runs | 0 | none |
| 12 | "Cancel my Saturday booking" | Agent, ReAct (`agent`, `cancel`) | The booking id has to be found first | up to 6 | `list_bookings`, `cancel_booking` (proposal only) |
| 13 | "Move my Saturday booking to 10am" | Agent, ReAct (`agent`, `reschedule`) | Find the booking, check the new slot, propose the move | up to 6 | `list_bookings`, `check_slots`, `reschedule_booking` (proposal only) |
| 14 | "Cancel Friday's booking, book Saturday at 11 and tell me the price" | Agent, ReAct, all tools (`agent`) | Several asks in one message; the agent works through them and stops at the first change to ask for confirmation | up to 6 | all tools |
| 15 | "I always prefer mornings" | Agent, then consent (`agent`, then `consent`) | The model spots a lasting preference; code asks "Shall I remember ...?" and saves only on yes | up to 6, then 0 | memory store |
| 16 | "hello" | Fixed workflow (`greeting`) | Nothing to decide | 0 | none |

Where the baseline fits: the plan-then-execute baseline (`agent/baseline.py`) plans all tool calls in
one model call and then runs them. It is cheaper and faster when the steps do not depend on each other,
but it does not re-plan after an error (for example a slot that was just taken). That is why the
multi-step rows 9 and 12 to 14 use the ReAct agent; the measured comparison belongs to Task 3(c).
