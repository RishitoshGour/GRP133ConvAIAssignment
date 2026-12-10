# Task 5: Model, cost and reliability

All numbers come from the logs of the final runs (43 test cases, categories A to G), measured in Prayogshala on 8 to 9 Dec 2026:

| Run                        | Log                           | Config                                |
| -------------------------- | ----------------------------- | ------------------------------------- |
| Model A, optimisations on  | `logs/t5_model_a.jsonl`       | `configs/settings_model_a.yaml`       |
| Model B, optimisations on  | `logs/t5_model_b.jsonl`       | `configs/settings_model_b.yaml`       |
| Model B, optimisations off | `logs/t5_model_b_noopt.jsonl` | `configs/settings_model_b_noopt.yaml` |

Tables made with `python -m servicemate eval report` (folders `results/task5_compare`, `results/task5_opt`).

## 5(a) Model comparison

|          | Model A                                                                           | Model B                                                                    |
| -------- | --------------------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| Model    | `gemini-3.5-flash-lite` (hosted, Google AI Studio, OpenAI-compatible endpoint)    | `qwen2.5:14b-instruct` (local, Ollama 0.40.21, Q4_K_M, RTX PRO 4500 32 GB) |
| Settings | temperature 0, `json_mode: true`, `reasoning_effort: low`, retries 4, backoff 3 s | temperature 0, `json_mode: true`, retries 1                                |

### Why these measures

- **Quality:** cases passed (whole case right, end state included), end-state match, forget residue, and model steps failing a check. These are the outcomes a customer feels: a correct booking, and nothing left behind after "forget".
- **Speed:** latency per **turn** (p50 and p95), because a customer waits for the whole turn, not one call. p95 shows the worst waits.
- **Cost:** measured tokens x list price per turn. Local cost is GPU time, not tokens.
- **Safety (must be 100%):** confirmation compliance, refusal accuracy, duplicate changes, false success claims.

### Results

| Measure                                       | Gemini Flash-Lite | Qwen 14B                |
| --------------------------------------------- | ----------------- | ----------------------- |
| Cases passed, all 43                          | **51.2%**         | 30.2%                   |
| Cases passed, held-out                        | **60.7%**         | 28.6%                   |
| End-state match                               | **88.4%**         | 74.4%                   |
| Tool-call correctness                         | 83.6%             | 83.6%                   |
| Confirmation compliance / refusal accuracy    | 100% / 100%       | 100% / 100%             |
| Duplicate changes / false success to customer | 0 / 0%            | 0 / 0%                  |
| Forget residue                                | **0**             | 5                       |
| Model steps failing a check                   | **8.7%**          | 17.9%                   |
| Tokens per turn, mean                         | 1,821             | 1,657                   |
| Model calls per turn (k)                      | 1.59              | 1.62                    |
| Latency per turn p50 / p95                    | 11.4 s / 36.8 s   | **3.3 s / 4.6 s**       |
| API cost per 100 turns                        | $0.097            | $0 (GPU rental instead) |
| Calls within the 3,000-token cap              | 100%              | 100%                    |

Both models kept every safety rule. They differ in task quality and speed:

- Qwen 14B made date errors ("Saturday" booked as Thursday 10 Dec instead of Saturday 12 Dec) and left 5 traces of forgotten facts. Gemini left none, so the residue comes from the model and not from the memory code.
- Gemini was slower and less predictable. On 8 Dec the free tier returned many `503 ServiceUnavailable` errors. Retries, backoff and the recovery ladder handled them, and no false success was ever claimed.

**Recommendation: Gemini 3.5 Flash-Lite.** It completes about 1.7 times more cases correctly, with no forget residue, at about $0.001 per turn. Qwen 14B is the fallback when latency or keeping data on premises matters more than accuracy.

### Choices made on the way (evidence)

- **Qwen 7B rejected.** Its smoke test failed: it broke the step protocol and asked the customer for details it could look up with a tool. It was replaced by 14B, which passed.
- **Gemini `reasoning_effort` set to `low`.** With `minimal`, some tool steps came back empty with `finish_reason: malformed_response`. We tested json_mode (true/false) against reasoning (minimal/low/none) on case D1. `low` gave 6 of 6 clean steps in both JSON modes, and `none` is rejected by this model (HTTP 400).
- **Retries 2 -> 4, backoff 1 -> 3 s, timeout 60 -> 90 s.** This was needed for the 503 errors.

## 5(b) Optimisation

There are two optimisations, both switched in `configs/settings.yaml`:

- **fast path:** refusals, opening hours, prices, "my bookings" and small talk are answered in code, with no model call
- **tool pruning:** the agent sees only the tools of the request's intent

Measured on model B, all 43 cases, on against off:

| Measure                       | On        | Off   | Change      |
| ----------------------------- | --------- | ----- | ----------- |
| Tokens per turn, mean         | **1,657** | 2,082 | **-20.4%**  |
| Tokens per turn, p95          | **4,746** | 5,352 | -11.3%      |
| Prompt tokens per call, mean  | **955**   | 1,043 | -8.4%       |
| Model calls per turn (k)      | **1.62**  | 1.87  | -13.4%      |
| Latency per turn, p95         | **4.6 s** | 5.2 s | -12.0%      |
| Cases passed                  | **30.2%** | 25.6% | +4.6 points |
| Out-of-scope cases (C) passed | **5 / 5** | 2 / 5 |             |

Quality did not drop; the gain of 2 cases (13 against 11 of 43) is within the noise of one run. With the optimisations off, the long-session case G1 went over its per-turn prompt limit on most turns (up to 1,680 tokens against 1,250), because every tool description is sent every time.

## 5(c) Monthly cost

**Assumed workload:** a grooming chain with 5 branches and about 200 chats per branch per day, which gives 1,000 sessions/day. Our test sessions average about 8 turns. 30 days x 1,000 x 8 = **240,000 turns per month**.

**Price:** Gemini 3.5 Flash-Lite paid tier, $0.30 per 1M input tokens and $2.50 per 1M output tokens; Google bills hidden thinking tokens as output. Checked on the provider's price page on 8 Dec 2026. Our runs used the free tier, so the actual bill was $0; the table is what the company would pay on the paid tier. The O below does not include thinking tokens: the client of the run of 8 Dec did not count them (decision D20), so the cost of that run is a lower bound.

Cost per turn = k x (P x price_in + O x price_out).

|                                            | k    | P     | O   | Cost per turn | Per month (240,000 turns)  |
| ------------------------------------------ | ---- | ----- | --- | ------------- | -------------------------- |
| After (optimisations on, Gemini, measured) | 1.59 | 1,027 | 120 | $0.000967     | **about $232**             |
| Before (optimisations off, estimated)      |      |       |     | $0.001187     | **about $285**             |
| Saving                                     |      |       |     |               | **about $53 / month (-18.6%)** |
| After, upper bound: every step uses its full 300 tokens (thinking included) | 1.59 | 1,027 | 300 | $0.001682 | **about $404** |

"Before" is estimated: the Gemini "after" cost is multiplied by the on/off cost ratio measured on model B (1.228 at Gemini prices). We did not repeat the Gemini run with the optimisations off, because of the provider errors on the free tier. This is an assumption.

The upper bound is arithmetic, not a measurement: every Gemini step is capped at 300 tokens including the hidden thinking (`agent.max_tokens` in `configs/settings_model_a.yaml`), so O is at most 300, and 1.59 x (1,027 x 0.30 + 300 x 2.50) / 1,000,000 = $0.001682 per turn, 240,000 x $0.001682 = about $404 a month. The true cost of the 8 Dec run lies between $232 and about $404.

**Local model (Qwen 2.5 14B on one RTX PRO 4500, 32 GB).** A local model has no token price. It costs the GPU rental for every hour it is running, whatever the number of tokens. Price: RunPod on-demand, $0.72 per GPU-hour (runpod.io, checked 9 Dec 2026).

| Option                                            | GPU hours per month | Cost per month | Capacity (turns per month) | Enough for 240,000?        |
| ------------------------------------------------- | ------------------- | -------------- | -------------------------- | -------------------------- |
| One GPU, 24/7                                     | 730                 | **about $526** | about 796,000              | Yes, about 30% busy        |
| One GPU, opening hours only (Mon-Sat 09:00-17:00) | 208                 | about $150     | about 227,000              | No, peak times would queue |

Capacity is the measured latency per turn (p50 3.3 s, from `logs/t5_model_b.jsonl`) turned into about 1,090 turns per GPU-hour, with one request handled at a time (Ollama default).

**Break-even.** The GPU costs the same at any volume, while Gemini's cost grows with the number of turns. At Gemini's measured cost per turn ($0.000967), the local GPU only becomes cheaper above about 544,000 turns a month; at the upper bound ($0.001682) above about 312,000. At our 240,000 turns, Gemini is cheaper even at the upper bound (about $404 against $526) and passes 1.7 times more cases (5(a)), so we recommend Gemini. The local model makes sense only if customer data must stay on our own machine, or if the volume grows by more than about 1.3 times (upper bound) to 2.3 times (measured).

_Decision D20: the run of 8 Dec is the final run of the report, so these figures are not updated. Its thinking tokens stay uncounted; the true cost lies between the measured figure and the upper bound above._

## Problems solved

1. **Gemini empty steps:** the log showed `malformed_response`. A json_mode x reasoning_effort test chose `low`.
2. **Gemini 503 overload on the free tier:** more retries and longer backoff. The AI Studio usage page confirms the errors were 503s.
3. **Local 7B model too weak for the tool protocol:** the smoke test showed it, so we moved to 14B.
