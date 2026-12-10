Report numbers from logs/t5_model_a.jsonl, logs/t5_model_b.jsonl

| section | metric | gemini_flash_lite | qwen14b_local |
|---|---|---|---|
| understanding | intent accuracy | 86.7% | 76.9% |
| understanding | intent accuracy, harder cases (A, B) | 87.5% | 43.8% |
| understanding | intent accuracy, other cases | 86.6% | 81.1% |
| understanding | slot precision | 29.0% | 100.0% |
| understanding | slot recall | 91.3% | 2.9% |
| understanding | slot F1 | 44.0% | 5.7% |
| understanding | clarification precision | 38.5% | 50.0% |
| understanding | clarification recall | 83.3% | 33.3% |
| actions | tool-call correctness | 83.6% | 83.6% |
| actions | end-state match | 88.4% | 74.4% |
| actions | confirmation compliance | 100.0% | 100.0% |
| actions | duplicate changes | 0 | 0 |
| actions | refusal accuracy | 100.0% | 100.0% |
| actions | false success claims drafted by the model | 0.0% | 0.0% |
| actions | false success claims reaching the customer | 0.0% | 0.0% |
| memory | memory correct after a session | 53.3% | 53.3% |
| memory | forget residue | 0 | 5 |
| memory | cross-customer leakage | 0 | 0 |
| tokens | calls within the 3,000-token cap | 100.0% | 100.0% |
| tokens | tokens per turn, mean | 1,821 | 1,657 |
| tokens | tokens per turn, p95 | 6,082 | 4,746 |
| tokens | prompt tokens per call (P), mean | 1,027 | 955 |
| tokens | prompt tokens per call, max | 2,157 | 2,023 |
| tokens | completion tokens per call (O), mean | 120 | 67 |
| tokens | model calls per turn (k) | 1.59 | 1.62 |
| speed | latency per call p50 | 4,409 ms | 960 ms |
| speed | latency per call p95 | 13,798 ms | 1,649 ms |
| speed | latency per turn p50 | 11,361 ms | 3,287 ms |
| speed | latency per turn p95 | 36,843 ms | 4,613 ms |
| cost | cost per 100 turns | $0.09668 | $0.00000 |
| checks | model steps failing a check | 8.7% | 17.9% |
| checks | model steps repaired in code | 0.0% | 0.0% |
| checks | rung 1 (repair) fixed | n/a | n/a |
| checks | rung 2 (re-ask) fixed | 83.3% | 76.5% |
| checks | rung 3 (plain-text rescue) fixed | 100.0% | 87.5% |
| cases | cases passed, all | 51.2% | 30.2% |
| cases | cases passed, dev | 33.3% | 33.3% |
| cases | cases passed, held out | 60.7% | 28.6% |

cases by category (gemini_flash_lite)

| category | cases | passed | end state | intent ok / turns |
|---|---|---|---|---|
| A | 6 | 2 | 6 | 6 / 6 |
| B | 5 | 2 | 5 | 8 / 10 |
| C | 5 | 5 | 5 | 5 / 5 |
| D | 8 | 4 | 4 | 19 / 23 |
| E | 5 | 1 | 5 | 5 / 5 |
| F | 8 | 5 | 7 | 33 / 36 |
| G | 6 | 3 | 6 | 48 / 58 |

cases by category (qwen14b_local)

| category | cases | passed | end state | intent ok / turns |
|---|---|---|---|---|
| A | 6 | 0 | 6 | 6 / 6 |
| B | 5 | 2 | 4 | 1 / 10 |
| C | 5 | 5 | 5 | 5 / 5 |
| D | 8 | 1 | 1 | 19 / 23 |
| E | 5 | 1 | 5 | 5 / 5 |
| F | 8 | 2 | 7 | 21 / 36 |
| G | 6 | 2 | 4 | 53 / 58 |
