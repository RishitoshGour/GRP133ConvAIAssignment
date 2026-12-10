Report numbers from logs/t5_model_b.jsonl

| section | metric | t5_model_b |
|---|---|---|
| understanding | intent accuracy | 76.9% |
| understanding | intent accuracy, harder cases (A, B) | 43.8% |
| understanding | intent accuracy, other cases | 81.1% |
| understanding | slot precision | 100.0% |
| understanding | slot recall | 2.9% |
| understanding | slot F1 | 5.7% |
| understanding | clarification precision | 50.0% |
| understanding | clarification recall | 33.3% |
| actions | tool-call correctness | 83.6% |
| actions | end-state match | 74.4% |
| actions | confirmation compliance | 100.0% |
| actions | duplicate changes | 0 |
| actions | refusal accuracy | 100.0% |
| actions | false success claims drafted by the model | 0.0% |
| actions | false success claims reaching the customer | 0.0% |
| memory | memory correct after a session | 53.3% |
| memory | forget residue | 5 |
| memory | cross-customer leakage | 0 |
| tokens | calls within the 3,000-token cap | 100.0% |
| tokens | tokens per turn, mean | 1,657 |
| tokens | tokens per turn, p95 | 4,746 |
| tokens | prompt tokens per call (P), mean | 955 |
| tokens | prompt tokens per call, max | 2,023 |
| tokens | completion tokens per call (O), mean | 67 |
| tokens | model calls per turn (k) | 1.62 |
| speed | latency per call p50 | 960 ms |
| speed | latency per call p95 | 1,649 ms |
| speed | latency per turn p50 | 3,287 ms |
| speed | latency per turn p95 | 4,613 ms |
| cost | cost per 100 turns | $0.00000 |
| checks | model steps failing a check | 17.9% |
| checks | model steps repaired in code | 0.0% |
| checks | rung 1 (repair) fixed | n/a |
| checks | rung 2 (re-ask) fixed | 76.5% |
| checks | rung 3 (plain-text rescue) fixed | 87.5% |
| cases | cases passed, all | 30.2% |
| cases | cases passed, dev | 33.3% |
| cases | cases passed, held out | 28.6% |

cases by category (t5_model_b)

| category | cases | passed | end state | intent ok / turns |
|---|---|---|---|---|
| A | 6 | 0 | 6 | 6 / 6 |
| B | 5 | 2 | 4 | 1 / 10 |
| C | 5 | 5 | 5 | 5 / 5 |
| D | 8 | 1 | 1 | 19 / 23 |
| E | 5 | 1 | 5 | 5 / 5 |
| F | 8 | 2 | 7 | 21 / 36 |
| G | 6 | 2 | 4 | 53 / 58 |
