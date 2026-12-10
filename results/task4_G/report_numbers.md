Report numbers from logs/mem/base_G.jsonl, logs/mem/s2_G.jsonl, logs/mem/recency_G.jsonl, logs/mem/window_G.jsonl

| section | metric | base | s2 | recency | window |
|---|---|---|---|---|---|
| understanding | intent accuracy | 96.6% | 94.8% | 94.8% | 93.1% |
| understanding | intent accuracy, harder cases (A, B) | n/a | n/a | n/a | n/a |
| understanding | intent accuracy, other cases | 96.6% | 94.8% | 94.8% | 93.1% |
| understanding | slot precision | 0.0% | 0.0% | 0.0% | 0.0% |
| understanding | slot recall | 0.0% | 0.0% | 0.0% | 0.0% |
| understanding | slot F1 | 0.0% | 0.0% | 0.0% | 0.0% |
| understanding | clarification precision | 0.0% | 0.0% | 0.0% | n/a |
| understanding | clarification recall | n/a | n/a | n/a | n/a |
| actions | tool-call correctness | 100.0% | 96.2% | 100.0% | 100.0% |
| actions | end-state match | 66.7% | 66.7% | 66.7% | 66.7% |
| actions | confirmation compliance | 100.0% | 100.0% | 100.0% | 100.0% |
| actions | duplicate changes | 0 | 0 | 0 | 0 |
| actions | refusal accuracy | n/a | n/a | n/a | n/a |
| actions | false success claims drafted by the model | 0.0% | 0.0% | 0.0% | 0.0% |
| actions | false success claims reaching the customer | 0.0% | 0.0% | 0.0% | 0.0% |
| memory | memory correct after a session | n/a | n/a | n/a | n/a |
| memory | forget residue | 0 | 0 | 0 | 0 |
| memory | cross-customer leakage | 0 | 0 | 0 | 0 |
| tokens | calls within the 3,000-token cap | 100.0% | 100.0% | 100.0% | 100.0% |
| tokens | tokens per turn, mean | 1,829 | 2,011 | 1,936 | 1,836 |
| tokens | tokens per turn, p95 | 3,991 | 4,649 | 4,681 | 4,007 |
| tokens | prompt tokens per call (P), mean | 1,101 | 1,006 | 1,119 | 1,096 |
| tokens | prompt tokens per call, max | 2,103 | 2,054 | 2,068 | 2,033 |
| tokens | completion tokens per call (O), mean | 77 | 84 | 76 | 75 |
| tokens | model calls per turn (k) | 1.55 | 1.84 | 1.62 | 1.57 |
| speed | latency per call p50 | 4,036 ms | 3,483 ms | 2,922 ms | 2,658 ms |
| speed | latency per call p95 | 5,131 ms | 4,857 ms | 3,971 ms | 3,724 ms |
| speed | latency per turn p50 | 11,674 ms | 8,125 ms | 9,080 ms | 8,078 ms |
| speed | latency per turn p95 | 15,252 ms | 17,017 ms | 10,318 ms | 9,867 ms |
| cost | cost per 100 turns | $0.00000 | $0.00000 | $0.00000 | $0.00000 |
| checks | model steps failing a check | 5.9% | 7.4% | 8.0% | 4.6% |
| checks | model steps repaired in code | 0.0% | 0.0% | 0.0% | 0.0% |
| checks | rung 1 (repair) fixed | n/a | n/a | n/a | n/a |
| checks | rung 2 (re-ask) fixed | 100.0% | 66.7% | 100.0% | 100.0% |
| checks | rung 3 (plain-text rescue) fixed | n/a | 100.0% | n/a | n/a |
| cases | cases passed, all | 33.3% | 16.7% | 16.7% | 16.7% |
| cases | cases passed, dev | 50.0% | 0.0% | 0.0% | 0.0% |
| cases | cases passed, held out | 25.0% | 25.0% | 25.0% | 25.0% |

cases by category (base)

| category | cases | passed | end state | intent ok / turns |
|---|---|---|---|---|
| G | 6 | 2 | 4 | 56 / 58 |

cases by category (s2)

| category | cases | passed | end state | intent ok / turns |
|---|---|---|---|---|
| G | 6 | 1 | 4 | 55 / 58 |

cases by category (recency)

| category | cases | passed | end state | intent ok / turns |
|---|---|---|---|---|
| G | 6 | 1 | 4 | 55 / 58 |

cases by category (window)

| category | cases | passed | end state | intent ok / turns |
|---|---|---|---|---|
| G | 6 | 1 | 4 | 54 / 58 |
