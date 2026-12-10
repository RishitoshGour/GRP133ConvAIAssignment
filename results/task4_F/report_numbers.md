Report numbers from logs/mem/base_F.jsonl, logs/mem/s2_F.jsonl, logs/mem/recency_F.jsonl, logs/mem/window_F.jsonl

| section | metric | base | s2 | recency | window |
|---|---|---|---|---|---|
| understanding | intent accuracy | 58.3% | 58.3% | 52.8% | 47.2% |
| understanding | intent accuracy, harder cases (A, B) | n/a | n/a | n/a | n/a |
| understanding | intent accuracy, other cases | 58.3% | 58.3% | 52.8% | 47.2% |
| understanding | slot precision | 0.0% | 0.0% | 0.0% | 0.0% |
| understanding | slot recall | 0.0% | 0.0% | 0.0% | 0.0% |
| understanding | slot F1 | 0.0% | 0.0% | 0.0% | 0.0% |
| understanding | clarification precision | 0.0% | 0.0% | 0.0% | 0.0% |
| understanding | clarification recall | n/a | n/a | n/a | n/a |
| actions | tool-call correctness | 33.3% | 0.0% | 0.0% | 0.0% |
| actions | end-state match | 87.5% | 87.5% | 87.5% | 87.5% |
| actions | confirmation compliance | n/a | 100.0% | n/a | n/a |
| actions | duplicate changes | 0 | 0 | 0 | 0 |
| actions | refusal accuracy | 100.0% | 100.0% | 100.0% | 100.0% |
| actions | false success claims drafted by the model | 0.0% | 0.0% | 0.0% | 0.0% |
| actions | false success claims reaching the customer | 0.0% | 0.0% | 0.0% | 0.0% |
| memory | memory correct after a session | 53.3% | 53.3% | 53.3% | 53.3% |
| memory | forget residue | 3 | 6 | 5 | 4 |
| memory | cross-customer leakage | 0 | 0 | 0 | 0 |
| tokens | calls within the 3,000-token cap | 100.0% | 100.0% | 100.0% | 100.0% |
| tokens | tokens per turn, mean | 839 | 956 | 1,036 | 999 |
| tokens | tokens per turn, p95 | 3,458 | 4,005 | 4,825 | 4,690 |
| tokens | prompt tokens per call (P), mean | 784 | 783 | 835 | 827 |
| tokens | prompt tokens per call, max | 1,173 | 1,674 | 1,283 | 1,134 |
| tokens | completion tokens per call (O), mean | 56 | 57 | 53 | 50 |
| tokens | model calls per turn (k) | 1.00 | 1.14 | 1.17 | 1.14 |
| speed | latency per call p50 | 2,986 ms | 3,592 ms | 2,288 ms | 2,230 ms |
| speed | latency per call p95 | 4,477 ms | 4,753 ms | 3,371 ms | 2,881 ms |
| speed | latency per turn p50 | 7,198 ms | 7,950 ms | 6,305 ms | 6,753 ms |
| speed | latency per turn p95 | 17,384 ms | 16,002 ms | 12,271 ms | 11,440 ms |
| cost | cost per 100 turns | $0.00000 | $0.00000 | $0.00000 | $0.00000 |
| checks | model steps failing a check | 57.1% | 52.2% | 60.9% | 63.6% |
| checks | model steps repaired in code | 0.0% | 0.0% | 0.0% | 0.0% |
| checks | rung 1 (repair) fixed | n/a | n/a | n/a | n/a |
| checks | rung 2 (re-ask) fixed | 75.0% | 75.0% | 64.3% | 64.3% |
| checks | rung 3 (plain-text rescue) fixed | 100.0% | 100.0% | 100.0% | 100.0% |
| cases | cases passed, all | 37.5% | 25.0% | 25.0% | 25.0% |
| cases | cases passed, dev | 0.0% | 0.0% | 0.0% | 0.0% |
| cases | cases passed, held out | 50.0% | 33.3% | 33.3% | 33.3% |

cases by category (base)

| category | cases | passed | end state | intent ok / turns |
|---|---|---|---|---|
| F | 8 | 3 | 7 | 21 / 36 |

cases by category (s2)

| category | cases | passed | end state | intent ok / turns |
|---|---|---|---|---|
| F | 8 | 2 | 7 | 21 / 36 |

cases by category (recency)

| category | cases | passed | end state | intent ok / turns |
|---|---|---|---|---|
| F | 8 | 2 | 7 | 19 / 36 |

cases by category (window)

| category | cases | passed | end state | intent ok / turns |
|---|---|---|---|---|
| F | 8 | 2 | 7 | 17 / 36 |
