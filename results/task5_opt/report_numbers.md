Report numbers from logs/t5_model_b.jsonl, logs/t5_model_b_noopt.jsonl

| section | metric | b_opt_on | b_opt_off |
|---|---|---|---|
| understanding | intent accuracy | 76.9% | 47.6% |
| understanding | intent accuracy, harder cases (A, B) | 43.8% | 56.2% |
| understanding | intent accuracy, other cases | 81.1% | 46.5% |
| understanding | slot precision | 100.0% | 36.4% |
| understanding | slot recall | 2.9% | 7.8% |
| understanding | slot F1 | 5.7% | 12.8% |
| understanding | clarification precision | 50.0% | 20.0% |
| understanding | clarification recall | 33.3% | 16.7% |
| actions | tool-call correctness | 83.6% | 85.1% |
| actions | end-state match | 74.4% | 74.4% |
| actions | confirmation compliance | 100.0% | 100.0% |
| actions | duplicate changes | 0 | 0 |
| actions | refusal accuracy | 100.0% | 0.0% |
| actions | false success claims drafted by the model | 0.0% | 0.0% |
| actions | false success claims reaching the customer | 0.0% | 0.0% |
| memory | memory correct after a session | 53.3% | 53.3% |
| memory | forget residue | 5 | 8 |
| memory | cross-customer leakage | 0 | 0 |
| tokens | calls within the 3,000-token cap | 100.0% | 100.0% |
| tokens | tokens per turn, mean | 1,657 | 2,082 |
| tokens | tokens per turn, p95 | 4,746 | 5,352 |
| tokens | prompt tokens per call (P), mean | 955 | 1,043 |
| tokens | prompt tokens per call, max | 2,023 | 2,018 |
| tokens | completion tokens per call (O), mean | 67 | 68 |
| tokens | model calls per turn (k) | 1.62 | 1.87 |
| speed | latency per call p50 | 960 ms | 959 ms |
| speed | latency per call p95 | 1,649 ms | 1,632 ms |
| speed | latency per turn p50 | 3,287 ms | 3,021 ms |
| speed | latency per turn p95 | 4,613 ms | 5,244 ms |
| cost | cost per 100 turns | $0.00000 | $0.00000 |
| checks | model steps failing a check | 17.9% | 16.2% |
| checks | model steps repaired in code | 0.0% | 0.0% |
| checks | rung 1 (repair) fixed | n/a | n/a |
| checks | rung 2 (re-ask) fixed | 76.5% | 94.6% |
| checks | rung 3 (plain-text rescue) fixed | 87.5% | 100.0% |
| cases | cases passed, all | 30.2% | 25.6% |
| cases | cases passed, dev | 33.3% | 33.3% |
| cases | cases passed, held out | 28.6% | 21.4% |

cases by category (b_opt_on)

| category | cases | passed | end state | intent ok / turns |
|---|---|---|---|---|
| A | 6 | 0 | 6 | 6 / 6 |
| B | 5 | 2 | 4 | 1 / 10 |
| C | 5 | 5 | 5 | 5 / 5 |
| D | 8 | 1 | 1 | 19 / 23 |
| E | 5 | 1 | 5 | 5 / 5 |
| F | 8 | 2 | 7 | 21 / 36 |
| G | 6 | 2 | 4 | 53 / 58 |

cases by category (b_opt_off)

| category | cases | passed | end state | intent ok / turns |
|---|---|---|---|---|
| A | 6 | 0 | 6 | 6 / 6 |
| B | 5 | 2 | 4 | 3 / 10 |
| C | 5 | 2 | 5 | 0 / 5 |
| D | 8 | 1 | 1 | 18 / 23 |
| E | 5 | 1 | 5 | 5 / 5 |
| F | 8 | 3 | 7 | 18 / 36 |
| G | 6 | 2 | 4 | 18 / 58 |
