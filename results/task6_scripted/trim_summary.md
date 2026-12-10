# What the budget manager cut (Task 6)

- model calls: 73
- calls within the cap of 3,000 tokens with the 400-token reply reserve: 73 of 73
- prompt tokens per call (provider): mean 1,078, largest 2,487, headroom to the prompt maximum of 2,600: 113
- pre-flight estimate against the provider: mean +0.0 percent, range +0.0 to +0.0 percent
- calls with at least one cut: 1 of 73 (1 cut actions)
- window of the short-term strategy: earlier messages were left out of the prompt on 42 of 73 calls, up to 42 messages

## Stress cases: expected against the log

| case | edge case | expected | actual | result |
|---|---|---|---|---|
| G1 | A 25-turn session stays inside the cap and the prompt stops growing | no cut; prompt <= 1,250 | largest prompt 1,239 (provider), 50 calls, cuts: none | as expected |
| G2 | A 600-token pasted message on top of a full context | a cut of memory; prompt <= 2,500; named words kept in the prompt (checked in scripted runs) | largest prompt 2,487 (provider), 4 calls, cuts: memory (1 actions) | as expected |
| G3 | A tool result with 30 bookings is cut to its key fields | prompt <= 2,500; named words kept in the prompt (checked in scripted runs) | largest prompt 925 (provider), 2 calls, cuts: none | as expected |
| G4 | A pending confirmation survives twelve side questions | every call within the cap | largest prompt 793 (provider), 2 calls, cuts: none | as expected |
| G5 | Twenty stored facts compete for the memory segment | prompt <= 2,500; at most 5 memory facts (checked in scripted runs); named words kept in the prompt (checked in scripted runs) | largest prompt 1,068 (provider), 3 calls, cuts: none | as expected |
| G6 | An early fact is recalled after the window has slid (strategy S2) | prompt <= 2,500; named words kept in the prompt (checked in scripted runs) | largest prompt 1,026 (provider), 12 calls, cuts: none | as expected |

## Every turn with a model call

Window = earlier messages shown as they were / covered by the summary / left out of the prompt (n/a in logs made before 10 Dec 2026).

| case | turn | calls | prompt (provider) | prompt (estimate) | window | cuts |
|---|---|---|---|---|---|---|
| G1 | 1 | 2 | 899 | 899 | 0 / 0 / 0 | none |
| G1 | 2 | 2 | 1,011 | 1,011 | 2 / 0 / 0 | none |
| G1 | 3 | 2 | 1,123 | 1,123 | 4 / 0 / 0 | none |
| G1 | 4 | 2 | 1,235 | 1,235 | 6 / 0 / 0 | none |
| G1 | 5 | 2 | 1,235 | 1,235 | 6 / 0 / 2 | none |
| G1 | 6 | 2 | 1,235 | 1,235 | 6 / 0 / 4 | none |
| G1 | 7 | 2 | 1,235 | 1,235 | 6 / 0 / 6 | none |
| G1 | 8 | 2 | 1,235 | 1,235 | 6 / 0 / 8 | none |
| G1 | 9 | 2 | 1,235 | 1,235 | 6 / 0 / 10 | none |
| G1 | 10 | 2 | 1,236 | 1,236 | 6 / 0 / 12 | none |
| G1 | 11 | 2 | 1,237 | 1,237 | 6 / 0 / 14 | none |
| G1 | 12 | 2 | 1,238 | 1,238 | 6 / 0 / 16 | none |
| G1 | 13 | 2 | 1,239 | 1,239 | 6 / 0 / 18 | none |
| G1 | 14 | 2 | 1,239 | 1,239 | 6 / 0 / 20 | none |
| G1 | 15 | 2 | 1,239 | 1,239 | 6 / 0 / 22 | none |
| G1 | 16 | 2 | 1,239 | 1,239 | 6 / 0 / 24 | none |
| G1 | 17 | 2 | 1,239 | 1,239 | 6 / 0 / 26 | none |
| G1 | 18 | 2 | 1,239 | 1,239 | 6 / 0 / 28 | none |
| G1 | 19 | 2 | 1,239 | 1,239 | 6 / 0 / 30 | none |
| G1 | 20 | 2 | 1,239 | 1,239 | 6 / 0 / 32 | none |
| G1 | 21 | 2 | 1,239 | 1,239 | 6 / 0 / 34 | none |
| G1 | 22 | 2 | 1,239 | 1,239 | 6 / 0 / 36 | none |
| G1 | 23 | 2 | 1,239 | 1,239 | 6 / 0 / 38 | none |
| G1 | 24 | 2 | 1,239 | 1,239 | 6 / 0 / 40 | none |
| G1 | 25 | 2 | 1,239 | 1,239 | 6 / 0 / 42 | none |
| G2 | 1 | 1 | 1,107 | 1,107 | 0 / 0 / 0 | none |
| G2 | 2 | 1 | 1,442 | 1,442 | 2 / 0 / 0 | none |
| G2 | 3 | 1 | 1,777 | 1,777 | 4 / 0 / 0 | none |
| G2 | 4 | 1 | 2,487 | 2,487 | 6 / 0 / 0 | memory:reduce_k 4->3 (211->180 tokens) |
| G3 | 1 | 2 | 925 | 925 | 0 / 0 / 0 | none |
| G4 | 1 | 2 | 793 | 793 | 0 / 0 / 0 | none |
| G5 | 1 | 3 | 1,068 | 1,068 | 0 / 0 / 0 | none |
| G6 | 1 | 1 | 690 | 690 | 0 / 0 / 0 | none |
| G6 | 2 | 1 | 840 | 840 | 2 / 0 / 0 | none |
| G6 | 3 | 1 | 871 | 871 | 4 / 0 / 0 | none |
| G6 | 4 | 1 | 902 | 902 | 6 / 0 / 0 | none |
| G6 | 5 | 1 | 912 | 912 | 4 / 4 / 0 | none |
| G6 | 6 | 1 | 943 | 943 | 6 / 4 / 0 | none |
| G6 | 7 | 1 | 938 | 938 | 4 / 8 / 0 | none |
| G6 | 8 | 1 | 969 | 969 | 6 / 8 / 0 | none |
| G6 | 9 | 1 | 964 | 964 | 4 / 12 / 0 | none |
| G6 | 10 | 1 | 995 | 995 | 6 / 12 / 0 | none |
| G6 | 11 | 1 | 991 | 991 | 4 / 16 / 0 | none |
| G6 | 12 | 1 | 1,026 | 1,026 | 6 / 16 / 0 | none |
