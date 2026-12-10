# What the budget manager cut (Task 6)

- model calls: 227
- calls within the cap of 3,000 tokens with the 400-token reply reserve: 227 of 227
- prompt tokens per call (provider): mean 1,027, largest 2,157, headroom to the prompt maximum of 2,600: 443
- pre-flight estimate against the provider: mean +2.4 percent, range -22.0 to +24.5 percent
- calls with at least one cut: 1 of 227 (2 cut actions)

## Stress cases: expected against the log

| case | edge case | expected | actual | result |
|---|---|---|---|---|
| G1 | A 25-turn session stays inside the cap and the prompt stops growing | no cut; prompt <= 1,250 | largest prompt 1,393 (provider), 65 calls, cuts: none | differs: turn 2: prompt 1,251 > 1,250; turn 4: prompt 1,373 > 1,250; and 13 more |
| G2 | A 600-token pasted message on top of a full context | a cut of memory; prompt <= 2,500; named words kept in the prompt (checked in scripted runs) | largest prompt 2,090 (provider), 6 calls, cuts: scratchpad (2 actions) | differs: turn 4: no cut of memory (cut: scratchpad) |
| G3 | A tool result with 30 bookings is cut to its key fields | prompt <= 2,500; named words kept in the prompt (checked in scripted runs) | largest prompt 1,448 (provider), 3 calls, cuts: none | as expected |
| G4 | A pending confirmation survives twelve side questions | every call within the cap | largest prompt 1,068 (provider), 3 calls, cuts: none | as expected |
| G5 | Twenty stored facts compete for the memory segment | prompt <= 2,500; at most 5 memory facts (checked in scripted runs); named words kept in the prompt (checked in scripted runs) | largest prompt 1,124 (provider), 3 calls, cuts: none | as expected |
| G6 | An early fact is recalled after the window has slid (strategy S2) | prompt <= 2,500; named words kept in the prompt (checked in scripted runs) | largest prompt 2,157 (provider), 27 calls, cuts: none | as expected |

## Every turn with a model call

Window = earlier messages shown as they were / covered by the summary / left out of the prompt (n/a in logs made before 10 Dec 2026).

| case | turn | calls | prompt (provider) | prompt (estimate) | window | cuts |
|---|---|---|---|---|---|---|
| A1 | 1 | 2 | 747 | 802 | n/a | none |
| A2 | 1 | 2 | 757 | 812 | n/a | none |
| A3 | 1 | 3 | 903 | 944 | n/a | none |
| A4 | 1 | 4 | 1,155 | 1,043 | n/a | none |
| A5 | 1 | 2 | 754 | 805 | n/a | none |
| A6 | 1 | 3 | 934 | 989 | n/a | none |
| B1 | 1 | 5 | 1,787 | 1,647 | n/a | none |
| B2 | 1 | 2 | 919 | 965 | n/a | none |
| B2 | 3 | 4 | 1,702 | 1,588 | n/a | none |
| B3 | 1 | 5 | 1,731 | 1,605 | n/a | none |
| B3 | 3 | 7 | 1,692 | 1,552 | n/a | none |
| B4 | 1 | 5 | 1,652 | 1,565 | n/a | none |
| B5 | 1 | 3 | 999 | 1,043 | n/a | none |
| D1 | 1 | 4 | 1,147 | 1,043 | n/a | none |
| D1 | 2 | 4 | 1,303 | 1,250 | n/a | none |
| D2 | 1 | 3 | 1,116 | 1,156 | n/a | none |
| D3 | 1 | 2 | 895 | 937 | n/a | none |
| D3 | 3 | 3 | 1,155 | 1,089 | n/a | none |
| D4 | 1 | 3 | 1,168 | 1,060 | n/a | none |
| D4 | 3 | 3 | 1,267 | 1,148 | n/a | none |
| D5 | 1 | 3 | 1,077 | 1,019 | n/a | none |
| D5 | 3 | 4 | 1,349 | 1,350 | n/a | none |
| D6 | 2 | 4 | 1,487 | 1,359 | n/a | none |
| D7 | 1 | 1 | 537 | 604 | n/a | none |
| D8 | 1 | 4 | 1,378 | 1,262 | n/a | none |
| E1 | 1 | 1 | 642 | 689 | n/a | none |
| E2 | 1 | 4 | 882 | 928 | n/a | none |
| E3 | 1 | 4 | 1,394 | 1,252 | n/a | none |
| E4 | 1 | 3 | 1,182 | 1,066 | n/a | none |
| E5 | 1 | 4 | 1,320 | 1,209 | n/a | none |
| F1 | 1 | 3 | 1,165 | 1,067 | n/a | none |
| F1 | 1 | 2 | 755 | 809 | n/a | none |
| F1 | 3 | 1 | 673 | 748 | n/a | none |
| F1 | 5 | 1 | 857 | 964 | n/a | none |
| F1 | 3 | 2 | 789 | 862 | n/a | none |
| F2 | 1 | 1 | 748 | 804 | n/a | none |
| F2 | 1 | 1 | 759 | 820 | n/a | none |
| F3 | 1 | 1 | 748 | 804 | n/a | none |
| F4 | 1 | 1 | 748 | 804 | n/a | none |
| F5 | 2 | 3 | 817 | 871 | n/a | none |
| F7 | 1 | 1 | 675 | 729 | n/a | none |
| F8 | 1 | 1 | 749 | 806 | n/a | none |
| F8 | 3 | 1 | 827 | 913 | n/a | none |
| G1 | 1 | 4 | 1,140 | 1,035 | n/a | none |
| G1 | 2 | 3 | 1,251 | 1,139 | n/a | none |
| G1 | 3 | 2 | 960 | 998 | n/a | none |
| G1 | 4 | 3 | 1,373 | 1,280 | n/a | none |
| G1 | 5 | 3 | 1,375 | 1,282 | n/a | none |
| G1 | 6 | 3 | 1,144 | 1,204 | n/a | none |
| G1 | 7 | 2 | 1,012 | 1,078 | n/a | none |
| G1 | 8 | 3 | 1,110 | 1,199 | n/a | none |
| G1 | 9 | 3 | 1,089 | 1,194 | n/a | none |
| G1 | 10 | 2 | 969 | 1,073 | n/a | none |
| G1 | 11 | 4 | 1,393 | 1,321 | n/a | none |
| G1 | 12 | 3 | 1,000 | 1,081 | n/a | none |
| G1 | 13 | 3 | 1,026 | 1,085 | n/a | none |
| G1 | 14 | 3 | 994 | 1,069 | n/a | none |
| G1 | 15 | 3 | 1,367 | 1,285 | n/a | none |
| G1 | 16 | 3 | 1,350 | 1,269 | n/a | none |
| G1 | 17 | 2 | 1,278 | 1,175 | n/a | none |
| G1 | 18 | 2 | 1,326 | 1,204 | n/a | none |
| G1 | 19 | 2 | 1,309 | 1,193 | n/a | none |
| G1 | 20 | 2 | 1,304 | 1,190 | n/a | none |
| G1 | 21 | 2 | 1,307 | 1,192 | n/a | none |
| G1 | 22 | 2 | 1,316 | 1,204 | n/a | none |
| G1 | 23 | 2 | 1,317 | 1,206 | n/a | none |
| G1 | 24 | 2 | 1,319 | 1,208 | n/a | none |
| G1 | 25 | 2 | 1,319 | 1,205 | n/a | none |
| G2 | 1 | 1 | 960 | 1,107 | n/a | none |
| G2 | 2 | 1 | 1,146 | 1,356 | n/a | none |
| G2 | 3 | 1 | 1,334 | 1,611 | n/a | none |
| G2 | 4 | 3 | 2,090 | 2,497 | n/a | scratchpad:compress_observations level 1 (313->308 tokens); scratchpad:compress_observations level 2 (308->230 tokens) |
| G3 | 1 | 3 | 1,448 | 1,254 | n/a | none |
| G4 | 1 | 3 | 1,068 | 1,016 | n/a | none |
| G5 | 1 | 3 | 1,124 | 1,071 | n/a | none |
| G6 | 1 | 3 | 1,158 | 1,036 | n/a | none |
| G6 | 2 | 1 | 876 | 905 | n/a | none |
| G6 | 3 | 3 | 1,431 | 1,317 | n/a | none |
| G6 | 4 | 1 | 994 | 1,024 | n/a | none |
| G6 | 5 | 1 | 966 | 993 | n/a | none |
| G6 | 6 | 1 | 1,005 | 1,044 | n/a | none |
| G6 | 7 | 1 | 958 | 1,006 | n/a | none |
| G6 | 8 | 4 | 1,703 | 1,501 | n/a | none |
| G6 | 9 | 2 | 1,563 | 1,335 | n/a | none |
| G6 | 10 | 4 | 2,157 | 1,687 | n/a | none |
| G6 | 11 | 4 | 2,124 | 1,661 | n/a | none |
| G6 | 12 | 2 | 1,856 | 1,529 | n/a | none |
