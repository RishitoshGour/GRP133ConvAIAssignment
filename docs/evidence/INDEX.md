# Evidence screenshots: ServiceMate, Group 133 (V26)

All screenshots were taken in BITS Prayogshala (JupyterLab on RunPod) on 8 and 9 Dec 2026.
The file name prefix gives the task the screenshot supports.

| File                                | Shows                                                                                                                     | Report section             |
| ----------------------------------- | ------------------------------------------------------------------------------------------------------------------------- | -------------------------- |
| 00_lab_setup_smoke_qwen14b_day2.png | Day 2 setup in the lab; smoke test of the local model passes                                                              | proof of lab use           |
| 1d_lifecycle_trace.png              | Lifecycle of one booking request (understand, plan and act, observe, respond) with tokens per step; names logged as [PET] | 1(d), 4(d)                 |
| 4c_forget.png                       | Full chat: confirmation, restart, consent before saving, memory in a later session, forget, then "nothing saved"          | 4(c), 4(d), 3(d)           |
| 2a_2b_prompts_v1_v2_fewshot.png     | Prompt v1 against v2, zero-shot against 3 examples                                                                        | 2(a), 2(b)                 |
| 2b_probe_and_2c_ladder_offline.png  | Understanding probe (intent accuracy, slot F1, clarification) and the offline recovery ladder (13 broken outputs)         | 2(b), 2(c)                 |
| 2c_recovery_ladder_rungs_live.png   | Recovery ladder stopped at rung 1, 2, 3 and 4, with the real model                                                        | 2(c)                       |
| 2d_temperature.png                  | Temperature 0.0, 0.3 and 0.7                                                                                              | 2(d)                       |
| 2d_reasoning_effort_test.png        | Gemini json_mode against reasoning_effort test; minimal gives malformed_response, low fixes it                            | 2(d), 7(b)                 |
| 3c_react_vs_baseline.png            | ReAct 57% against baseline 14%                                                                                            | 3(c)                       |
| 3d_failure_tests.png                | 9 failure tests pass: timeout before the write, lost reply, crash after the commit, no duplicate booking                  | 3(a), 3(d), 7(c)           |
| 3d_restart_continues_booking.png    | Pending booking completed after the program was restarted                                                                 | 3(d)                       |
| 4bce_memory_variants_runs.png       | Cases F and G with base, s2, recency and window                                                                           | 4(b), 4(c), 4(e)           |
| 4bce_memory_variants_report.png     | Tokens, forget residue and pass rate for each memory variant                                                              | 4(b), 4(c), 4(e)           |
| 5a_gemini_vs_qwen14b.png            | Model comparison table                                                                                                    | 5(a)                       |
| 5a_gemini_full_run_end.png          | Gemini, all 43 cases: 22 passed                                                                                           | 5(a)                       |
| 5a_qwen14b_full_run_end.png         | Qwen 14B, all 43 cases: 13 passed                                                                                         | 5(a)                       |
| 5a_qwen7b_smoke_rejected.png        | Qwen 7B breaks the step protocol, so it was rejected                                                                      | 5(a)                       |
| 5a_qwen14b_smoke_pass.png           | Qwen 14B smoke test passes; date error noted                                                                              | 5(a)                       |
| 5b_opt_on_vs_off_metrics.png        | Optimisations on against off: tokens, calls, latency, pass rate                                                           | 5(b)                       |
| 5b_opt_on_vs_off_categories.png     | The same comparison by category (C, out of scope, 5/5 against 2/5)                                                        | 5(b)                       |
| 5b_noopt_G1_prompt_over_limit.png   | With the optimisations off, G1 goes over the per-turn prompt limit                                                        | 5(b), 6                    |
| 6_claim_verifier.png                | Claim verifier: false claims 12 to 0, success 57% to 100%, +0% cost                                                       | 6                          |
| 7b_gemini_503_smoke_fail.png        | Gemini 503 overload; the agent says nothing was changed                                                                   | 7(b)                       |
| 7b_gemini_empty_step_smoke_fail.png | Gemini empty step (0 tokens), before the reasoning_effort fix                                                             | 7(b)                       |
| 7b_gemini_run_failures_F_G.png      | Gemini run failures in F8 (per-pet facts) and G1 to G3                                                                    | 7(b)                       |
| 7c_1_confirmation_before_change.png | The assistant asks for confirmation before booking                                                                        | 7(c), required             |
| 7c_2_recovery_from_failure.png      | Smoke test: a 61 s model timeout, then recovery, then the booking is completed                                            | 7(c), required             |
| 7c_3_memory_after_restart.png       | Consent before saving; memory recalled in a new session on a later date                                                   | 7(c), required; 4(c), 4(d) |

Kept out of the repo (personal details): the Prayogshala portal screenshot and the AI Studio usage page. Cropped versions are in the report appendix.
