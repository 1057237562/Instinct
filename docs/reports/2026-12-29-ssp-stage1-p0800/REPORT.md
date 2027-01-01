# Stage 1 SSP p0800 audit

29 December 2026 · Instinct V3 1.038B dense · step 152,784 of 190,975 · [paired results and replay evidence](paired.json)

**Keep p0600 as the provisional RLVR starting point. Keep p0800 for its stronger greedy results. Evaluate final before choosing.** The original one-task pass@5 lead disappeared on replay. Both versions clear the [p0800 collapse thresholds](../2026-12-29-ssp-stage1-to-rlvr/SOP.md). Neither qualifies for immediate 32K SFT or promotion.

## Results on LCBv6 latest175

Greedy columns count solves out of 175. Sampled pass@1 counts correct attempts out of 875. Pass@5 counts tasks with at least one passing attempt. No-code counts sampled attempts without extracted code.

| Checkpoint | Direct 4K | Think 16K | Sampled pass@1 | Pass@5 | Easy / Medium / Hard | AtCoder / LeetCode | No code |
|---|---:|---:|---:|---:|---:|---:|---:|
| p0200 | 33 | 29 | 162 (18.51%) | 44 | 33 / 10 / 1 | 29 / 15 | 602 |
| p0400 | 33 | 27 | 176 (20.11%) | 52 | 39 / 13 / 0 | 34 / 18 | 575 |
| p0600, sampled replay confirmed | 35 | 21 | **190 (21.71%)** | 52 | 38 / 13 / 1 | 34 / 18 | 570 |
| p0800, original | **37** | **29** | 174 (19.89%) | 53 | 37 / 15 / 1 | 33 / 20 | 571 |
| p0800, replay | **37** | **29** | 173 (19.77%) | **52** | 37 / 14 / 1 | 33 / 19 | 571 |
| Prior RLVR s4c_v2 s08 | 33 | 41 | 217 (24.80%) | 59 | 37 / 18 / 4 | 37 / 22 | 429 |

The s08 row is a post-RLVR reference. Its direct batch was 96. For comparisons use the [s08 raw metrics](../../../eval/livecodebench/rlvr_fp32_s4c_v2_s08_pass5_t06_think_ctx16384_latest175/latest.metrics.json) and [s19 raw metrics](../../../eval/livecodebench/rlvr_fp32_s4c_s19_pass5_t06_think_ctx16384_latest175/latest.metrics.json). The campaign SOP's reference row conflates closing a think tag with producing code. s08 closed 466 times and emitted code 446 times. s19 sampled pass@1 was 205/875 (23.43%).

## What changed from p0600

- **Greedy recovered.** Direct retained 31 solves, gained six and lost four. Thinking retained 18, gained 11 and lost three. LeetCode accounted for the thinking rebound (5 → 14), while AtCoder slipped (16 → 15). Thinking tied p0200 overall. Of 13 p0800 direct solves missed in thinking mode, 11 produced no code. Thinking also solved five direct misses.
- **The pass@5 lead is sensitive to the judge deadline.** On the original scores p0800 retained 47 solves, gained six and lost five. Five gains passed just once. LeetCode 3714, sample index 1, originally passed all 43 tests. It hit the six-second per-test deadline on the full replay and all three isolated retries. The other four attempts contained no code. Matched replay gives five gains and five losses. This is timing sensitivity, with no evidence that the saved code changed.
- **Sampled correctness weakened on familiar problems.** The 47 shared solves lost 17 correct attempts in aggregate. Original Easy hits fell from 152 to 137, Medium rose from 34 to 35 and Hard fell from four to two. AtCoder accounted for the full net decline (130 → 114) while LeetCode stayed at 60. On replay LeetCode fell to 59. Among emitted programs, correctness fell from 190/305 (62.3%) to 173/304 (56.9%) on replay. Closing tags alone would give different denominators.
- **Completion remains the largest bottleneck.** All 571 no-code attempts exhausted the context. Of those, 566 lacked a closing tag and 505 had a digit-normalized unique five-gram ratio below 0.70. They consumed 8,951,447 of 10,440,660 generated tokens (85.7%). On 81 problems, including 60 of 80 Hard, all five attempts emitted no code. In greedy thinking, 132/175 attempts emitted no code and consumed 94.3% of tokens. Blanket truncation also risks losing valid solutions. In the original sample, 22 of 37 correct Medium or Hard attempts used over 4,096 generated tokens.
- **Uncertainty remains large.** On original scores, the paired 95% bootstrap intervals for p0800 minus p0600 were approximately −2.9 to +4.0 percentage points for pass@5 and −3.9 to +0.1 for sampled pass@1. These resample 175 task IDs in pairs, keeping all five draws together (50,000 replicates, seed 42). They exclude seed-to-seed variation and repeated checkpoint selection. The tie-break is an operating decision, not proof of superior underlying capability.

## Decision under the campaign SOP

1. The original 53/175 would place p0800 in Branch B. On matched replay, p0400, p0600 and p0800 each score 52/175 using the recorded p0400 result. The pass@1 tiebreak favors p0600. The SOP does not specify how to resolve a timeout disagreement. I give the matched replay priority and preserve both versions.
2. Final step 190,975 weights are present locally. No completed final latest175 evaluation was available at audit time. Evaluate final under the same three settings, replay the saved samples under the same judge conditions, and record any deadlines that affect ranking. Keep final selection open.
3. If final also has pass@5 ≤52, sampled pass@1 ≤22% and no-code >62%, the three late milestones meet Branch C on replay. Use the selected checkpoint for a **50-step FP32 16K RLVR probe**. If final changes the ranking or branch, reapply the SOP. Track correctness among emitted programs, no-code, Medium/Hard solves and both greedy modes together. Reserve full1055 for promotion. This probe cannot establish a 60% full1055 trajectory.

## Verification scope

The local NPZ records step and cursor 152,784, 2,486,866,603 processed and 2,131,349,199 supervised tokens. All 355 converted tensor keys, dtypes and values and the config matched the evaluated PTH and sidecar. Full digests are in [paired.json](paired.json). The three p0800 runs share the PTH digest. All four SSP milestones used the same verified test6 shard, RTX 5070 Ti, BF16, MXFP8 KV, seed 42, greedy T=0 direct 4K batch 64 and thinking 16K batch 48, plus thinking 16K batch 48 with T=0.6, top-p 0.95, n=5 and k=1,5.

I verified the SSP response and generation hashes, task IDs and sample slots, recomputed the p0800 code extraction and checked task totals against sample records. Replaying the saved programs through the repository's WASI judge with 10 CPU workers reproduced 350/350 greedy p0800, 874/875 sampled p0800 and 875/875 sampled p0600 statuses and test counts. No GPU generation was repeated. The originals remain available for [direct](../../../eval/livecodebench/sft_ssp_v6_16k_p0800_greedy_nothink_ctx4096_latest175/latest.metrics.json), [thinking](../../../eval/livecodebench/sft_ssp_v6_16k_p0800_greedy_think_ctx16384_latest175/latest.metrics.json), [p0800 sampled](../../../eval/livecodebench/sft_ssp_v6_16k_p0800_pass5_think_ctx16384_latest175/latest.metrics.json) and [p0600 sampled](../../../eval/livecodebench/sft_ssp_v6_16k_p0600_pass5_think_ctx16384_latest175/latest.metrics.json).
