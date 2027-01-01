# Stage 2 p0670 benchmark review

31 December 2026 · Step 30,796 of 45,963 · [Task-level evidence](paired.json) · [Campaign SOP](../2026-12-29-ssp-stage1-to-rlvr/SOP.md#33-stage-2-evaluation--promotion-gate)

**Continue the SFT cooldown and hold promotion.** The completed 4K and 16K checks are amber overall. Direct recovered to 36 and the matched 16K sample covered one more problem than Stage 1 final. Greedy thinking fell below the 30-solve warning threshold. Native 32K greedy was still generating at audit time. Native sampled results are unmeasured. Do not infer a context-extension benefit or start 32K RLVR from this evidence.

## Results on latest175

| Checkpoint | Direct 4K | Greedy 16K | Sampled pass@1 | Pass@5 | Easy / Medium / Hard | No-code attempts | Tasks with no code in five draws |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stage 1 final | 36 | 35¹ | 179/875 (20.46%) | 50 | 37 / 12 / 1 | 582 | 85 |
| Stage 2 p0330 | 33 | 32 | 180/875 (20.57%) | 49 | 35 / 13 / 1 | 639 | 108 |
| **Stage 2 p0670** | **36** | **29** | **175/875 (20.00%)** | **51** | **38 / 12 / 1** | **628** | **100** |
| 16K RLVR s32 | 36 | 39 | 195/875 (22.29%) | 59 | 40 / 13 / 6 | 360 | 24 |

¹ The Stage 1 greedy thinking run used batch 48. The matched sampled rows all used batch 32 on RTX 5070 Ti, BF16, paged MXFP8 KV, T=0.6, top-p 0.95, seed 42 and five samples. The earlier Stage 1 score of 56 on the 5090 used different hardware and batch geometry.

**Coverage rose slightly while individual attempts weakened.** Against p0330, p0670 kept 45 solves, gained six and lost four. The 45 shared solves yielded nine fewer correct attempts. Easy gained four correct attempts, Medium lost nine and Hard stayed at one. AtCoder coverage held at 32/112 and LeetCode rose from 17 to 19/63. The only Hard success was `abc393_d` at 1/5. Of 400 Hard draws, 392 emitted no code.

Against Stage 1 final, p0670 kept 46 solves, gained five and lost four. The paired 95% bootstrap interval for pass@5 change spans −2.86 to +4.00 percentage points. For pass@1 it spans −2.51 to +1.60. The no-code rate was 71.77%, up 5.26 points with a paired interval of +2.63 to +8.00. These intervals resample 175 task IDs with all draws together. They do not cover seed variation. The one-task lead is insufficient evidence of a durable lift.

## What the two greedy modes reveal

[Direct](../../../eval/livecodebench/sft_ssp_v6_32k_p0670_ctx4k16k_b64_b32_greedy_s42_nothink_ctx4096_latest175/latest.metrics.json) emitted 148 programs. [Thinking](../../../eval/livecodebench/sft_ssp_v6_32k_p0670_ctx4k16k_b64_b32_greedy_s42_think_ctx16384_latest175/latest.metrics.json) emitted 39. They shared 26 wins, with ten direct-only, three thinking-only and 136 neither. All ten direct-only wins exhausted the thinking context without code. Of 39 tasks where both emitted a program, thinking passed 29 and direct passed 26. That subset is conditioned on completion.

[Sampled thinking](../../../eval/livecodebench/sft_ssp_v6_32k_p0670_ctx16384_b32_pass5_s42_think_ctx16384_latest175/latest.metrics.json) recovered all ten direct-only tasks (29 passing attempts out of 50), including two at 5/5. It covered all 39 tasks solved by either greedy mode plus 12 more. This suggests a decoding and completion problem on those ten tasks. It does not imply that a single sampled attempt reliably beats direct. The sampled pass@1 of 20.00% is still below the direct greedy 20.57%. Across all 175 problems, 100 had no code in any of five attempts. Of 29 passing Medium/Hard samples, 21 used more than 4,096 reasoning tokens.

## Fallback replay, excluded from official scores

- **After no code**, retry direct once. On saved answers this would give 39/175 and add 127,622 generated tokens to the thinking run's 2,237,606. It uses 136 retries. The equality to the greedy union is specific to these outcomes.
- **Early switch only**, at generated token 4,096 with thinking still open and normalized five-gram diversity below 0.50 over the last 1,024 tokens. This flagged 48 eventual no-code cases, recovered five wins and lost none. Estimated score 34/175, below direct alone. Estimated decode count 1,725,734 (22.9% below greedy thinking). Five genuine greedy wins ran beyond 4,096 tokens.
- Both are retrospective substitutions using stored direct answers. Retokenization approximates the cutoff and excludes retry prefill and scheduling cost. Keep these experiments separate until tested end to end on unseen development tasks with a frozen trigger.

## Verification

Remote and local NPZ SHA-256 matched. Saved progress shows 977,073,424 processed and 876,086,779 supervised tokens. CPU conversion matched all 355 tensors and the 32K sidecar. The completed runs used the same PTH, test6 shard and tokenizer path. I checked raw and generation digests, answer extraction, unique slots, task totals and paired IDs. CPU WASI replay with 10 workers reproduced every status and test count across 175 direct, 175 thinking and 875 sampled outputs. No new GPU evaluation was launched.

**Next decision.** Complete native greedy and the final checkpoint checks. Apply the SOP's matched parent and native sampling rules. Confirm any decisive one- or two-task gain with seed 43. Preserve RLVR s32 as the competitive reference. If no checkpoint demonstrates a new verified long Medium/Hard solve and sufficient coverage, hold the next training phase.
