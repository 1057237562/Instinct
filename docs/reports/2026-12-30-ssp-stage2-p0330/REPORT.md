# Stage 2 SSP p0330 audit and proposed SOP revision

30 December 2026 · Instinct V3 1.038B dense · [Task-level comparisons and replay checks](paired.json) · [Current SOP §3.3](../2026-12-29-ssp-stage1-to-rlvr/SOP.md#33-stage-2-evaluation--promotion-gate)

**Continue to p0670. Hold promotion and any 32K RLVR launch.** The p0330 sample shows a loss in completion with flat overall correctness. The native 32K greedy run has no successful long answer. Native 32K pass@5 is missing. This checkpoint has yet to meet the existing promotion criteria. The proposed amendment below changes how to test the claim and when to spend on the next phase.

## Evidence on LCBv6 latest175

The actual starting point was Stage 1 final, SHA-256 of the native NPZ beginning `51ff8ad4`. The 16K RLVR s32 branch is a competitor for deployment. It did not initialize this run. The 5090 Stage 1 sampled result of 56/175 used batch 48. Use the [5070 Ti batch-32 parent](../../../eval/livecodebench/sft_ssp_v6_16k_final_b32_pass5_think_ctx16384_latest175/latest.metrics.json) for the [p0330 sampled comparison](../../../eval/livecodebench/sft_ssp_v6_32k_p0330_b32_pass5_think_ctx16384_latest175/latest.metrics.json).

| Metric | Stage 1 final | p0330 | Interpretation |
|---|---:|---:|---|
| [Direct greedy 4K](../../../eval/livecodebench/sft_ssp_v6_32k_p0330_b32_greedy_nothink_ctx4096_latest175/latest.metrics.json) | 36 | 33 | Both batch 64. Exactly at the retention floor |
| [Greedy 16K](../../../eval/livecodebench/sft_ssp_v6_32k_p0330_b32_greedy_think_ctx16384_latest175/latest.metrics.json) | 35 | 32 | Batch 48 vs 32. Directional only |
| [Greedy 32K](../../../eval/livecodebench/sft_ssp_v6_32k_p0330_b14_greedy32k_think_ctx32768_latest175/latest.metrics.json) | 29 | 28 | Parent extended to 32K, batch 16 vs 14. Directional only |
| Sampled 16K pass@1 | 179/875 (20.46%) | 180/875 (20.57%) | +1 correct sample |
| Sampled 16K pass@5 | 50/175 (28.57%) | 49/175 (28.00%) | 46 retained, three gained, four lost |
| Easy / Medium / Hard pass@5 | 37 / 12 / 1 | 35 / 13 / 1 | Each new win was Medium and passed once in five |
| AtCoder / LeetCode pass@5 | 32 / 18 | 32 / 17 | AtCoder flat, LeetCode down one |
| No code in sampled attempts | 582/875 (66.51%) | 639/875 (73.03%) | +6.51 percentage points |
| Problems with zero code in five draws | 85 | 108 | 33 Medium and 74 Hard at p0330, plus one Easy |

The matched 16K sample settings were identical, including seed 42, T=0.6, top-p 0.95, n=5, BF16 and paged MXFP8 KV. Paired task bootstrap 95% intervals for p0330 minus parent are −3.43 to +2.29 percentage points for pass@5, −1.60 to +1.71 for sampled pass@1, and **+3.89 to +9.37 for no-code**. These estimates resample tasks, keeping the five draws together. They do not measure across-seed uncertainty.

## What the accuracy increase means

Correctness among emitted programs rose from 179/293 (61.09%) to 180/236 (76.27%). The latter denominator excludes four additional responses with a closing think tag and no extracted code. Using all 240 closures gives 75.00%. On the 60 tasks where both checkpoints emitted at least one program, both produced exactly 177 correct samples. Thirty tasks lost all code output and seven gained it. The mix of answered questions changed substantially.

Medium improved from 31 to 37 passing attempts, with 79 → 50 emitted programs. Hard fell from 4 to 1 passing attempt, with 29 → 7 programs. The only Hard win, `abc393_d`, fell from 4/5 to 1/5. Easy fell from 144 to 142 correct attempts. The Medium improvement deserves follow-up, but there is no broader lift yet.

## Does the extra context help?

The 32K greedy run spent 4,393,744 of 4,489,841 generated tokens (97.86%) on 137 answers without code. Every one crossed 16,384 total tokens, reached the cap, and had normalized unique five-gram ratio below 0.70. **No response that crossed the 16K boundary emitted a program.** The longest successful output used 5,308 generated tokens. Compared with greedy 16K, three wins appeared and seven disappeared. All three gains finished inside the shorter budget. Different batch sizes make this an observational comparison.

The campaign log calls 70 sampled 16K caps non-looping. These are 70 attempts across 48 tasks above a whole-response diversity threshold. Seven fall below that threshold in their last 512 normalized words. None closed thinking. On 43 of the 48 tasks, no sampled answer emitted code. Treat the count as a diagnostic. Only a judged continuation can establish a useful long solve. Sampled 32K remains unmeasured.

## Proposed amendment to SOP §§2, 3.3 and 4B

1. **Record the branch change.** The earlier 16K RLVR probe peaked at s32 (59/175 pass@5), then declined to 55 at s48 and 53 on the separate Medium/Hard branch. The campaign moved to 32K SFT from Stage 1 final before the original 80-step routing decision. Record this as an exploratory run. Retain s32 as the competitive reference. Neither the cross-checkpoint union nor completion precision establishes a new ceiling.
2. **At p0670, test retention first.** Use fresh prefixes, the same 5070 Ti, BF16, paged MXFP8, seed 42, 10 WASI workers. Run greedy 4K direct at 64 and 16K thinking at 32, plus 16K thinking T=0.6, top-p 0.95, n=5, k=1,5 at 32. Fill the missing Stage 1 final greedy 16K batch-32 baseline once. Compare against 36 direct and 50 sampled pass@5. Record no-code, tasks with no code in five draws, and correct attempts by difficulty. A new low in no-code alone cannot qualify a candidate either.
3. **Stage the native 32K test.** Keep batch 14 for this p0330 series, explicitly overriding the SOP's 24 and helper's 12. Match the extended Stage 1 baseline at 14 before attributing small differences. Run native greedy on p0670 and final. To conserve GPU time, defer expensive native pass@5 to the strongest qualifying candidate and the matched baseline. This is a proposed change to the current every-milestone rule. Record p0330 as incomplete for native promotion. Do not interpret missing samples as failed answers.
4. **Keep the existing promotion requirements.** Require direct ≥33, improvement over the matched parent in sampled coverage and verified new Medium/Hard wins that use more than 16,384 total tokens. Report the native 32K comparison separately from 16K retention. List long-win IDs, prompt and output lengths, tests passed and whether the 16K run already solved them. Confirm marginal advantages with a second matched seed. Keep the 70–74/175 ambition separate from the baseline test. If no candidate qualifies, retain s32 and Stage 1 final and defer 32K RLVR. Use full1055 for release decisions.
5. **Review before changing live training.** A single flat 33% probe does not justify discarding the cooldown. At p0670, if direct falls below 33 and matched 16K coverage also worsens, review under the save-and-pause procedure before additional spending. Otherwise finish the current epoch and repeat the check. No automatic restart, rollback, or RLVR launch is implied.

## Verification scope

Remote and local milestone NPZ hashes match. Step and cursor are 15,168/45,963 with 481,145,241 processed and 431,226,359 supervised tokens. CPU conversion reproduced all 355 PTH tensor keys, dtypes and values and the native 32,768-position sidecar. The four p0330 runs share the same evaluated checkpoint. I verified task IDs, slots, hashes, extracted programs and aggregates. The CPU WASI judge with 10 workers and a six-second per-test timeout reproduced all 1,400 p0330 outcomes plus all 875 matched parent samples, including test counts. No GPU generations were repeated and no trainer state was changed.
