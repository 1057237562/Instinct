# Instinct V3 1B | A plan for 60% on LiveCodeBench v6

**Keep the 3B CPT budget. Use a matched SFT probe to choose the base. Spend the next experiment on getting a correct program out within the reasoning budget.** The current base scores do not measure LCB. The best recorded full thinking run here solved 223/1,055. Reaching 633 requires 410 additional solves. This is a stretch target for a 1.04B model. No result below predicts that a data swap will deliver it.

## Score contract

Use the full six-shard release_v6 as the main target. One greedy Python answer per task, thinking on, total context 8,192, seed 42, identical chat template, BF16, MXFP8 E4M3 KV and the repository WASI judge with its six-second per-test limit. Extract the last fenced block after the first closing thinking tag. Count missing code, traps and timeouts as misses. Require **633/1,055**. Separately show the project's latest-175 view, whose 60% threshold is **105/175**, and no-think at 4,096 for both splits. Never credit the two-mode union, retries, the better mode per question, or 16K results toward single-attempt accuracy.

## What changed in CPTv2

The two balanced checkpoints were evaluated before the switch. These are greedy base tasks. The last column shows the exact two-sided paired test on changed task outcomes, without adjustment for multiple comparisons.

| Suite | Stage 2 final | 75k | 111k | Gained / lost from 75k | p |
|---|---:|---:|---:|---:|---:|
| HumanEval base / 164 | 79 | 62 | 70 | 15 / 7 | .134 |
| MBPP base / 378 | 245 | 231 | 246 | 31 / 16 | .040 |
| MBPP+ / 378 | 201 | 191 | 203 | 27 / 15 | .088 |

The two later checkpoints share 55 HumanEval passes. Step 111k has recovered some ground but still misses 21 tasks Stage 2 solved, while gaining 12. Neither CPTv2 run generated a fenced answer, and 122 then 124 responses reached the token limit. A cap often occurs after the function body. The [earlier replay](../2026-12-19-v3-cpt-v2-bal-75000-humaneval/REPORT.md) independently confirmed the 75k labels. The 111k comparison uses saved labels. This measures movement across training, not repeated-run variance at fixed weights. GSM8K with the hash delimiter moved from 123 to 132 of 300, MMLU from 29.35% to 28.78% and 2K WikiText perplexity from 11.377 to 11.197.

## Where the 410 solves must come from

These are historical fast-SFT probes on **Stage 2 at 690k** and **CPTv1 at 147k**. Neither represents CPTv2. The full thinking counts changed from 221 to 223 with 63 gains and 61 losses. The no-think counts rose from 176 to 208 with 64 gains and 32 losses. The batch and paging settings differ across the historical runs, so this is a descriptive comparison.

| CPTv1 147k after probe | Easy / 322 | Medium / 383 | Hard / 350 | Full / 1,055 | AtCoder / 602 | LeetCode / 444 | Codeforces / 9 |
|---|---:|---:|---:|---:|---:|---:|---:|
| No-think solves | 164 | 42 | 2 | 208 | 113 | 93 | 2 |
| Thinking solves | 161 | 59 | 3 | 223 | 115 | 108 | 0 |
| Thinking with no code | 60 | 188 | 259 | 507 | 341 | 159 | 7 |
| Either mode solved | 201 | 73 | 4 | 278 | 148 | 128 | 2 |
| Illustrative allocation for 60% | 290 | 255 | 88 | 633 | | | |

- **Finish the program.** Thinking started on 1,055 tasks and closed on 551. Only 548 produced code. All 506 capped answers had five-gram uniqueness below 0.70, with a median of 0.153. No-think supplied code for 1,039 tasks but solved just 20 of the 507 thinking misses without code. Simply falling back to no-think on that subset would reach 243/1,055.
- **Solve the problem.** Thinking passed 223/548 submitted programs (40.7%). Another 313 failed and 12 timed out. Even matching that conditional rate on every missing answer would yield about 429 passes, an optimistic extrapolation given their difficulty. At 95% code coverage (1,003 submissions), 633 requires 63.1% conditional correctness. The illustrative allocation needs 196 more medium and 85 more hard solves. Perfect easy accuracy alone would give 384 if other scores stayed fixed.
- **Track recency.** The separately run latest-175 probe solved 32 tasks in each mode, with union 42. The latest-175 thinking run had 94 missing-code cases. Keep separately generated scores distinct from slicing a full run because batch composition affects greedy results.

## Experiments in order

| Decision | Change | Evidence required before advancing |
|---|---|---|
| 1. Choose a base | Compare Stage 2 final, the archived 117,042 pre-switch CPTv2, and the completed switched run using the same fixed 33.1M Python probe. Screen the 85%, 90%, 95%, final and averaged weights on independent development data. | Predeclare the final as the main comparison. Use the average only as a separate candidate. Repeat the strongest pair with three paired training seeds or data orders. Repeating a greedy decode with the same seed is a determinism check. |
| 2. Test early code completion | Hold the chosen base and supervised token count fixed. Compare the existing probe with short verified solutions that close thinking before the final Python block. Match task IDs, prompt template and training schedule. | Target at least 95% parseable submissions and at most 5% severe capped loops on development. Report executable coverage and test passes separately. Reject an arm if it improves coverage by replacing answers with stubs or loses more than two points of function correctness. |
| 3. Improve algorithms | Run an equal-budget, execution-checked pilot on unseen problems, initially 10,000 unique tasks. Split by family before generating variants. Give at least half the task slots to medium problems, with both stdin and method interfaces. | Require paired improvement on unseen medium tasks and no increase in timeout rate. Audit hidden boundary cases separately. Scale only when the improvement reproduces across seeds. |
| 4. Test execution-reward training | On a separate training split, sample eight candidates per task offline. Stratify by solved count. Train first on tasks with 1–7 successes using the existing RLVR path. | If most hard tasks are 0/8, first add verified demonstrations and counterexamples. If pass@8 is high but greedy accuracy is low, prioritize selection and distillation. Compare with equal-cost supervised training before widening RL. |
| 5. Decide whether to scale | Run the frozen judge on the chosen model. Track full-run checkpoints at 30%, 45% and 60% as milestones, not forecasts. | If two successive budget-matched pilots fail to improve held-out medium/hard accuracy, stop adding interchangeable CPT tokens. Test a stronger teacher or larger backbone separately with a new compute decision. |

For the short-answer arm, start with 45% concise reasoning plus code, 25% direct code, 20% repair or execution tracing and 10% long reasoning by **supervised tokens**. Cap short traces at 1,024 model tokens. In the long lane reserve at least 1,536 context tokens for the final program, counting prompt tokens first. Use complete references that fit. Discard overlong traces instead of cutting through code or forcing a closing tag at evaluation. Require exactly one final Python fence, a correct interface, and execution against the available tests. Mask empty thinking and prompt labels exactly as in the probe.

Prioritize arrays and strings, prefix sums, binary search, greedy invariants, dynamic programming, graph traversal, trees, modular arithmetic and complexity. Require independently checked small-instance oracles, adversarial boundaries, and worst-case size tests for the algorithm pilot. Use a trusted checker for non-unique outputs. A formatting reward alone must never count as a solve. Isolate all untrusted execution. Keep training problems, repair traces, test mutations, teacher prompts and all development and benchmark families disjoint.

## Running the comparison

1. Follow the repository's Stage 0 and Stage 1 pipeline on an idle local GPU. Record weight hashes and check weight health, HumanEval, MBPP/+, GSM8K, MMLU, ARC, BoolQ and WikiText. Match the GSM8K delimiter. Preserve the original Stage 2 and 117,042 anchors.
2. Use [run_v3_fast_sft_probe.py](../../../scripts/run_v3_fast_sft_probe.py) on each candidate with the same packed manifest, one epoch, 2,025 blocks, 33,113,890 valid and 19,992,705 supervised tokens. Pin the manifest hash and keep a distinct output stem per run. A comparison with 117,042 measures the extra training and the new mix together. A clean causal test needs a separate equal-token continuation on the old tail from the archived full state.
3. Use the new 1,024 stdio and 1,024 function development prompts for cheap diagnostics. Keep the companion judge files private to scoring. Stdio uses visible samples and the functions use source assertions, so these sets detect regressions and formatting problems. Independent hidden tests are still needed to estimate algorithmic gains. Freeze an additional family-disjoint dev set before doing RL. Keep the LCB examples out of mining, training and checkpoint selection.
4. Run [eval_lcbv6.py](../../../scripts/eval_lcbv6.py) for both modes with explicit batch sizes 32 no-think and 16 think, continuous batching and identical cache flags. Use separate output prefixes for latest175 and full. Preserve the task count, split hashes, checkpoint, response and generation hashes. Compare paired gains and losses by difficulty, interface and platform, and report no-code, closure, capped uniqueness, timeouts and union. Reject partial or duplicate-ID runs.
5. Promote a change only if the task-paired 95% interval for improvement on independent development tasks excludes zero, the effect has the same sign on at least two of three training seeds, and general-domain health holds. Track a point target separately from uncertainty. At 633/1,055 the Wilson 95% interval is approximately 57–63% under independent task sampling. Also report variation across training seeds. Closely related contest problems can reduce effective sample size.
6. Before claiming a release gain, run the repository's sampled HumanEval+ and MBPP+ pass@1/pass@10 protocol, both LCB modes, tool calling and the language/math health suite. Review any loss above two percentage points or a WikiText perplexity increase above 3% against the matched control. These are proposed decision thresholds.

See the [dataset and deployment record](SWAP.md) and [task-paired counts](paired.json). The swap is an in-flight experiment. No post-swap LCB score or release improvement is claimed.
