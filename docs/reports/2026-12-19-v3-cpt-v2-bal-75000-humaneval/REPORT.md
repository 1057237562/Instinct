# Why balanced CPT lost 17 HumanEval solves at step 75,000

**The loss is real for greedy function completion.** Stage 2 passed 79/164 (48.17%) and balanced CPT passed 62/164 (37.80%). The models traded 29 losses for 12 gains. A separate judge reproduced every pass and failure. One discarded helper costs CPT a point on a task both had failed. The saved data cursor and the local training stream agree.

**The strongest lead is the selection of Python examples.** Half the Python tokens now come from repository files. Of the remaining function exercises, almost all put substantial context ahead of the function. Stage 2's dedicated competitive programming component disappeared. The new model tends to give a short, incomplete answer and then write another function. A matched training comparison is needed to distinguish source mix, format, filtering and learning rate.

## Which comparison matters

| Recorded greedy evaluation | Stage 2 final 732,376 | CPT v1 147,000 | Balanced CPT v2 75,000 |
|---|---:|---:|---:|
| HumanEval direct body / 164 | 79 | 63 | 62 |
| HumanEval with current fenced fallback / 164 | 79 | 80 | 62 |
| MBPP / 378 | 245 | 240 | 231 |
| MBPP+ / 378 | 201 | 195 | 191 |
| GSM8K with “The answer is” / 300 | 119 | 124 | 123 |
| MMLU | 27.74% | 26.21% | 29.35% |
| WikiText-2 perplexity, 2K / 16K | 11.797 / 11.457 | 10.750 / 10.629 | 11.377 / 11.032 |

Use the completed Stage 2 parent as the reference. The [balanced launcher](../../../scripts/install_v3_cpt_v2_16k_bal_remote.py) targets that weight. Its expected SHA-256 matches the local Stage 2 NPZ. The two CPT branches are at different training fractions, 80.6% and 41.0%. The [configured schedule](../../../scripts/install_v3_cpt_v2_remote.py#L126) implies about 8.65e-6 and 2.71e-5 respectively, assuming no runtime overrides. Those rates are estimates. The weight exports do not establish optimizer history.

The [earlier v1 analysis](../2026-12-18-v3-stage2-732376-cpt-147000-eval/REPORT.md) matters here. The same 164 v1 responses gained 17 passes when the extractor started reading later fenced solutions after stubs. Balanced CPT emitted no fences. **Switching to direct bodies shrinks the gap against v1 from 18 tasks to one. The deficit against Stage 2 stays at 17 under either convention.** Exact two-sided paired p-values against Stage 2 are 0.0115 for HumanEval, 0.103 for MBPP and 0.253 for MBPP+. These describe the discordant tasks in one greedy run. They do not estimate seed variation or prove causation.

## What broke inside the function

- **22 of the 29 losses failed assertions**, three raised name errors, two hit recursion limits and two had invalid syntax. Three assertion failures were comment-only bodies. On HumanEval/98 the answer counts uppercase consonants too. On /122 it counts qualifying numbers instead of summing them. On /123 it returns the even Collatz terms as well.
- On prompts containing `>>>`, accuracy moved from 49/76 to 48/76. On the other prompts, it fell from 30/88 to 14/88, with 22 losses and six gains. This exploratory split also tracks different styles and difficulty levels. Adding examples has not been shown to fix the drop.
- At the first different response token, both checkpoints preferred their own recorded token over the other's on all 41 changed tasks. A cache-free FP32 CPU forward pass reproduced the exact top choice for 39/41 Stage 2 and 41/41 CPT. The two Stage 2 exceptions were within 0.035 log units of the top choice. **19 of 29 losses diverged by token three.**
- One-line returns doubled from 23 to 46. The first unindented line after the body started another function in 14 versus 125 responses. Of 122 CPT outputs reaching 512 tokens, 111 had already crossed the body boundary. Only five of the 29 losses reached the cap before that boundary (6, 88, 105, 112, 127). Three repeated comments. A larger cap alone is unlikely to recover many points.

### Independent scoring and model checks

The [base suite](../../../scripts/eval_base_suite.py#L201) uses `model_v3`, base prompts, greedy decoding, one sample, 512 new tokens and a three-second grading timeout. These are HumanEval base scores. The recorded summaries identify BF16 on an RTX 5070 Ti and 16K model context. I used the saved generations and ran the new checks on CPU. Each archive contains the same 164 prompts, entry points and tests as the local official cache. The [extractor](../../../eval_humaneval.py#L149) reproduced every saved completion. The isolated WASI replay passed 164/164 canonical solutions and agreed with the stored Stage 2 and balanced pass labels on 328/328 samples.

The base stop rule dropped a needed `is_prime` definition on /143. Retaining only referenced missing top-level helpers yields **79 vs 63**. This is a diagnostic score. Applying the local EvalPlus sanitizer to the entire prompt and response instead yielded 78 vs 62 on the same base tests. It recovered /143 but removed a prompt helper that /50's tests call on both models. Keep the direct score and report any helper-preserving score separately. Avoid picking the best of multiple generated definitions.

I also fed each checkpoint the same prompt and correct reference function, followed by a blank line. With no generation, no cache and BF16 CPU inference, the next token ranked first was `def` on **20 → 132** tasks and `assert` on **58 → 4**. Adding the same generic instruction comment before every prompt reduced the `def` counts to 7 → 110. Mean per-task reference body loss improved from 0.533 to 0.470 nats/token, excluding the final line-ending token. Predicting an answer given a correct prefix and constructing a correct answer greedily measure different things. This probe demonstrates a learned continuation preference. It cannot assign the 17 lost solves to that preference.

## What was in the training stream

I verified all three local NPZ and PTH hashes against the summaries, including [the latest run](../../../eval/v3_cpt_v2_16k_bal_3b_step75000_benchmark_summary.json). The saved fingerprint matches the **balanced** XZ manifest. The [previous audit](../2026-12-19-v3-cpt-v2-16k-audit/REPORT.md) covered a different 16K release. All six balanced local shards passed both compressed and decompressed hash checks. All 2,242,447 BOS/EOS pairs matched the Parquet row boundaries, token IDs were in range, and 120 evenly spaced records matched fresh tokenization. This verifies local artifacts and checkpoint metadata. No remote process was accessed.

The trainer reports 1,228,800,000 processed positions. With [stride 16,383](../../../model/dense_cublas/xz_data.py#L132), cursor `[2, 154983176]` is at stream offset 1,228,725,000. That covers 918,376 whole records and 655 tokens of the next one before the shared boundary token. All 18 full quotas match the [local recipe](../../../scripts/data_builder/v3_cpt_v2_mix.json). The largest component deviation was 0.0433 percentage points or less in the prefix and 0.302 or less in each of five equal slices.

| Training content | Full allocation | Before the cursor | Share seen |
|---|---:|---:|---:|
| UltraData L2 Python repository files | 855M | 350.24M | 28.50% |
| UltraData L3 Python exercises | 845M | 345.55M | 28.12% |
| Math | 850M | 348.81M | 28.39% |
| English and Chinese | 450M | 184.13M | 14.99% |
| Dedicated competitive or independently verified execution and repair partitions | 0 | 0 | 0% |

- **The allocation changed substantially.** Stage 2 had 4.199B of 11.999B tokens in competitive programming, across languages. Balanced CPT has 56.67% Python overall, with 280M tagged algorithm and 190M tagged test tokens. The [selector](../../../scripts/data_builder/v3_wsd_builder/examples/cpt_pool.rs#L298) relies on lexical cues such as `Counter(` or `def test_`. In the prefix, 44,826 of 51,362 `source_test` records define a test function. This can teach test writing. It does not verify an answer. The recipe's separate verified target was never selected.
- **The position of the specification matters.** A top-level, single-line function signature followed immediately by a triple-quoted docstring starts within the first 100 bytes on 163/164 HumanEval prompts. That pattern occurs in 0/205,827 balanced L3 Python records. In `python_function`, 111,328/119,534 rows put even the first top-level function more than 500 bytes in. The Stage 2 L3 sample also had zero early matches. The new competing examples come from L2, where 6,137 of 8,738 early matches have multiple top-level functions.
- **The shift is measurable at matched volume.** Over the first 1.229B tokens of each stream, records with two or more top-level functions with docstrings grew from 29.82M to 130.39M tokens. L2 accounts for 90.42M. Records with exactly one top-level function and a docstring also grew, from 196.27M to 268.62M. These are whole-record totals using a textual pattern over Stage 2 competitive and Python L3 sources versus all balanced Python sources. The pattern misses multiline signatures and does not account for window cuts.

### Checking the stored tests

I drew 400 complete rows per partition without replacement from the first 1.229B tokens using NumPy seed 20261219 per partition. The check takes the code suffix from the first apparent module statement and requires parseable Python with a top-level assertion directly calling a defined function. The code ran in WASI with no host grants. Only a traceback at such an assertion counts in the failure column. Unparsed examples, missing dependencies, timeouts and other errors are separate.

| Partition | Eligible and attempted | Finished successfully | Direct assertion failed | Other execution error |
|---|---:|---:|---:|---:|
| Balanced Python algorithm | 283 | 118 | 136 | 29 |
| Balanced Python function | 275 | 141 | 109 | 25 |
| Balanced Python test | 275 | 153 | 84 | 38 |
| Stage 2 L3 Python | 269 | 118 | 107 | 44 |
| CPT v1 trace and unittest | 255 | 124 | 96 | 35 |

For example, zero-based balanced row 14 (`418293bb49d06f3c38d50b4bc7ee5d6d`, inspected separately) implements a price range of 5 through 7 but expects both 3 and 8 to qualify. The function and its examples disagree. Either can be wrong. **The sampled problems affect earlier training too.** The sample is stratified and extraction selects particular formats. These counts cannot be extrapolated to the whole corpus or establish which partition caused the regression.

## What to test next

1. Keep the Stage 2 parent as the control. Compare balanced CPT and v1 at the same processed-token fraction before deciding whether the remaining decay recovers accuracy. Keep the raw responses, direct score and helper-aware diagnostic.
2. From identical Stage 2 weights, hold the token budget, schedule, optimizer reset, seed and evaluation constant. First replace a fixed slice of L2 multi-function files with self-contained, verified function problems. Separately compare the same L3 tasks rendered as signature, specification and immediate implementation, with tests kept for offline validation. Keep unrelated domains fixed.
3. Test verification separately by replacing contradictory rows with matched verified rows from the same source and length band. Keep problem families disjoint across stages and evaluation. Select on a private development set with and without doctest examples. Reserve HumanEval for locked checks, and compare MBPP+ and the same SFT probe before drawing conclusions about wider coding ability.

[Compact evidence and task IDs](summary.json) · [Local replay scripts and detailed diagnostics](../../../eval/v3_cpt_v2_bal_75000_diagnosis/) · [Stage 2 summary](../../../eval/v3_stage2_step732376_benchmark_summary_fixed.json) · [CPT v1 summary](../../../eval/v3_cpt_algo_3b_step147000_benchmark_summary_fixed.json)
