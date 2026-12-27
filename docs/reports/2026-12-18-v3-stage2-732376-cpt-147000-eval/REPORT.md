# Instinct V3 | Stage 2 versus algorithmic CPT

**The largest opportunity is to buy more distinct problems with the same training budget.** At CPT step 147,000, an estimated 672M tokens had gone to OpenCodeReasoning records whose problem statements already appeared in Stage 2. The most visible regression is that the model often writes an entire exercise when asked to continue a function.

## What changed in evaluation

Both checkpoints use the 32-layer V3 model, model_v3 tokenizer, BF16 evaluation and a 16K context limit. Both have zero reported NaN or infinite weights. Stage 2 completed 732,376 windows. CPT processed 147,000 of 182,427 windows (80.6%). The scores describe an intermediate CPT checkpoint.

| Test | Stage 2 | CPT | Interpretation |
|---|---:|---:|---|
| HumanEval, direct function body | 79/164 | 63/164 | 16 fewer usable completions |
| HumanEval, fenced fallback | 79/164 | 80/164 | 19 gains and 18 losses |
| MBPP, revised | 245/378 | 240/378 | 30 gains and 35 losses |
| MBPP+, revised | 201/378 | 195/378 | 25 gains and 31 losses |
| GSM8K, four shots with `####` | 123/300 | 75/300 | Both produced 287 parseable answers |
| GSM8K, four shots with “The answer is” | 119/300 | 124/300 | New prompt and extraction rule |
| MMLU, zero-shot | 27.74% | 26.21% | All four categories declined, largest drop in humanities |
| ARC-Challenge, raw / normalized | 31.40 / 33.87% | 30.38 / 33.79% | Normalized score nearly unchanged |
| BoolQ, raw / normalized | 62.69 / 62.14% | 62.26 / 62.14% | Normalized score unchanged |
| WikiText-2 perplexity, 2K / 16K | 11.797 / 11.457 | 10.750 / 10.629 | Lower is better at every measured context |

**HumanEval.** For each checkpoint, all 164 raw responses matched across grading versions. CPT returned 38 empty, comment-only or stub bodies, versus zero for Stage 2. The [revised extractor](../../eval_humaneval.py#L148) recovered 17 passes by reading later fenced definitions. A code editor inserting the first function body still sees the regression. The revised coding benchmarks give little evidence of an overall gain. Exact paired tests on the changed tasks yield p = 1.00, 0.62 and 0.50 for HumanEval, MBPP and MBPP+.

**GSM8K.** In the [original CPT dump](../v3_cpt_algo_3b_step147000_gsm8k_4shot_300_dump.jsonl), 89 answers were 1 or 10, versus eight such gold answers. In 43 misses the last number before the marker matched the gold answer. On task 134 the model calculated $720 and ended with `#### 1`. This is prompt sensitivity. The [revised run](../../scripts/eval_base_suite.py#L574) changed generation as well as grading. Neither a specific source for that bias nor a math gain is established.

## Three problems in the corpus

1. **Repeated questions dominate the algorithm budget.** The [build](../../dataset/pretrain_v3_cpt_algo_3b.report.json) includes 844.5M OpenCodeReasoning tokens, 82.2% of its competitive code allocation. The 634,816 rows cover 38,052 distinct statements, median 15 versions and maximum 178. Of these statements, 36,052 also appear in [Stage 2](../../dataset/pretrain_v3_wsd_decay_16k_v2.report.json). Matching rows account for 834.0M tokens, or 27.9% of all CPT tokens. Only 2,000 statements are new relative to Stage 2 OpenCodeReasoning. Alternate solutions can be useful. Only 6.5% of rows also match a Stage 2 solution by length and hash after trimming whitespace and Python fences. The [builder](../../scripts/data_builder/v3_wsd_builder/src/process.rs#L358) fingerprints whole documents, so a new answer or a shortened explanation passes that check. The share of rows with an explicit analysis section fell from 89.6% to 24.9%.
2. **The execution filter barely changes the Python mix.** The [filter](../../scripts/data_builder/v3_wsd_builder/src/process.rs#L263) accepts a literal assertion. It does not run a program or verify a state transition. In the 739M-token tracing and testing component, 457,125 of 485,144 rows had only an assertion among its signals. The ordinary Python anchor has the same 94.2% rate. Assertions can be useful tests, but the label overstates the amount of demonstrated execution.
3. **A repeated exercise format competes with direct completion.** All 199,092 [KodCode](../../scripts/data_builder/v3_wsd_builder/src/process.rs#L1063) rows have a unit-test section, 175,202 import from `solution` and 24,901 have a standalone `pass` or `...` line in the prompt. CPT produced `### Unit Tests` in 119/164 HumanEval responses and `from solution import` in 118/164. Stage 2 produced neither. This is a strong stylistic match. An ablation would establish how much KodCode contributed.

## What to change first

- Index exact and normalized problem statements across stages, then cap variants per problem. Start with one verified solution and allow a second for a distinct algorithm. Track the token share spent on previously seen problems. Keep any intentional replay explicit.
- Render function-completion records as signature, docstring and immediate implementation. Keep tests as validation metadata or separate test-writing tasks. Reserve part of the execution budget for verified input/output prediction, intermediate states and failing-test repairs.
- From the same Stage 2 weights, compare the original mix with a format-only change and then a diversity/trace change. Match token budget, schedule and seed. Keep both HumanEval graders and both GSM8K prompts. For competitive programming, compare the same short SFT probe and held-out LiveCodeBench split on both bases. The archived probe at Stage 2 step 690,000 has no matched CPT result here.

## Evidence and scope

[Stage 2 original](../v3_stage2_step732376_benchmark_summary.json) · [Stage 2 revised](../v3_stage2_step732376_benchmark_summary_fixed.json) · [CPT original](../v3_cpt_algo_3b_step147000_benchmark_summary.json) · [CPT revised](../v3_cpt_algo_3b_step147000_benchmark_summary_fixed.json)

[Paired scores](paired_scores.json) · [Corpus counts](problem_overlap.json) · [Evaluation analysis](paired_scores.py) · [Corpus analysis](problem_overlap.py)

Both checkpoint XZ fingerprints matched the local manifests. The CPT prefix estimate uses cumulative Parquet token counts in packing order and the saved XZ cursor, excluding the partial last record. Matching compares exact text before the first analysis or solution boundary in the two OpenCodeReasoning sources per stage. Token counts include the whole matching record. Other sources and paraphrases are outside that comparison. The comparison measures reuse across training stages. Benchmark leakage requires a separate check. No new training or model generation was performed.

Reproduce from the repository root with Python, NumPy and Polars installed.

```powershell
python eval/v3_stage2_732376_cpt_147000_audit/paired_scores.py
python eval/v3_stage2_732376_cpt_147000_audit/problem_overlap.py
```


---

## 2026-12-28 Robust `pass@5` Re-Evaluation Addendum

Re-evaluated `stage2_decay_732k` under the unified 14-checkpoint Base/CPT audit ([2026-12-28-v3-cpt-pass5-audit/REPORT.md](../2026-12-28-v3-cpt-pass5-audit/REPORT.md), RTX 5070 Ti BF16, greedy `T=0, batch=16` + sampled `T=0.6, top_p=0.95, n=5, seed=42`):

| Checkpoint (`sha256`) | HE Greedy | HE `T=0.6` `p@1` / `p@5` | MBPP Greedy | MBPP `T=0.6` `p@1` / `p@5` | MBPP+ Greedy | MBPP+ `T=0.6` `p@1` / `p@5` |
|---|---:|---:|---:|---:|---:|---:|
| `stage2_decay_732k` (`157c073589`) | 48.17% | 42.80% / 67.68% | 65.34% | 60.48% / 80.42% | 53.44% | 49.21% / 69.05% |
