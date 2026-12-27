# CPT v6 m10 pilot at step 3,000

**Keep m10 for the HumanEval and MBPP Base goals.** The final pilot lost seven HumanEval passes and three MBPP Base passes against m10 under the standard evaluation. It gained six MBPP+ passes. The small score changes coexist with a large shift in which problems the model solves. There is no evidence here to justify scaling this mixture unchanged.

## Which checkpoint and which score?

The starting [v6 L3CoT v2 m10 checkpoint](../2026-12-26-v3-cpt-v6-l3cot-v2-500m-eval/v3_cpt_v6_l3cot_v2_m10_step3000_benchmark_summary.json) and the [final pilot](step3000_standard.json) both say step 3,000. The pilot started a fresh counter, optimizer and data cursor from m10's weights. It consumed an additional 49,149,001 unique stream positions in 3,000 overlapping 16K windows, or 500 accumulated updates. The final NPZ metadata confirms epoch 1, cursor reset and both intermediate milestones. The 1.038B-parameter pilot has the same topology and tokenizer. Health checks on 354 tensors found no NaN or Inf.

| Run | HE /164 | MBPP /378 | MBPP+ /378 | Structured doc markers | WT2 2K PPL ↓ |
|---|---:|---:|---:|---:|---:|
| m10 parent | 102 | 256 | 209 | 98.4% | 14.220 |
| [Pilot 1,002](step1002_scheduled.json) | 93 | 249 | 215 | 42.9% | 14.063 |
| [Pilot 2,004](step2004_scheduled.json) | 97 | 251 | 214 | 30.7% | 14.006 |
| [Pilot 3,000 scheduled](step3000_scheduled.json) | 95 | 251 | 213 | 30.4% | 13.984 |
| **Pilot 3,000 standard rerun** | **95** | **253** | **215** | **30.4%** | **13.983** |
| [Original v2 m20](../2026-12-26-v3-cpt-v6-l3cot-v2-500m-eval/v3_cpt_v6_l3cot_v2_m20_step6000_benchmark_summary.json) | 96 | 254 | 211 | 98.1% | 13.985 |

**Protocol check.** The local scheduler launched the in-process suite without `PYTHONUTF8=1`. The logs show eager fallback for MBPP and subsequent tasks. HumanEval already enabled the setting in its subprocess. I reran the full suite with the setting enabled on the local RTX 5070 Ti, BF16, model_v3, greedy decoding, HE batch 16 and 512 generated tokens, MBPP batch 8 and 384 generated tokens, zero-shot and 12 WASI workers. Both evaluations used the same PTH SHA-256. All 164 raw HE responses matched. Of 378 MBPP responses, 334 matched exactly and only two changed grades. The standard run handled uppercase vowels on Mbpp/131 and multiplied both elements of each pair on Mbpp/409. Both changed to passes on Base and Plus. Use the scheduled rows for within-pilot trends, and the standard result for the final decision. The archived m10 summary records the same task settings and GPU, but does not independently certify the kernel path.

The [scheduled step-3,000 summary](step3000_scheduled.json) records NPZ SHA-256 `1b6c41e79ab283c4f08e73611b023454567bc34d430ef2673d936edb1ba93a93`, and both final summaries record PTH SHA-256 `2bd64881b58345e01e7b57e3310e0741ea6df887ddc63692b6ba69741cfb7056`. Training metadata counts 49,152,000 processed tokens including the overlapping positions.

## Where the scores moved

| Final vs m10 | Parent | Standard final | Gained | Lost | Difference in percentage points |
|---|---:|---:|---:|---:|---:|
| HE | 62.20% | 57.93% | 9 | 16 | −4.27 |
| MBPP Base | 67.72% | 66.93% | 28 | 31 | −0.79 |
| MBPP+ | 55.29% | 56.88% | 38 | 32 | +1.59 |

The Plus score ties the [previous 65/35 weight blend](../2026-12-26-v3-cpt-v5-rebalance-eval/v3_soup_v4final_v5m12_w65_35_benchmark_summary.json) at 215/378. These HumanEval results use Base tests only.

The final model needs 17 additional HE passes and 80 additional MBPP Base passes to reach at least 68% and 88%. These are differences on a fixed greedy evaluation. Exact two-sided McNemar tests give p = 0.2295 for HE, 0.7948 for Base and 0.5504 for Plus. None is conclusive evidence of a broad capability change. Checkpoint selection, related tasks and one training seed limit inference.

- **The main change appeared early.** Eleven m10 HE successes failed at all three pilot checkpoints. All nine final HE gains were already present by 1,002. From 2,004 to 3,000, HE gained one and lost three. On the same scheduled runtime, Base exchanged one win for one loss and Plus lost one task. More steps did not produce steady recovery.
- **The intended improvement in using examples did not materialize.** I reran each prompt’s visible assertion against the sanitized solution in WASI. Passes dropped from 273/378 to 267/378 (27 gained, 33 lost). Of the 31 newly lost Base tasks, **29 failed the visible assertion**. This diagnostic is separate from official grading. On Mbpp/226 the prompt asks to remove odd positions and the pilot keeps them. On Mbpp/240 it assigns an entire list into a single slot, nesting it instead of splicing. Mbpp/251 inserts a prefix once instead of before every element. The model can state the rule in prose and still violate a shown example.
- **The Plus gain is concentrated in shared Base successes.** Both checkpoints passed 225 of the same Base problems. Within those, Plus passes rose from 182 to 194. Assertion failures fell from 30 to 25 and ValueErrors from six to one. On problems passing Base at only one checkpoint, Plus passes fell from 27 to 21. The net is +12 − 6 = +6. This conditional comparison describes a subset selected by both scores.
- **Some simpler solutions improved, others lost a condition.** The pilot corrected the zero-to-nonzero denominator on Mbpp/137 and the step size on Mbpp/162. On HE/18 it used non-overlapping counting when overlap mattered. HE/47 lost the even-length branch of the median calculation. HE/39 and HE/106 referenced absent helpers. On Mbpp/455 the solution checked just one month, passed Base and failed Plus. A correct example can hide a broken general rule.

## What changed beyond pass rates?

**The implementations got shorter, even excluding documentation.** In 369 parseable matched MBPP functions, mean executable statements fell from 5.86 to 4.29. Of 31 Base losses, 17 got shorter. But so did 16 of 28 gains. In HE, 12 of 16 losses got shorter, with mean statements falling from 8.88 to 5.88 on those 16 tasks. Fewer completions hit the generation cap (MBPP 254 → 8, HE 30 → 19), and empty sanitized MBPP solutions fell from seven to six. Increased truncation cannot explain the aggregate dip. Assertion errors rose from 50 to 55 on HE and 94 to 99 on Base.

The [partition](../2026-12-27-v3-cpt-m10-partition/REPORT.md) assigned 15% of tokens to 33,234 short checked exercises. Those exercises were 52.3% of all documents. Only 6,258 of the 19,195 single-assertion exercises (32.6%) had structured doc markers in the function docstring. The final 30.4% marker rate in MBPP completions is consistent with a style shift. The two measurements have different scopes. There is no evidence that forcing longer docstrings alone would recover the scores. [Exercise profile](exercise_style.json)

**A restart effect is plausible.** The [weight comparison](relative_l2_pct.json) uses float32 arithmetic on the saved inference weights and counts tied embeddings once. The embedding relative L2 change was 0.034% at step 3,000. The non-embedding change was 0.403% at 1,002, 0.410% at 2,004 and 0.411% at 3,000. These are distances to the same parent and cannot be added to estimate path length.

Among BF16 hidden-matrix entries, 41.97% moved down by exactly one representable magnitude increment relative to m10, versus 4.20% up by one. The original continuation to m20 was much more symmetric (16.44% down, 15.87% up). The projection of the pilot change onto the parent matrices was −0.288%, compared with −0.0048% for m20. These are measurements of saved values, not direct observations of the optimizer buffers.

The [Muon implementation](../../../model/dense_cublas/muon.py) stores the high 16 bits for the forward pass and retains the low bits separately. The [fresh optimizer](../../../model/dense_cublas/optim.py) initializes those low bits to zero. At that boundary, a small decrease can move the high bits down immediately, while an equally small increase can stay in the same interval. A [weights-only export](../../../docs/batched_muon.md) lacks the old low bits and momentum. This is consistent with the observed directionality. It does not quantify the effect on task accuracy.

## Broader evaluation

| Metric | m10 | Scheduled 3,000 | Standard 3,000 |
|---|---:|---:|---:|
| GSM8K 4-shot, first 300 | 134/300 | 130/300 | 130/300 |
| MMLU, 14,042 | 26.99% | 26.99% | 27.07% |
| ARC-Challenge raw / normalized, 1,172 | 29.61 / 33.36% | 29.69 / 33.45% | 29.86 / 33.45% |
| BoolQ raw / normalized, 3,270 | 62.63 / 62.17% | 63.43 / 62.23% | 63.52 / 62.20% |
| WikiText-2 PPL 2K / 4K | 14.220 / 14.844 | 13.984 / 14.584 | 13.983 / 14.584 |
| WikiText-2 PPL 8K / 16K | 14.064 / 13.982 | 13.820 / 13.730 | 13.819 / 13.729 |

Perplexity improved at all four lengths, while the arithmetic sample lost four answers. The raw BoolQ change shrinks to 0.03 percentage points after normalization. MMLU and ARC moved little. These results give no clear sign of broad deterioration. Lower language-model loss alone did not predict better greedy code generation.

## Decision and next comparison

1. Keep m10 as the primary coding checkpoint. Preserve the pilot for its complementary Plus wins. Against m20, which saw approximately the same additional token budget, the standard pilot is only one HE and one Base pass behind and four Plus passes ahead. The two runs differ on 25 HE and 61 Base outcomes. The old continuation is a historical comparison with different optimizer history, LR schedule and data.
2. Run the existing matched control before increasing token count or changing learning rate. Use the same weights-only start, reset, seed, schedule and evaluation runtime as the pilot. This isolates the contribution of replacing 15% of tokens with checked exercises under that restart. It still combines source, length and format. A separate full-state restart experiment would be needed to isolate the optimizer effect.
3. If revising the exercise mix, select examples that distinguish plausible wrong implementations. Include overlap, parity, tie-breaking, output shape and boundary cases from independent sources. Compare visible and hidden pass rates on the reserved development split. The public benchmarks were already examined in detail, so use the untouched internal test split once after selection. No additional training or internal test evaluation was performed for this report.

## Reproduction

[Paired outcomes, statistical checks and task IDs](paired.json) are generated by [the CPU analysis](../../../scripts/analyze_cpt_m10_pilot.py). This uses saved samples with the repository sanitizer and WASI runtime, including math comparators in the test scope. The original scheduled files remain in `eval/cpt_m10_pilot`. The standardized rerun is under `eval/cpt_m10_pilot/standard`.

```powershell
$env:PYTHONUTF8 = '1'
python scripts/eval_base_suite.py --checkpoint out/cpt_m10_pilot/pilot_step3000_1536.pth --tokenizer model_v3 --output_json eval/cpt_m10_pilot/standard/pilot_step3000_benchmark_summary.json --humaneval_out eval/cpt_m10_pilot/standard/pilot_step3000_humaneval_base.jsonl --mbpp_out_dir eval/cpt_m10_pilot/standard/pilot_step3000_mbpp --tasks health,humaneval,mbpp,gsm8k,mmlu,arc,boolq,wikitext --batch_size 8 --humaneval_batch_size 16 --wasi_workers 12
$env:CUDA_VISIBLE_DEVICES = '-1'
python -m scripts.analyze_cpt_m10_pilot
python -m scripts.analyze_cpt_m10_pilot --profile-exercises
python -m scripts.analyze_cpt_m10_pilot --weight-drift
```


---

## 2026-12-28 Robust `pass@5` Re-Evaluation Addendum (`s1002 / s2004 / s3000` vs `m10` Parent)

Re-evaluating all three `cpt_m10_pilot` steps under the unified 14-checkpoint audit ([2026-12-28-v3-cpt-pass5-audit/REPORT.md](../2026-12-28-v3-cpt-pass5-audit/REPORT.md), RTX 5070 Ti BF16, greedy `T=0, batch=16` + sampled `T=0.6, top_p=0.95, n=5, seed=42`) clarifies the exact trade-off of the pilot run:

| Checkpoint (`sha256`) | HE Greedy | HE `T=0.6` `p@1` / `p@5` (`5/5`) | MBPP Greedy | MBPP `T=0.6` `p@1` / `p@5` | MBPP+ Greedy | MBPP+ `T=0.6` **`p@1`** / `p@5` | **Macro `p@1`** / `p@5` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Parent `v2 m10` (`7107fc9e43`) | **62.20%** | **53.29%** / **73.78%** (`47`) | **67.99%** | **64.13%** / **81.22%** | 55.56% | 52.75% / **70.11%** | 53.02% / **71.94%** |
| `pilot_s1002` (`7b030c4b41`) | 56.71% | 52.20% / 73.78% (`44`) | 66.14% | 62.17% / 79.63% | **57.14%** | 52.59% / **70.11%** | 52.39% / 71.94% |
| **`pilot_s2004`** (`07ca4cafc3`) ★ | 59.15% | 51.83% / 72.56% (**`49`**) | 67.20% | 63.07% / 78.84% | **57.14%** | **54.44%** / **70.11%** | **53.14%** / 71.33% |
| `pilot_s3000` (`2bd64881b5`) | 57.93% | 52.07% / 73.78% (`48`) | 66.40% | 62.43% / 78.84% | 56.35% | 53.81% / 69.05% | 52.94% / 71.41% |

**Revised verdict:**
- **`pilot_s2004` is #1 overall across all 14 Base/CPT checkpoints on strict `MBPP+ T=0.6 pass@1` (`54.44%`, `+1.69 pp` over `m10`) and `Macro T=0.6 pass@1` (`53.14%`), and hits the highest rock-solid `5/5` HumanEval count (`49/164`).**
- However, this gain comes from **mode sharpening, not ceiling expansion**: `pass@5` slightly shrank vs `m10` (`HE 72.56% vs 73.78%`, `MBPP 78.84% vs 81.22%`) and sits `-1.83 pp` behind `v2 m30` (`73.16%` Macro `pass@5`). `pilot_s3000` declines slightly past `s2004` on MBPP+ (`54.44% → 53.81% p@1`, `70.11% → 69.05% p@5`).
