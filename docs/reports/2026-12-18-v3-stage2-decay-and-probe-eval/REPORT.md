# Instinct V3 Stage 2 Decay & Fast SFT Probe Evaluation Summary (2026-12-18)

Summary of base pretraining benchmarks across V3 Stage 1 (40B ckpt5) and Stage 2 Decay (steps 198,000 -> 690,000), plus the LiveCodeBench `release_v6` fast SFT probe on step 690,000.

## 1. Stage 1 -> Stage 2 Decay Base Benchmark Progression

Source JSONs archived in this directory:
- `v3_stage1_40b_ckpt5_benchmark_summary.json`
- `v3_stage2_step198000_benchmark_summary.json`
- `v3_stage2_step378000_benchmark_summary.json`
- `v3_stage2_step546000_benchmark_summary.json`
- `v3_stage2_step690000_benchmark_summary.json`

| Checkpoint | WikiText-2 PPL (ctx 2048) | WikiText-2 PPL (ctx 4096) | WikiText-2 PPL (ctx 8192) | WikiText-2 PPL (ctx 16384) | ARC-C (acc / acc_norm) | BoolQ (acc / acc_norm) | MMLU 0-shot (n=14042) | GSM8K 4-shot (n=300) | MBPP Base / MBPP+ (n=378) | HumanEval Base (n=164) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stage 1 40B ckpt5 | 14.090 | 14.966 | — | — | 0.2867 / 0.3072 | 0.6171 / 0.6220 | 0.2885 | 0.0967 (29/300) | 0.4841 / 0.3968 | — |
| Stage 2 step 198,000 | 13.825 | 14.404 | 13.576 | 13.378 | 0.2705 / 0.2995 | 0.5972 / 0.6217 | 0.2604 | 0.2800 (84/300) | 0.5476 / 0.4577 | — |
| Stage 2 step 378,000 | 13.024 | 13.586 | 12.845 | 12.681 | 0.2901 / 0.3217 | 0.6168 / 0.6217 | 0.2598 | 0.3200 (96/300) | 0.6138 / 0.5000 | — |
| Stage 2 step 546,000 | 12.401 | 12.936 | 12.201 | 12.013 | 0.3140 / 0.3422 | 0.6092 / 0.6211 | 0.2653 | 0.3833 (115/300) | 0.6402 / 0.5212 | — |
| Stage 2 step 690,000 | 11.915 | 12.428 | 11.745 | 11.571 | 0.3097 / 0.3362 | 0.6205 / 0.6220 | 0.2811 | 0.4133 (124/300) | 0.6508 / 0.5212 | 0.4817 |

### WikiText-2 16k Position Buckets (Stage 2 Step 690,000)
- `0k-4k`: PPL `11.914` (`avg_nll=2.4777`, `tokens=90112`)
- `4k-8k`: PPL `11.331` (`avg_nll=2.4276`, `tokens=90112`)
- `8k-12k`: PPL `11.609` (`avg_nll=2.4518`, `tokens=87887`)
- `12k-16k`: PPL `11.433` (`avg_nll=2.4365`, `tokens=85995`)

## 2. LiveCodeBench `release_v6` Fast SFT Probe (Step 690k)

Source JSONs archived in this directory:
- `v3_step690k_fast_sft_probe_release_v6_union_summary.json` (175-task subset)
- `v3_step690k_fast_sft_probe_release_v6_full1055_union_summary.json` (full 1055 tasks)

### 175-Task Subset (`v3_step690k_fast_sft_probe_release_v6_union_summary.json`)
- `nothink`: `25` passed
- `think`: `30` passed
- `union`: `38 / 175` (`0.2171`)
- By difficulty: `easy` `31/43`, `medium` `7/52`, `hard` `0/80`
- By platform: `atcoder` `26/112`, `leetcode` `12/63`

### Full 1,055-Task Split (`v3_step690k_fast_sft_probe_release_v6_full1055_union_summary.json`)
- `nothink`: `176` passed
- `think`: `221` passed
- `union`: `270 / 1055` (`0.2559`)
- By difficulty: `easy` `196/322`, `medium` `69/383`, `hard` `5/350`
- By platform: `atcoder` `148/602`, `codeforces` `2/9`, `leetcode` `120/444`
