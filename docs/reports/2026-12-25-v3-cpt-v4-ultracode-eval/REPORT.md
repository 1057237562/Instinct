# Instinct V3 CPT v4 UltraCode Evaluation Report (2026-12-25 – 2026-12-26)

Evaluation archive for `CPT v4 UltraCode Pruned Clean 4.0B` (initialized from `instinct_v3_cpt_v3_verified_3b_soup_w4.npz`, `244,155` total steps, `4,000,235,520` tokens, `16K` context, `v2_mxfp8_16k` profile).

## 1. Mid-Run Checkpoint: `step 125,418` (`51.4%`) — Code Selector

Source: [`eval_cpt_v4_ultracode_step125418_vs_v3_soup_w4.json`](eval_cpt_v4_ultracode_step125418_vs_v3_soup_w4.json) (`eval_cpt_selector.py`, RTX 5090, greedy `T=0`, `max_new_tokens=384`, `batch_size=32`).

| Candidate | Step | Weight Health | HumanEval (164) | MBPP Base (378) | Combined | Eval Time |
|---|---:|---|---:|---:|---:|---:|
| `cpt_v3_verified_3b_soup_w4` (baseline) | `183,116` | 355 tensors, 0 NaN/Inf, max\|w\| `4.5149` | `49.39%` (`81/164`) | `64.81%` (`245/378`) | `57.10%` | `242.0s` |
| **`cpt_v4_ultracode_step125418`** | `125,418` | 355 tensors, 0 NaN/Inf, max\|w\| `4.5529` | **`56.71%` (`93/164`)** (+7.32 pp) | **`66.93%` (`253/378`)** (+2.12 pp) | **`61.82%`** (+4.72 pp) | `273.6s` |

- **Winner SHA-256**: `9edc61c7ea17738f463c494bcbd529675489c968e5381ddcd0c456b98330f375`

## 2. Final Checkpoint (`step 244,155`) vs 4-Way Late-Decay Soup — Code Selector

Source: [`v4_final_vs_soup_selector.json`](v4_final_vs_soup_selector.json) (`eval_cpt_selector.py`, RTX 5090, greedy `T=0`, `max_new_tokens=384`, `batch_size=32`, `workers=16`).

- **4-Way Equal Soup Inputs** (`0.25` each, built on CPU via `average_cublas_checkpoints.py`):
  - `p0850` (`step 207,522`, `3,400,040,448` tokens)
  - `p0920` (`step 224,610`, `3,680,010,240` tokens)
  - `p0960` (`step 234,378`, `3,840,049,152` tokens)
  - `final` (`step 244,155`, `4,000,235,520` tokens)

| Candidate | Step | Weight Health | HumanEval (164) | MBPP Base (378) | Combined | Eval Time |
|---|---:|---|---:|---:|---:|---:|
| **`cpt_v4_final`** (**Winner**) | `244,155` | 355 tensors, 0 NaN/Inf, max\|w\| `4.5624` | **`60.37%` (`99/164`)** | **`66.14%` (`250/378`)** | **`63.25%`** | `258.8s` |
| `cpt_v4_soup_w4` | `244,155` (4-way avg) | 355 tensors, 0 NaN/Inf, max\|w\| `4.5620` | `58.54%` (`96/164`) | `65.34%` (`247/378`) | `61.94%` | `281.9s` |

- **Selected CPT v5 Init (`cpt_v4_final`)**: `pretrain_v3_cpt_v4_ultracode_1536.npz`, SHA-256 `fc27bac7d7491cca5e2d6f276ca0e2f0c2e0f33203b1cf033a3347ef37afca8f` (`+1.83 pp` HumanEval, `+0.80 pp` MBPP, `+1.31 pp` Combined over 4-way soup; `+10.98 pp` HumanEval and `+6.15 pp` Combined over CPT v3 soup baseline).
- **`cpt_v4_soup_w4` SHA-256**: `6973df23275c4533a657040d26e37393026bee368a03dd96454f0e9cc69a7626`

## 3. Local 5-Dimension Benchmark Trajectory (`step 192,000` & Final `step 244,155`)

Sources:
- `step 192,000` (`78.6%`): [`v3_cpt_v4_ultracode_step192000_benchmark_summary.json`](v3_cpt_v4_ultracode_step192000_benchmark_summary.json) (`.npz` SHA-256 `f20ae4307ec7e18900395fd92a2a6ebe7034cfe563400581bc7f4f021ca76576`)
- **`final step 244,155` (`100%`)**: [`v3_cpt_v4_ultracode_final_step244155_benchmark_summary.json`](v3_cpt_v4_ultracode_final_step244155_benchmark_summary.json) (`.npz` SHA-256 `fc27bac7d7491cca5e2d6f276ca0e2f0c2e0f33203b1cf033a3347ef37afca8f`, `.pth` SHA-256 `388ac24cfe3d1a94bdd880a31810fc658d97e42785905b711dbf88e8da2f33df`)

Hardware & precision: `scripts/eval_base_suite.py`, local `NVIDIA GeForce RTX 5070 Ti`, `torch.bfloat16`, `max_position_embeddings=16384`, `rope_theta=1000000.0`.

- **Final Weight Health**: `354` PyTorch tensors, `0` NaN/Inf, `global_max_abs = 4.5625` (`model.norm.weight`), `q_norm` RMS `[1.274, 1.536]`, `k_norm` RMS `[1.265, 1.529]`, `1.93 GiB` VRAM weights.

| Dimension / Benchmark | CPT v3 `155,640` | CPT v4 `192,000` | **CPT v4 Final `244,155`** | Δ Final vs CPT v3 |
|---|---:|---:|---:|---:|
| **Code — HumanEval Base** (`164`, T=0) | `50.00%` (`82/164`) | `57.93%` (`95/164`) | **`59.76%` (`98/164`)** *(5090 sel: `60.37%`)* | **`+9.76 pp`** |
| **Code — MBPP Base** (`378`, T=0) | `64.55%` (`244/378`) | `67.46%` (`255/378`) | **`66.93%` (`253/378`)** | **`+2.38 pp`** |
| **Code — MBPP+** (`378`, WASI) | `54.50%` (`206/378`) | `55.82%` (`211/378`) | `54.23%` (`205/378`) | `-0.27 pp` |
| **Math — GSM8K 4-shot** (`300`, `answer_is`) | `45.00%` (`135/300`) | `46.00%` (`138/300`) | `44.67%` (`134/300`) (`94.3%` fmt) | `-0.33 pp` |
| **Knowledge — MMLU 0-shot** (`14,042`) | `27.71%` (STEM `26.39%`) | `26.95%` (STEM `26.83%`) | **`27.35%`** (STEM **`27.31%`**) | `-0.36 pp` (STEM **`+0.92 pp`**) |
| **Reasoning — ARC-Challenge** (`1,172`) | `30.89% / 33.36%` | `29.18% / 32.51%` | `29.01% / 32.94%` (`acc / acc_norm`) | `-1.88 / -0.42 pp` |
| **Reading — BoolQ val** (`3,270`) | `62.48% / 62.26%` | `57.40% / 62.26%` | `57.13% / 62.20%` (`acc / acc_norm`) | `-5.35 / -0.06 pp` |
| **LM — WikiText-2 PPL** (`2K / 4K / 8K / 16K`) | `11.05 / 11.49 / 10.87 / 10.69` | `14.94 / 15.64 / 14.80 / 14.75` | `15.04 / 15.74 / 14.90 / 14.86` (`BPB 1.0707` @2K) | `+3.99` @2K / `+4.17` @16K |

**16K WikiText-2 Position Buckets (`cpt_v4_final`):** `0k–4k: 15.27` | `4k–8k: 14.24` | `8k–12k: 14.82` | `12k–16k: 15.14` (flat across 16K, confirming intact long-context RoPE tracking).

## 4. Key Takeaways & Handoff to CPT v5

- **Major Code Synthesis Gain:** Pure `UltraData-Code L3` CPT pushed 1B base HumanEval from `50.00%` (`82/164`) to **`59.76%` (`98/164`)** locally and **`60.37%` (`99/164`)** on the RTX 5090 selector (`+9.76` to `+10.98 pp`), while improving MMLU STEM (`+0.92 pp`) and MBPP Base (`+2.38 pp`).
- **Expected Pure-Code English Drift:** Zero general English tokens during the 4.0B UltraCode phase shifted WikiText-2 perplexity from `11.05` → `15.04` (@2K) and BoolQ unnormalized accuracy from `62.48%` → `57.13%`, while leaving `BoolQ acc_norm` (`62.20%`) and `ARC-C acc_norm` (`32.94%`) nearly flat.
- **CPT v5 Action:** Confirmed `cpt_v4_final` (`step 244,155`, `fc27bac7...`) as the winning initialization checkpoint for **CPT v5 (`pretrain_v3_cpt_v5_rebalance_clean`, 3.0B tokens, `60%` Code+CP [`55%` Py / `5%` C++], `20%` Math, `20%` General English, `20.33%` `4K–16K`)**, aimed at restoring general English comprehension and fluency while preserving the ~60% HumanEval code ceiling.


---

## 2026-12-28 Robust `pass@5` Re-Evaluation Addendum

Under the unified 14-checkpoint Base/CPT audit ([2026-12-28-v3-cpt-pass5-audit/REPORT.md](../2026-12-28-v3-cpt-pass5-audit/REPORT.md), RTX 5070 Ti BF16, greedy `T=0, batch=16` + sampled `T=0.6, top_p=0.95, n=5, seed=42`), **`cpt_v4_ultracode_final` ranks #2 overall on Macro `pass@5` (`72.90%`)**, **tied #1 overall on HumanEval `pass@5` (`76.22%`, `125/164`)**, and **#1 overall on MBPP `T=0.6 pass@1` (`65.34%`)** — actually **beating** `CPT v6-L3CoT v2 m10` (`73.78%` HE `pass@5`, `71.94%` Macro `pass@5`) on ceiling despite trailing it in greedy HumanEval (`59.76%` vs `62.20%`):

| Checkpoint (`sha256`) | HE Greedy | HE `T=0.6` `p@1` / **`p@5`** | MBPP Greedy | MBPP `T=0.6` **`p@1`** / `p@5` | MBPP+ Greedy | MBPP+ `T=0.6` `p@1` / `p@5` | Macro `p@1` / **`p@5`** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cpt_v4_ultracode_final` (`388ac24cfe`) | 59.76% | 52.32% / **76.22%** | 67.46% | **65.34%** / 80.95% | 54.76% | 53.49% / 69.58% | 52.90% / **72.90%** |
