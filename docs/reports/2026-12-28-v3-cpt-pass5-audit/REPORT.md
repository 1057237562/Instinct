# Instinct V3 | Complete 14-Checkpoint Base & CPT Robust `pass@5` Audit (2026-12-28)

**Bottom line:** Re-evaluating all **14 preserved Base & CPT checkpoints** on identical hardware (local RTX 5070 Ti, BF16, `model_v3`) under **both deterministic greedy (`T=0, batch=16`) and low-variance sampled `n=5` (`T=0.6, top_p=0.95, seed=42`)** across official **HumanEval (164)** and **EvalPlus v0.2.0 MBPP / MBPP+ (378)** exposes major greedy rank-reversals:

- **True #1 RLVR Ceiling Champion (`Macro pass@5`):** **`CPT v6-L3CoT v2 m30` (`step 9,000`)** — **`73.16%`** Macro `pass@5` (`76.22%` HumanEval `pass@5` tied #1, `70.11%` MBPP+ `pass@5`, `53.12%` MBPP+ `T=0.6 pass@1`), beating previously favored `m10` by **`+2.44 pp`** (`+4` net tasks) on HumanEval `pass@5` and **`+1.22 pp`** on Macro `pass@5`.
- **True #2 Ceiling Giant:** **`CPT v4 UltraCode Final` (`step 244,155`)** — **`72.90%`** Macro `pass@5` (`76.22%` HumanEval `pass@5` tied #1, **`65.34%`** MBPP `T=0.6 pass@1` #1, `53.49%` MBPP+ `T=0.6 pass@1` #3).
- **True #1 Strict Edge-Case Precision (`Macro Sampled pass@1`):** **`CPT m10 Pilot step 2004`** — **`53.14%`** Macro `T=0.6 pass@1` (#1) and **`54.44%`** MBPP+ `T=0.6 pass@1` (#1, `+1.69 pp` above its `m10` parent), achieving the highest rock-solid `5/5` HumanEval count (`49/164`) — though sharpening narrowed its exploration ceiling (`72.56%` HE `pass@5`, `-3.66 pp` behind `m30`/`v4`).
- **`CPT v6-L3CoT v2 m39` (`step 15,000`) Degradation Confirmed Real:** Not greedy noise — `m30 → m39` drops **`-2.44 pp`** HE `pass@5` (`6 vs 2` paired loss), **`-1.33 pp`** MBPP+ `pass@5` (`15 vs 10` paired loss), and **`-1.88 pp`** Macro `pass@5` (`73.16% → 71.28%`).
- **Why Greedy `T=0` Alone Misled Base Selection:** Across the 13 post-Stage-1 checkpoints, Spearman rank correlation between greedy `T=0` and `pass@5` is only **`ρ = 0.610`** on HumanEval and **`ρ = 0.066`** (near zero) on MBPP+. Moreover, even deterministic greedy `T=0` on `N=164` is fragile to BF16 batch-GEMM rounding: on `v2 m10`, simply changing `batch_size` `16 → 32 → 64` shifted greedy HumanEval **`62.20% → 59.76% → 59.15%` (`-3.05 pp`)**.

---

## 1. Locked Evaluation Protocol

Executed via [scripts/eval_cpt_pass5.py](../../../scripts/eval_cpt_pass5.py) on local RTX 5070 Ti (BF16, `inference_compile=auto`, static cache cleared between phases, zero OOM/fallback, 12-worker pipelined grading, ~6.4 min/checkpoint, 1h30m total):

- **HumanEval (164 tasks, `prompt_style=base`, `max_new_tokens=512`, `timeout=3.0s`):**
  - Greedy: `T=0.0, n=1, batch_size=16, seed=42` (exact bit-for-bit parity with historical `eval_base_suite.py`; verified `m10 = 102/164 = 62.20%`, `stage2_732k = 79/164 = 48.17%`).
  - Sampled: `T=0.6, top_p=0.95, n=5, batch_size=48, seed=42` (820 draws/ckpt; unbiased `pass@1` and `pass@5`; `distinct_completion_ratio = 0.89–0.95`).
- **MBPP & MBPP+ (all 378 official EvalPlus v0.2.0 tasks, `prompt_style=base`, `max_new_tokens=384`, WASI sandbox):**
  - Greedy: `T=0.0, n=1, batch_size=16, seed=42`.
  - Sampled: `T=0.6, top_p=0.95, n=5, batch_size=48, seed=42` (1,890 draws/ckpt; unbiased `pass@1` and `pass@5`; `distinct_completion_ratio = 0.99–1.00`).
- **Composite Metrics:** `Macro p@1 = (HE T=0.6 p@1 + MBPP+ T=0.6 p@1) / 2` and `Macro p@5 = (HE T=0.6 p@5 + MBPP+ T=0.6 p@5) / 2`.
- **Full machine-readable JSON:** [all_summaries.json](all_summaries.json) (includes exact checkpoint & config SHA-256s, solved histograms, outcomes, and timings).

---

## 2. Master 14-Checkpoint Leaderboard (Chronological Lineage)

| Checkpoint | SHA-256 (10) | HE Greedy | HE `T=0.6` `p@1` | HE `T=0.6` **`p@5`** | MBPP Greedy | MBPP `T=0.6` `p@1` | MBPP `T=0.6` **`p@5`** | MBPP+ Greedy | MBPP+ `T=0.6` `p@1` | MBPP+ `T=0.6` **`p@5`** | **Macro `p@1`** | **Macro `p@5`** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `stage1_wsd_stable_ckpt5` | `21dba2627a` | 24.39% | 22.20% | 38.41% | 47.62% | 40.16% | 61.38% | 38.89% | 32.75% | 53.97% | 27.47% | 46.19% |
| `stage2_decay_732k` | `157c073589` | 48.17% | 42.80% | 67.68% | 65.34% | 60.48% | 80.42% | 53.44% | 49.21% | 69.05% | 46.01% | 68.37% |
| `cpt_v3_verified_3b_final` | `a29beba767` | 46.34% | 48.05% | 70.73% | 65.87% | 62.86% | 81.48% | 53.44% | 51.11% | 70.11% | 49.58% | 70.42% |
| `cpt_v3_verified_3b_soup_w4` | `7e231b4346` | 48.17% | 48.05% | 74.39% | 65.61% | 61.85% | 79.89% | 53.44% | 51.01% | 69.84% | 49.53% | 72.12% |
| **`cpt_v4_ultracode_final`** | `388ac24cfe` | 59.76% | 52.32% | **76.22%** | 67.46% | **65.34%** | 80.95% | 54.76% | 53.49% | 69.58% | 52.90% | 72.90% |
| `cpt_v5_rebalance_m12` | `0d50166120` | 47.56% | 41.95% | 65.24% | **69.84%** | 62.96% | 81.48% | 56.35% | 51.22% | 69.58% | 46.58% | 67.41% |
| `cpt_v6_l3cot_m08` | `d6a8ee2dc1` | 56.71% | 50.85% | 75.00% | 68.25% | 62.91% | 78.84% | 55.82% | 51.90% | 67.99% | 51.38% | 71.49% |
| **`cpt_v6_l3cot_v2_m10`** | `7107fc9e43` | **62.20%** | **53.29%** | 73.78% | 67.99% | 64.13% | 81.22% | 55.56% | 52.75% | 70.11% | 53.02% | 71.94% |
| `cpt_v6_l3cot_v2_m20` | `c3fecc401b` | 58.54% | 51.59% | 71.34% | 68.78% | 63.97% | **82.54%** | 56.08% | 52.54% | **70.90%** | 52.06% | 71.12% |
| **`cpt_v6_l3cot_v2_m30`** ★ | `a9168dbc83` | 59.15% | 52.68% | **76.22%** | 67.46% | 64.39% | 80.69% | 56.35% | 53.12% | 70.11% | 52.90% | **73.16%** |
| `cpt_v6_l3cot_v2_m39` | `1934595cf2` | 59.15% | 52.20% | 73.78% | 66.93% | 64.02% | 80.16% | 55.56% | 52.49% | 68.78% | 52.34% | 71.28% |
| `cpt_m10_pilot_s1002` | `7b030c4b41` | 56.71% | 52.20% | 73.78% | 66.14% | 62.17% | 79.63% | **57.14%** | 52.59% | 70.11% | 52.39% | 71.94% |
| **`cpt_m10_pilot_s2004`** ★ | `07ca4cafc3` | 59.15% | 51.83% | 72.56% | 67.20% | 63.07% | 78.84% | **57.14%** | **54.44%** | 70.11% | **53.14%** | 71.33% |
| `cpt_m10_pilot_s3000` | `2bd64881b5` | 57.93% | 52.07% | 73.78% | 66.40% | 62.43% | 78.84% | 56.35% | 53.81% | 69.05% | 52.94% | 71.41% |

**All-14 Oracle Union (combined ceiling across the CPT family):**
- **HumanEval:** **`148/164` (`90.24%`)** · **MBPP:** **`345/378` (`91.27%`)** · **MBPP+:** **`315/378` (`83.33%`)**

---

## 3. Rock-Solid (`5/5`) vs Frontier (`1–4/5`) Stability Histograms

For downstream RLVR, `5/5` tasks are already saturated, while `1–4/5` frontier tasks provide the exact non-zero-variance learning signal:

| Checkpoint | HE `5/5` | HE Frontier (`1–4/5`) | HE `0/5` | HE `pass@5` | MBPP+ `5/5` | MBPP+ Frontier (`1–4/5`) | MBPP+ `0/5` | MBPP+ `pass@5` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `stage1_wsd_stable_ckpt5` | 15 | 48 | 101 | 63/164 | 46 | 158 | 174 | 204/378 |
| `stage2_decay_732k` | 30 | 81 | 53 | 111/164 | 100 | 161 | 117 | 261/378 |
| `cpt_v3_verified_3b_final` | 40 | 76 | 48 | 116/164 | 112 | 153 | 113 | 265/378 |
| `cpt_v3_verified_3b_soup_w4` | 40 | 82 | 42 | 122/164 | 106 | 158 | 114 | 264/378 |
| `cpt_v4_ultracode_final` | 43 | 82 | **39** | **125/164** | **134** | 129 | 115 | 263/378 |
| `cpt_v5_rebalance_m12` | 35 | 72 | 57 | 107/164 | 110 | 153 | 115 | 263/378 |
| `cpt_v6_l3cot_m08` | 39 | **84** | 41 | 123/164 | 122 | 135 | 121 | 257/378 |
| `cpt_v6_l3cot_v2_m10` | 47 | 74 | 43 | 121/164 | 128 | 137 | 113 | 265/378 |
| `cpt_v6_l3cot_v2_m20` | 43 | 74 | 47 | 117/164 | 121 | 147 | **110** | **268/378** |
| **`cpt_v6_l3cot_v2_m30`** | 43 | 82 | **39** | **125/164** | 127 | 138 | 113 | 265/378 |
| `cpt_v6_l3cot_v2_m39` | 41 | 80 | 43 | 121/164 | 130 | 130 | 118 | 260/378 |
| `cpt_m10_pilot_s1002` | 44 | 77 | 43 | 121/164 | 116 | 149 | 113 | 265/378 |
| **`cpt_m10_pilot_s2004`** | **49** | 70 | 45 | 119/164 | 133 | 132 | 113 | 265/378 |
| `cpt_m10_pilot_s3000` | 48 | 73 | 43 | 121/164 | 127 | 134 | 117 | 261/378 |

---

## 4. Major Rank Reversals & Paired Analysis

### Rank Correlation Between Greedy and `pass@5` (13 Post-Stage-1 Checkpoints)
- **HumanEval:** `Spearman(greedy, sampled p@1) = 0.885`, `Spearman(greedy, pass@5) = 0.610`, `Spearman(p@1, pass@5) = 0.654`.
- **MBPP+:** `Spearman(greedy, sampled p@1) = 0.577`, **`Spearman(greedy, pass@5) = 0.066`**, `Spearman(p@1, pass@5) = 0.121`.
- **Greedy `batch_size` fragility check on `v2 m10` HumanEval:** `batch_size=16 → 102/164 (62.20%)`, `batch_size=32 → 98/164 (59.76%)`, `batch_size=64 → 97/164 (59.15%)` (`-3.05 pp` from BF16 batch-GEMM rounding on 5 borderline tasks: `HumanEval/10, 62, 103, 118, 134`).

### Key Paired `pass@5` Comparisons
1. **`v2 m30` vs `v2 m10`:**
   - HE `pass@5`: `125` vs `121` (`10` `m30`-only vs `6` `m10`-only, **net `+4`**, union `131/164`).
   - MBPP+ `pass@5`: `265` vs `265` (`13` vs `13`, union `278/378`), while `m30` beats `m10` on both MBPP+ greedy (`56.35%` vs `55.56%`) and MBPP+ `T=0.6 pass@1` (`53.12%` vs `52.75%`).
2. **`v2 m30` vs `v2 m39`:**
   - HE `pass@5`: `125` vs `121` (`6` vs `2`, **net `+4`**).
   - MBPP+ `pass@5`: `265` vs `260` (`15` vs `10`, **net `+5`**).
   - Confirms late-stage CPT past `step 9,000 → 15,000` genuinely degraded both ceilings and sampled `pass@1`.
3. **`v2 m30` vs `v4 UltraCode Final`:**
   - HE `pass@5`: `125` vs `125` (`11` vs `11`, union `136/164`); MBPP+ `pass@5`: `265` vs `263` (`16` vs `14`, **net `+2`**, union `279/378`).
   - Both are tied at the top of the CPT ceiling, with `v2 m30` also preserving English/general health (per its 5-dim report) whereas `v4` had pure-code WikiText-2 drift.
4. **`CPT v3 Soup w4` vs `Stage 2 Decay 732k` (Greedy-Hidden Gain):**
   - Greedy HE was identical (`48.17%` vs `48.17%`) and greedy MBPP+ was identical (`53.44%` vs `53.44%`).
   - Sampled `pass@5` uncovered a massive **`+11` net HE tasks (`23 vs 12`, `+6.71 pp`)** and **`+3` net MBPP+ tasks (`22 vs 19`)**, making `CPT v3 soup_w4` #3 overall on Macro `pass@5` (`72.12%`, ahead of `m10`'s `71.94%`).
5. **`CPT v5 Rebalance m12` (Greedy Illusion Exposed):**
   - Greedy MBPP (`69.84%`) looked #1 overall, yet sampled `T=0.6` reveals `v5 m12` dropped to `41.95% / 65.24%` on HumanEval (below `Stage 2 732k`'s `42.80% / 67.68%`) and `51.22%` on MBPP+ `pass@1` (trailing `v4`, `m10`, `m30`, and `m10_pilot`).
6. **`CPT m10 Pilot s1002 → s2004 → s3000`:**
   - `s2004` peaks at **`54.44%` MBPP+ `T=0.6 pass@1`** (#1 overall, `+1.69 pp` over `m10`), **`53.14%` Macro `T=0.6 pass@1`** (#1 overall), and **`49/164` rock-solid `5/5` HE tasks** (#1 overall), while trading away `~2–4` frontier `pass@5` tasks vs `m10`/`m30`. `s3000` regresses slightly from `s2004` on MBPP+ (`54.44% → 53.81% p@1`, `70.11% → 69.05% p@5`).

---

## 5. Updated CPT Selection Recommendations

1. **Best Overall Base for Downstream SFT + RLVR:** **`CPT v6-L3CoT v2 m30` (`step 9,000`, `a9168dbc83`)** — #1 Macro `pass@5` (`73.16%`), tied #1 HumanEval `pass@5` (`76.22%`), strong MBPP+ (`53.12% p@1 / 70.11% p@5`), and preserves general English/Math balance without `v4`'s WT2 drift or `m39`'s late degradation.
2. **Best Pure-Code Alternative / Soup Partner:** **`CPT v4 UltraCode Final` (`388ac24cfe`)** (`72.90%` Macro `pass@5`, `65.34%` MBPP `p@1`); note the `m30 ∪ v4` union already reaches `136/164` HE and `279/378` MBPP+.
3. **Best Direct Base-Completion Precision:** **`CPT m10 Pilot step 2004` (`07ca4cafc3`)** (`53.14%` Macro `p@1`, `54.44%` MBPP+ `p@1`, `49/164` rock-solid `5/5` HE).
4. **Permanent Evaluation Rule:** Never select CPT milestones by greedy `T=0` HumanEval/MBPP alone — always pair greedy (`batch_size=16`) with `T=0.6, n=5` (`pass@1` + `pass@5`) using [scripts/eval_cpt_pass5.py](../../../scripts/eval_cpt_pass5.py).
