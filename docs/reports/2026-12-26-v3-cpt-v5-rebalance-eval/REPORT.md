# Instinct V3 CPT v5 Rebalance Validation Report (2026-12-26)

Live milestone validation archive for **`CPT v5 Rebalance Clean 3.0B`** (initialized from `cpt_v4_final` `step 244,155`, `183,116` total steps, `16K` context, `60%` Code+CP [`55%` Py / `5%` C++], `20%` Math, `20%` General English, `0%` ZH, `20.33%` `4K–16K`).

## 1. Validation Gates (vs `CPT v4 Final step 244,155`)

- **English Fluency & Comprehension Recovery:** WikiText-2 PPL dropping cleanly from `15.04` (`@2K`) / `14.86` (`@16K`) back toward `<= 12.0` early and `<= 11.3` by `50%+`, alongside `BoolQ` (`57.13%` → `>= 60%`), `ARC-C`, and `MMLU` gains.
- **Code Protection Guardrail:** HumanEval Base holding `>= 57.0%` early and `>= 59–61%` late; MBPP Base `>= 65.5%`; MBPP+ recovering above `55%` as defensive `raise ValueError` over-sharpening relaxes.
- **Math Protection Guardrail:** GSM8K 4-shot holding `>= 44.0%` (targeting `46–49%`).

## 2. 5-Dimension Milestone Trajectory (Local RTX 5070 Ti, BF16)

| Checkpoint | Progress | HumanEval (164) | MBPP Base (378) | MBPP+ (378) | GSM8K (300) | MMLU (STEM) | ARC-C (acc/norm) | BoolQ (acc/norm) | WikiText-2 (2K / 16K) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CPT v3 `155,640` | prior | 50.00% (`82/164`) | 64.55% (`244/378`) | 54.50% (`206/378`) | 45.00% (`135/300`) | 27.71% (`26.39%`) | 30.89% / 33.36% | 62.48% / 62.26% | 11.05 / 10.69 |
| CPT v4 Final `244,155` (init) | 0.0% (init) | 59.76% (`98/164`) | 66.93% (`253/378`) | 54.23% (`205/378`) | 44.67% (`134/300`) | 27.35% (`27.31%`) | 29.01% / 32.94% | 57.13% / 62.20% | 15.04 / 14.86 |
| **CPT v5 `m12` (`step 21,000`)** | 11.5% | **47.56%** (`78/164`) | **70.11%** (`265/378`) | **56.35%** (`213/378`) | **44.33%** (`133/300`) | 28.83% (`26.83%`) | 31.48% / 33.19% | 60.46% / 65.60% | **11.95 / 11.63** |
| **CPT v5 `m20` (`step 36,000`)** | 19.7% | **45.73%** (`75/164`) | **65.87%** (`249/378`) | **53.97%** (`204/378`) | **42.33%** (`127/300`) | 28.62% (`26.86%`) | 31.31% / 33.62% | 58.35% / 64.53% | **11.65 / 11.34** |
| CPT v5 `m30` (`target >= 54,000`, resume) | ~29% | Pending | — | — | — | — | — | — | — |
| CPT v5 `p0500` (`target >= 91,558`, native) | ~50% | Pending | — | — | — | — | — | — | — |
| CPT v5 `m75` (`target >= 138,000`, resume) | ~75% | Pending | — | — | — | — | — | — | — |
| CPT v5 `p0850` (`target >= 155,649`, native) | ~85% | Pending | — | — | — | — | — | — | — |
| CPT v5 `p0920` (`target >= 168,467`, native) | ~92% | Pending | — | — | — | — | — | — | — |
| CPT v5 `p0960` (`target >= 175,791`, native) | ~96% | Pending | — | — | — | — | — | — | — |
| CPT v5 `final` (`target >= 183,116`, final) | ~100% | Pending | — | — | — | — | — | — | — |

## 3. Milestone Execution Schedule & Artifacts

- **Zero-downtime milestones (`m15`, `m30`, `m75`)**: Extracted on AutoDL CPU directly from the latest atomic `/dev/shm` resume checkpoint (`save_interval=3000`, zero GPU interruption), evaluated locally on RTX 5070 Ti (`scripts/eval_base_suite.py`).
- **Native snapshots (`p0500`, `p0850`, `p0920`, `p0960`, `final`)**: Saved natively by `train_cublas.py` (`--milestone_fracs 0.50,0.85,0.92,0.96`), evaluated remotely by `v5_milestone_eval_scheduler.py` and mirrored into this local 5-dimension report.

### Archived Milestone Details

- **`m12` (`step 21,000`, `2026-12-26 12:08:12`):** [`v3_cpt_v5_rebalance_m12_step21000_benchmark_summary.json`](v3_cpt_v5_rebalance_m12_step21000_benchmark_summary.json) | `.npz` SHA-256 `8ee148e1c150675d...` | Gates: WARN_CODE_HE: HumanEval=47.56% (< 56.5% guardrail)
- **`m20` (`step 36,000`, `2026-12-26 14:06:15`):** [`v3_cpt_v5_rebalance_m20_step36000_benchmark_summary.json`](v3_cpt_v5_rebalance_m20_step36000_benchmark_summary.json) | `.npz` SHA-256 `c6a91effe73d84e4...` | Gates: WARN_CODE_HE: HumanEval=45.73% (< 56.5% guardrail); WARN_MATH_GSM8K: GSM8K=42.33% (< 43.0% guardrail)

## 4. Mode-Connectivity Check: `50/50 soup(v4_final, m12)`

Source: [`v3_soup_v4final_v5m12_w50_50_benchmark_summary.json`](v3_soup_v4final_v5m12_w50_50_benchmark_summary.json) (`0.50 * v4_final + 0.50 * v5_m12`, RTX 5070 Ti, BF16).

| Checkpoint | HumanEval (164) | MBPP Base (378) | MBPP+ (378) | GSM8K (300) | MMLU (STEM) | ARC-C (acc/norm) | BoolQ (acc/norm) | WikiText-2 (2K / 16K) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CPT v4 Final (`244k`) | `59.76%` (`98`) | `66.93%` (`253`) | `54.23%` (`205`) | `44.67%` (`134`) | `27.35%` (`27.31%`) | `29.01% / 32.94%` | `57.13% / 62.20%` | `15.04 / 14.86` |
| CPT v5 `m12` (`21k`) | `47.56%` (`78`) | `70.11%` (`265`) | `56.35%` (`213`) | `44.33%` (`133`) | `28.83%` (`26.83%`) | `31.48% / 33.19%` | `60.46% / 65.60%` | `11.95 / 11.63` |
| **`50/50 soup(v4_final, m12)`** | **`53.66%` (`88`)** | **`68.52%` (`259`)** | **`56.35%` (`213`)** | **`46.33%` (`139`)** | **`28.09%` (`26.99%`)** | **`29.95% / 33.87%`** | **`61.28% / 62.72%`** | **`12.68 / 12.41`** |
| `65/35 soup(v4_final, m12)` | `53.05%` (`87`) | `69.05%` (`261`) | **`56.88%` (`215`)** | `46.00%` (`138`) | `27.80%` (`27.47%`) | `29.86% / 33.87%` | `60.21% / 61.99%` | `13.17 / 12.91` |

Selected **`50/50 soup(v4_final, m12)`** (wins 6/8 metrics, including HumanEval `53.66%`, GSM8K `46.33%`, MMLU `28.09%`, BoolQ `61.28% / 62.72%`, WikiText-2 `12.68 / 12.41`) as init for **CPT v5b Cooldown (`1.5B` tokens, `6e-6 -> 3e-7` cosine)**.


---

## 2026-12-28 Robust `pass@5` Re-Evaluation Addendum

Under the unified 14-checkpoint Base/CPT audit ([2026-12-28-v3-cpt-pass5-audit/REPORT.md](../2026-12-28-v3-cpt-pass5-audit/REPORT.md), RTX 5070 Ti BF16, greedy `T=0, batch=16` + sampled `T=0.6, top_p=0.95, n=5, seed=42`), **`cpt_v5_rebalance_m12`'s greedy MBPP peak (`69.84%`) did not translate to sampled MBPP+ `pass@1` or HumanEval ceiling** — its HumanEval `pass@5` (`65.24%`) fell below `Stage 2 Decay 732k` (`67.68%`) and `-10.98 pp` behind `v4`/`v2 m30` (`76.22%`), confirming why souping with `v4` was essential:

| Checkpoint (`sha256`) | HE Greedy | HE `T=0.6` `p@1` / `p@5` | MBPP Greedy | MBPP `T=0.6` `p@1` / `p@5` | MBPP+ Greedy | MBPP+ `T=0.6` `p@1` / `p@5` | Macro `p@1` / `p@5` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cpt_v5_rebalance_m12` (`0d50166120`) | 47.56% | 41.95% / 65.24% | 69.84% | 62.96% / 81.48% | 56.35% | 51.22% / 69.58% | 46.58% / 67.41% |
