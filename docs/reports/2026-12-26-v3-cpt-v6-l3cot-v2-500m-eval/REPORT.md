# Instinct V3 CPT v6-L3CoT v2 (500M Uniform 80/10/10 Uncompressed-ArgsCoT) Validation Report

Initialized directly from **`CPT v4 Final`** (`59.76% HE / 66.93% MBPP / 15.04 WT2`), `30,517` microsteps (`500M` tok @ 16K, `~3.8h` RTX 5090), **`2e-6 -> 1e-7` cosine**, **`--adam_embed_lr_scale 0.10`**, `80%` Uncompressed `v4/v5`-matched Long Code (`70% l3_py` + `5% cp_py` + `5% l3_cpp`, `0% codeio`; **uniform `max_dev=0.62pp`, Args=83.8%, Hash=97.9%, `0% l2_py`, `0` CJK, `0` 3rd-party imports, `0` `raise`**) + `10%` Math + `10%` Clean English.

## Trajectory (Every ~16% Pull-and-Benchmark, Local RTX 5070 Ti BF16)

| Checkpoint | Progress | HumanEval (164) | MBPP Base (378) | MBPP+ (378) | Args% / Raise% | GSM8K (300) | MMLU | BoolQ norm | WT2 (2K / 16K) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Init `CPT v4 Final` (`244k`) | 0.0% (init) | 59.76% (`98/164`) | 66.93% (`253/378`) | 54.23% (`205/378`) | 98.4% / 13.5% | 44.67% | 27.35% | 62.20% | 15.04 / 14.86 |
| **CPT v6-L3CoT v2 `m10` (`step 3,000`)** | 9.8% | **62.20%** (`102/164`) | **67.72%** (`256/378`) | **55.29%** (`209/378`) | 98.4% / 9.0% | 44.67% | 26.99% | 62.17% | **14.22 / 13.98** |
| **CPT v6-L3CoT v2 `m20` (`step 6,000`)** | 19.7% | **58.54%** (`96/164`) | **67.20%** (`254/378`) | **55.82%** (`211/378`) | 98.2% / 8.2% | — | — | — | **13.98 / 13.73** |
| **CPT v6-L3CoT v2 `m30` (`step 9,000`)** | 29.5% | **59.15%** (`97/164`) | **67.46%** (`255/378`) | **56.61%** (`214/378`) | 98.2% / 7.7% | — | — | — | **13.84 / 13.58** |
| **CPT v6-L3CoT v2 `m39` (`step 15,000`)** | 49.2% | **59.15%** (`97/164`) | **66.40%** (`251/378`) | **55.29%** (`209/378`) | 98.4% / 6.1% | 41.67% | 27.34% | 62.26% | **13.66 / 13.39** |
| CPT v6-L3CoT v2 `m59` (`target >= 18,000`, resume) | ~59% | Pending | — | — | — | — | — | — | — |
| CPT v6-L3CoT v2 `m79` (`target >= 24,000`, resume) | ~79% | Pending | — | — | — | — | — | — | — |
| CPT v6-L3CoT v2 `final` (`target >= 30,517`, final) | ~100% | Pending | — | — | — | — | — | — | — |
| CPT v6-L3CoT v2 `soup_w4` (`target >= 30,517`, soup) | ~100% | Pending | — | — | — | — | — | — | — |

## Archived Milestones

- **`m10` (`step 3,000`, `2026-12-26 21:51:49`):** [`v3_cpt_v6_l3cot_v2_m10_step3000_benchmark_summary.json`](v3_cpt_v6_l3cot_v2_m10_step3000_benchmark_summary.json) | `.npz` SHA `afa6fd8fc3d01260...` | Gates: PASS (all gates green)
- **`m20` (`step 6,000`, `2026-12-26 22:15:09`):** [`v3_cpt_v6_l3cot_v2_m20_step6000_benchmark_summary.json`](v3_cpt_v6_l3cot_v2_m20_step6000_benchmark_summary.json) | `.npz` SHA `bb7d9948bd9ec0ff...` | Gates: PASS (all gates green)
- **`m30` (`step 9,000`, `2026-12-26 22:47:19`):** [`v3_cpt_v6_l3cot_v2_m30_step9000_benchmark_summary.json`](v3_cpt_v6_l3cot_v2_m30_step9000_benchmark_summary.json) | `.npz` SHA `af140a6ac36cefc1...` | Gates: WARN_MBPP: MBPP=67.46% (< 68.0%)
- **`m39` (`step 15,000`, `2026-12-26 23:29:29`):** [`v3_cpt_v6_l3cot_v2_m39_step15000_benchmark_summary.json`](v3_cpt_v6_l3cot_v2_m39_step15000_benchmark_summary.json) | `.npz` SHA `96ab64db9da3aebe...` | Gates: WARN_MBPP: MBPP=66.40% (< 68.0%)



---

## 2026-12-28 Robust `pass@5` Re-Evaluation Addendum (**Rank Reversal: `m30` Beats `m10` on Ceiling; `m39` Degradation Confirmed**)

Re-evaluating all four `v2` milestones (`m10`, `m20`, `m30`, `m39`) under the unified 14-checkpoint audit ([2026-12-28-v3-cpt-pass5-audit/REPORT.md](../2026-12-28-v3-cpt-pass5-audit/REPORT.md), RTX 5070 Ti BF16, greedy `T=0, batch=16` + sampled `T=0.6, top_p=0.95, n=5, seed=42`) **updates the milestone selection verdict**:

| Milestone (`sha256`) | HE Greedy | HE `T=0.6` `p@1` / **`p@5`** | MBPP Greedy | MBPP `T=0.6` `p@1` / **`p@5`** | MBPP+ Greedy | MBPP+ `T=0.6` `p@1` / **`p@5`** | Macro `p@1` / **`p@5`** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `m10` (`step 3k`, `7107fc9e43`) | **62.20%** | **53.29%** / 73.78% | 67.99% | 64.13% / 81.22% | 55.56% | 52.75% / 70.11% | **53.02%** / 71.94% |
| `m20` (`step 6k`, `c3fecc401b`) | 58.54% | 51.59% / 71.34% | **68.78%** | 63.97% / **82.54%** | 56.08% | 52.54% / **70.90%** | 52.06% / 71.12% |
| **`m30` (`step 9k`, `a9168dbc83`)** ★ | 59.15% | 52.68% / **76.22%** | 67.46% | **64.39%** / 80.69% | **56.35%** | **53.12%** / 70.11% | 52.90% / **73.16%** |
| `m39` (`step 15k`, `1934595cf2`) | 59.15% | 52.20% / 73.78% | 66.93% | 64.02% / 80.16% | 55.56% | 52.49% / 68.78% | 52.34% / 71.28% |

**Revised conclusions:**
1. **`m30` (`step 9,000`) is the true #1 overall CPT ceiling base (`73.16%` Macro `pass@5`, tied #1 overall on HE `pass@5` = `76.22%`):** Paired `pass@5` shows `m30` beats `m10` by `+4` net HE tasks (`10 vs 6`, `125 vs 121`) while tying MBPP+ `pass@5` (`265 vs 265`) and beating `m10` on both MBPP+ greedy (`+0.79 pp`) and MBPP+ `T=0.6 pass@1` (`+0.37 pp`). Meanwhile `m10`'s greedy `62.20%` HE lead proved fragile to BF16 batch-GEMM rounding (`batch_size 16 → 32 → 64` dropped `m10` `62.20% → 59.76% → 59.15%`).
2. **`m20` (`step 6,000`) sets the all-time MBPP / MBPP+ `pass@5` record (`82.54% / 70.90%`, `268/378`).**
3. **`m39` (`step 15,000`) degradation is genuine (not greedy noise):** `m30 → m39` loses `-2.44 pp` HE `pass@5` (`6 vs 2`), `-1.33 pp` MBPP+ `pass@5` (`15 vs 10`), and `-1.88 pp` Macro `pass@5` (`73.16% → 71.28%`).
