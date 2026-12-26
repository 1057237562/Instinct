# Instinct V3 CPT v6-Fast (1.50B Pure Algorithmic Python + Math + EN) Validation Report

Initialized directly from **`CPT v4 Final`** (`59.76% HE / 66.93% MBPP / 15.04 WT2`), `91,558` microsteps (`1.50B` tok @ 16K), **`5e-6 -> 2.5e-7` cosine**, **`--adam_embed_lr_scale 0.15`**, `70%` Pure Algorithmic Python (`opc_snip + kodcode_v1 + rstar_py + opc_algo + clean l3_py + cp_py + codeio`; **`0% l2_py`, `0% opc_qa`, `0` CJK, `0` 3rd-party imports, `0` `raise ValueError`**) + `15%` Math + `15%` Clean English.

## 5-Dimension Trajectory (Local RTX 5070 Ti, BF16)

| Checkpoint | Progress | HumanEval (164) | MBPP Base (378) | MBPP+ (378) | Raise% / Empty | GSM8K (300) | MMLU | BoolQ norm | WT2 (2K / 16K) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Init `CPT v4 Final` (`244k`) | 0.0% (init) | 59.76% (`98/164`) | 66.93% (`253/378`) | 54.23% (`205/378`) | 18.0% / 8 | 44.67% | 27.35% | 62.20% | 15.04 / 14.86 |
| **CPT v6-Fast `p03k` (`step 3,000`)** | 3.3% | **53.66%** (`88/164`) | **62.43%** (`236/378`) | **51.32%** (`194/378`) | 3.7% / 14 | — | — | — | **14.15 / 13.91** |
| CPT v6-Fast `p06k` (`target >= 6,000`, resume) | ~7% | Pending | — | — | — | — | — | — | — |
| CPT v6-Fast `p12k` (`target >= 12,000`, resume) | ~13% | Pending | — | — | — | — | — | — | — |
| CPT v6-Fast `m20` (`target >= 18,000`, resume) | ~20% | Pending | — | — | — | — | — | — | — |
| CPT v6-Fast `m33` (`target >= 30,000`, resume) | ~33% | Pending | — | — | — | — | — | — | — |
| CPT v6-Fast `m46` (`target >= 42,000`, resume) | ~46% | Pending | — | — | — | — | — | — | — |
| CPT v6-Fast `m60` (`target >= 54,000`, resume) | ~59% | Pending | — | — | — | — | — | — | — |
| CPT v6-Fast `m75` (`target >= 69,000`, resume) | ~75% | Pending | — | — | — | — | — | — | — |
| CPT v6-Fast `m88` (`target >= 81,000`, resume) | ~88% | Pending | — | — | — | — | — | — | — |
| CPT v6-Fast `final` (`target >= 91,558`, final) | ~100% | Pending | — | — | — | — | — | — | — |
| CPT v6-Fast `soup_w4` (`target >= 91,558`, soup) | ~100% | Pending | — | — | — | — | — | — | — |

## Archived Milestones

- **`p03k` (`step 3,000`, `2026-12-26 19:31:56`):** [`v3_cpt_v6_fast_p03k_step3000_benchmark_summary.json`](v3_cpt_v6_fast_p03k_step3000_benchmark_summary.json) | `.npz` SHA `7f922b92aa5406ee...` | Gates: ABORT_PILOT_HE: HumanEval=53.66% (< 57.0%); ABORT_PILOT_MBPP: MBPP=62.43% (< 66.0%)

