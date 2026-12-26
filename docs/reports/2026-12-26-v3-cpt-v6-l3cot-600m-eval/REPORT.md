# Instinct V3 CPT v6-L3CoT (600M Uncompressed-ArgsCoT 70/15/15) Validation Report

Initialized directly from **`CPT v4 Final`** (`59.76% HE / 66.93% MBPP / 15.04 WT2`), `36,621` microsteps (`600M` tok @ 16K, `~4.6h` RTX 5090), **`3e-6 -> 1.5e-7` cosine**, **`--adam_embed_lr_scale 0.15`**, `70%` Uncompressed `v4/v5`-matched Long Code (`50% l3_py` + `8% cp_py` + `6% l3_cpp` + `6% codeio`; **Args:/Returns: CoT 100% preserved, `0% l2_py`, `0` CJK, `0` 3rd-party imports, `0` `raise ValueError`**) + `15%` Math + `15%` Clean English.

## Trajectory (Every ~16% Pull-and-Benchmark, Local RTX 5070 Ti BF16)

| Checkpoint | Progress | HumanEval (164) | MBPP Base (378) | MBPP+ (378) | Args% / Raise% | GSM8K (300) | MMLU | BoolQ norm | WT2 (2K / 16K) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Init `CPT v4 Final` (`244k`) | 0.0% (init) | 59.76% (`98/164`) | 66.93% (`253/378`) | 54.23% (`205/378`) | 98.4% / 13.5% | 44.67% | 27.35% | 62.20% | 15.04 / 14.86 |
| **CPT v6-L3CoT `m08` (`step 3,000`)** | 8.2% | **56.71%** (`93/164`) | **68.78%** (`260/378`) | **56.08%** (`212/378`) | 98.4% / 10.3% | — | — | — | **13.99 / 13.74** |
| CPT v6-L3CoT `m16` (`target >= 6,000`, resume) | ~16% | Pending | — | — | — | — | — | — | — |
| CPT v6-L3CoT `m33` (`target >= 12,000`, resume) | ~33% | Pending | — | — | — | — | — | — | — |
| CPT v6-L3CoT `m49` (`target >= 18,000`, resume) | ~49% | Pending | — | — | — | — | — | — | — |
| CPT v6-L3CoT `m66` (`target >= 24,000`, resume) | ~66% | Pending | — | — | — | — | — | — | — |
| CPT v6-L3CoT `m82` (`target >= 30,000`, resume) | ~82% | Pending | — | — | — | — | — | — | — |
| CPT v6-L3CoT `final` (`target >= 36,621`, final) | ~100% | Pending | — | — | — | — | — | — | — |
| CPT v6-L3CoT `soup_w4` (`target >= 36,621`, soup) | ~100% | Pending | — | — | — | — | — | — | — |

## Archived Milestones

- **`m08` (`step 3,000`, `2026-12-26 20:32:17`):** [`v3_cpt_v6_l3cot_m08_step3000_benchmark_summary.json`](v3_cpt_v6_l3cot_m08_step3000_benchmark_summary.json) | `.npz` SHA `d9f157e68df2487c...` | Gates: ABORT_HE: HumanEval=56.71% (< 57.5%)

