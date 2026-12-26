# Instinct V3 CPT v5b Cooldown Validation Report (2026-12-26)

Live milestone validation archive for **`CPT v5b Cooldown FIXED 1.5B`** (initialized from `50/50 soup(v4_final, m12)`, `91,558` total steps, `16K` context, `6e-6 -> 3e-7` cosine decay, `--adam_embed_lr_scale 0.25`, `60%` Code [`35%` concise `l2_py` + `20%` Google-docstring-compressed/0%-raise `l3_py` + `5%` `l3_cpp`], `20%` Math, `20%` General English, `0%` ZH, `>= 20%` `4K–16K`, `0` overlap with `m12` or `S1+S2+v3+v4`).

## 5-Dimension Trajectory (Local RTX 5070 Ti, BF16)

| Checkpoint | Progress | HumanEval (164) | MBPP Base (378) | MBPP+ (378) | GSM8K (300) | MMLU (STEM) | ARC-C (acc/norm) | BoolQ (acc/norm) | WikiText-2 (2K / 16K) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CPT v4 Final (`244k`) | prior | 59.76% (`98/164`) | 66.93% (`253/378`) | 54.23% (`205/378`) | 44.67% (`134/300`) | 27.35% (`27.31%`) | 29.01% / 32.94% | 57.13% / 62.20% | 15.04 / 14.86 |
| Init `50/50 soup(v4_final, m12)` | 0.0% (init) | 53.66% (`88/164`) | 68.52% (`259/378`) | 56.35% (`213/378`) | 46.33% (`139/300`) | 28.09% (`26.99%`) | 29.95% / 33.87% | 61.28% / 62.72% | 12.68 / 12.41 |
| **CPT v5b `m13` (`step 12,000`)** | 13.1% | **47.56%** (`78/164`) | **63.49%** (`240/378`) | **51.85%** (`196/378`) | **45.67%** (`137/300`) | 28.64% (`27.02%`) | 30.20% / 33.53% | 63.55% / 64.62% | **12.11 / 11.82** |
| CPT v5b `m20` (`target >= 18,000`, resume) | ~20% | Pending | — | — | — | — | — | — | — |
| CPT v5b `m40` (`target >= 36,000`, resume) | ~39% | Pending | — | — | — | — | — | — | — |
| CPT v5b `m60` (`target >= 54,000`, resume) | ~59% | Pending | — | — | — | — | — | — | — |
| CPT v5b `m80` (`target >= 72,000`, resume) | ~79% | Pending | — | — | — | — | — | — | — |
| CPT v5b `final` (`target >= 91,558`, final) | ~100% | Pending | — | — | — | — | — | — | — |
| CPT v5b `soup_w4` (`target >= 91,558`, soup) | ~100% | Pending | — | — | — | — | — | — | — |

## Archived Milestones

- **`m13` (`step 12,000`, `2026-12-26 18:04:33`):** [`v3_cpt_v5b_cooldown_m13_step12000_benchmark_summary.json`](v3_cpt_v5b_cooldown_m13_step12000_benchmark_summary.json) | `.npz` SHA `1a1347fc743a26f8...` | MBPP Raise=`1.1%`, AvgDoc=`75.0` chars | Gates: WARN_CODE_HE: HumanEval=47.56% (< 53.0% init baseline); WARN_CODE_MBPP: MBPP=63.49% (< 67.0%)

