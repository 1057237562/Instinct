# Instinct V3 CPT v6-Fast (1.50B Pure Algorithmic Python + Math + EN) Validation Report

Initialized directly from **`CPT v4 Final`** (`59.76% HE / 66.93% MBPP / 15.04 WT2`), `91,558` microsteps (`1.50B` tok @ 16K), **`5e-6 -> 2.5e-7` cosine**, **`--adam_embed_lr_scale 0.15`**, `70%` Pure Algorithmic Python (`opc_snip + kodcode_v1 + rstar_py + opc_algo + clean l3_py + cp_py + codeio`; **`0% l2_py`, `0% opc_qa`, `0` CJK, `0` 3rd-party imports, `0` `raise ValueError`**) + `15%` Math + `15%` Clean English.

## 5-Dimension Trajectory (Local RTX 5070 Ti, BF16)

| Checkpoint | Progress | HumanEval (164) | MBPP Base (378) | MBPP+ (378) | Raise% / Empty | GSM8K (300) | MMLU | BoolQ norm | WT2 (2K / 16K) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Init `CPT v4 Final` (`244k`) | 0.0% (init) | 59.76% (`98/164`) | 66.93% (`253/378`) | 54.23% (`205/378`) | 18.0% / 8 | 44.67% | 27.35% | 62.20% | 15.04 / 14.86 |
| CPT v6-Fast `p06k` (`target >= 6,000`, resume) | ~7% | Pending | — | — | — | — | — | — | — |
| CPT v6-Fast `p12k` (`target >= 12,000`, resume) | ~13% | Pending | — | — | — | — | — | — | — |
| CPT v6-Fast `m33` (`target >= 30,000`, resume) | ~33% | Pending | — | — | — | — | — | — | — |
| CPT v6-Fast `m60` (`target >= 54,000`, resume) | ~59% | Pending | — | — | — | — | — | — | — |
| CPT v6-Fast `final` (`target >= 91,558`, final) | ~100% | Pending | — | — | — | — | — | — | — |
| CPT v6-Fast `soup_w4` (`target >= 91,558`, soup) | ~100% | Pending | — | — | — | — | — | — | — |

