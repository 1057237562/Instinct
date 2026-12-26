# Instinct V3 CPT v6-L3CoT v2 (500M Uniform 80/10/10 Uncompressed-ArgsCoT) Validation Report

Initialized directly from **`CPT v4 Final`** (`59.76% HE / 66.93% MBPP / 15.04 WT2`), `30,517` microsteps (`500M` tok @ 16K, `~3.8h` RTX 5090), **`2e-6 -> 1e-7` cosine**, **`--adam_embed_lr_scale 0.10`**, `80%` Uncompressed `v4/v5`-matched Long Code (`70% l3_py` + `5% cp_py` + `5% l3_cpp`, `0% codeio`; **uniform `max_dev=0.62pp`, Args=83.8%, Hash=97.9%, `0% l2_py`, `0` CJK, `0` 3rd-party imports, `0` `raise`**) + `10%` Math + `10%` Clean English.

## Trajectory (Every ~16% Pull-and-Benchmark, Local RTX 5070 Ti BF16)

| Checkpoint | Progress | HumanEval (164) | MBPP Base (378) | MBPP+ (378) | Args% / Raise% | GSM8K (300) | MMLU | BoolQ norm | WT2 (2K / 16K) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Init `CPT v4 Final` (`244k`) | 0.0% (init) | 59.76% (`98/164`) | 66.93% (`253/378`) | 54.23% (`205/378`) | 98.4% / 13.5% | 44.67% | 27.35% | 62.20% | 15.04 / 14.86 |
| CPT v6-L3CoT v2 `m10` (`target >= 3,000`, resume) | ~10% | Pending | — | — | — | — | — | — | — |
| CPT v6-L3CoT v2 `m20` (`target >= 6,000`, resume) | ~20% | Pending | — | — | — | — | — | — | — |
| CPT v6-L3CoT v2 `m39` (`target >= 12,000`, resume) | ~39% | Pending | — | — | — | — | — | — | — |
| CPT v6-L3CoT v2 `m59` (`target >= 18,000`, resume) | ~59% | Pending | — | — | — | — | — | — | — |
| CPT v6-L3CoT v2 `m79` (`target >= 24,000`, resume) | ~79% | Pending | — | — | — | — | — | — | — |
| CPT v6-L3CoT v2 `final` (`target >= 30,517`, final) | ~100% | Pending | — | — | — | — | — | — | — |
| CPT v6-L3CoT v2 `soup_w4` (`target >= 30,517`, soup) | ~100% | Pending | — | — | — | — | — | — | — |

