# Instinct V3 Evaluation Summary: Stage 2 Decay -> CPT -> SFT -> RLVR (2026-12-22)

Comprehensive evaluation archive covering V3 Stage 2 Decay (`step 732,376`), Continual Pretraining (CPT v1/v2/v3), Supervised Fine-Tuning (SFT), and Reinforcement Learning with Verifiable Rewards (RLVR). All source summary JSONs are archived alongside this report.

---

## 1. Base & CPT Benchmark Progression

| Checkpoint | WikiText-2 PPL (ctx 2048) | WikiText-2 PPL (ctx 4096 / 8192 / 16384) | ARC-C (acc / acc_norm) | BoolQ (acc / acc_norm) | MMLU 0-shot (n=14042) | GSM8K 4-shot (n=300) | MBPP Base / MBPP+ (n=378) | HumanEval Base (n=164) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stage 2 step 732,376 (`fixed`) | 11.797 | 12.302 / 11.628 / 11.457 | 0.3140 / 0.3387 | 0.6269 / 0.6214 | 0.2774 | 0.3967 (`answer_is`) / 0.4100 (`default`) | 0.6481 / 0.5317 | 0.4817 |
| CPT Algo 3B step 147,000 (`fixed`) | 10.750 | 11.211 / 10.669 / 10.629 | 0.3038 / 0.3379 | 0.6226 / 0.6214 | 0.2621 | 0.4133 (`answer_is`) | 0.6349 / 0.5159 | 0.4878 |
| CPT v2 16k Bal 3B step 75,000 | 11.377 | 11.819 / 11.196 / 11.032 | 0.3191 / 0.3302 | 0.6346 / 0.6217 | 0.2935 | 0.4100 (`answer_is`) | 0.6111 / 0.5053 | 0.3780 |
| CPT v2 16k Bal 3B step 111,000 | 11.197 | 11.629 / 11.033 / 10.874 | 0.3080 / 0.3268 | 0.6269 / 0.6226 | 0.2878 | 0.4200 (`answer_is`) | 0.6508 / 0.5370 | 0.4268 |
| CPT v3 Verified 3B step 155,640 | 11.048 | 11.491 / 10.866 / 10.693 | 0.3089 / 0.3336 | 0.6248 / 0.6226 | 0.2771 | 0.4500 (`answer_is`) / 0.4767 (`hash`) | 0.6455 / 0.5450 | 0.5000 |

---

## 2. LiveCodeBench `release_v6` — CPT Fast SFT Probes

### `latest175` Split (175 tasks: 43 easy, 52 medium, 80 hard)

| Probe | NoThink | Think | Union Passed | Union Rate | Easy / Med / Hard |
|---|---:|---:|---:|---:|---|
| Stage 2 step 690k (pass@1) | 25 | 30 | 38 / 175 | 0.2171 | 31/43, 7/52, 0/80 |
| Stage 2 step 732,376 (pass@1) | 26 | 27 | 37 / 175 | 0.2114 | 29/43, 6/52, 2/80 |
| Stage 2 step 732,376 (pass@10) | 45 | 51 | 57 / 175 | 0.3257 | 40/43, 15/52, 2/80 |
| CPT Algo 147k (pass@1) | 32 | 32 | 42 / 175 | 0.2400 | 31/43, 11/52, 0/80 |
| CPT v3 step 155,640 (pass@1) | 27 | 33 | 43 / 175 | 0.2457 | 33/43, 9/52, 1/80 |
| CPT v3 step 155,640 (pass@10) | 44 | 50 | 54 / 175 | 0.3086 | 41/43, 12/52, 1/80 |
| CPT v3 Soup (pass@1) | 30 | 32 | 44 / 175 | 0.2514 | 34/43, 9/52, 1/80 |

### Full `release_v6` Split (1,055 tasks: 322 easy, 383 medium, 350 hard)

| Probe | NoThink | Think | Union Passed | Union Pass@1 | Easy / Med / Hard |
|---|---:|---:|---:|---:|---|
| Stage 2 step 690k | 176 | 221 | 270 / 1055 | 0.2559 | 196/322, 69/383, 5/350 |
| CPT v3 step 155,640 | 191 | 233 | 290 / 1055 | 0.2749 | 210/322, 75/383, 5/350 |

---

## 3. LiveCodeBench `release_v6` — SFT Stage

### `latest175` Split (175 tasks)

| Checkpoint / Run | NoThink | Think | Union Passed | Union Rate | Easy / Med / Hard |
|---|---:|---:|---:|---:|---|
| `sft_s1_p0100` (pass@1) | 29 | 31 | 36 / 175 | 0.2057 | 32/43, 4/52, 0/80 |
| `sft_s1_p0250` (pass@1) | 21 | 30 | 33 / 175 | 0.1886 | 29/43, 4/52, 0/80 |
| `sft_ud_s1_p0500` (pass@1) | 33 | 27 | 39 / 175 | 0.2229 | 33/43, 6/52, 0/80 |
| `sft_ud_s1_p0500` (pass@10) | 50 | 47 | 56 / 175 | 0.3200 | 40/43, 14/52, 2/80 |
| `sft_ud_s1_final` (pass@1) | 33 (`0.1886`) | 29 (`0.1657`) | — | — | — |
| `sft_ud_s1_soup3` (nothink, pass@1) | 30 (`0.1714`) | — | — | — | — |
| `sft_ud_s2_p0330` (t=0.6 think, pass@1) | 33 | 34 | 42 / 175 | 0.2400 | 36/43, 6/52, 0/80 |
| `sft_crisp_v1_final` (pass@1) | 28 | 31 | 39 / 175 | 0.2229 | 31/43, 8/52, 0/80 |
| `sft_hard_v3_p0330` (t=0.6 think16k, pass@1) | 30 | 33 | 40 / 175 | 0.2286 | 32/43, 8/52, 0/80 |
| **`sft_hard_v3_p0670` (t=0.6 think16k, test6 slice) ★** | **36** | **36** | **46 / 175** | **0.2629** | **34/43, 10/52, 2/80** |
| `sft_hard_v3_final` (t=0.6 think16k, test6 slice) | 29 | 33 | 38 / 175 | 0.2171 | 30/43, 7/52, 1/80 |

### Full `release_v6` Split (1,055 tasks)

| Checkpoint / Run | NoThink | Think | Union Passed | Union Pass@1 | Easy / Med / Hard |
|---|---:|---:|---:|---:|---|
| `sft_ud_s1_p0500` (`think16k`) | 216 | 220 | 299 / 1055 | 0.2834 | 211/322, 80/383, 8/350 |
| `sft_hard_v3_p0330` (`think8k`) | 217 | 237 (`77.7%` given closure) | 301 / 1055 | 0.2853 | 224/322, 70/383, 7/350 |
| `sft_hard_v3_p0670` (`think16k`) | 219 | 263 (`61.3%` given closure) | 321 / 1055 | 0.3043 | 229/322, 84/383, 8/350 |
| **`sft_hard_v3_final` (`think16k`, pure-SFT record) ★** | 205 | **272 (`63.1%` given closure)** | **323 / 1055** | **0.3062** | **224/322, 91/383, 8/350** |

---

## 4. LiveCodeBench `release_v6` — RLVR Stage

RLVR training logs recorded in `eval/`:
- `rlvr_v1_backup/rlvr_metrics.jsonl`: 57 rows (steps 1–55)
- `rlvr_v2_stage3a_backup/rlvr_metrics.jsonl`: 112 rows (steps 1–108)
- `rlvr_v2_stage3b_backup/rlvr_metrics.jsonl`: 54 rows (steps 1–52)
- `rlvr_v3_stage4a_backup/rlvr_metrics.jsonl`: steps 1–79 (`5,741` verified passing traces)

### `latest175` Split (175 tasks)

| Checkpoint / Run | NoThink | Think | Union Passed | Union Rate | Easy / Med / Hard |
|---|---:|---:|---:|---:|---|
| `rlvr_v2_pilot_s20` (pass@1) | 33 (`0.1886`) | 31 (`0.1771`) | — | — | — |
| `rlvr_v2_stage3a_s50` (t=0.6, pass@1) | 35 (`0.2000`) | 35 (`0.2000`) | 44 / 175 | 0.2514 | 32/43, 11/52, 1/80 |
| `rlvr_v2_stage3a_s50` (think pass@10) | — | 55 (`0.3143`, `pass@1=0.1983`, `pass@5=0.2820`) | — | — | — |
| `rlvr_v2_stage3a_s100` (t=0.6, pass@1) | 36 (`0.2057`) | 32 (`0.1829`) | 42 / 175 | 0.2400 | 33/43, 8/52, 1/80 |
| `rlvr_v2_stage3a_soup50_100` (t=0.6, pass@1) | 32 (`0.1829`) | 34 (`0.1943`) | 41 / 175 | 0.2343 | 32/43, 8/52, 1/80 |
| `rlvr_v3_stage4a_s25` (`think16k`, t=0.6, test6 slice) | 34 (`0.1943`) | 34 (`0.1943`) | 44 / 175 | 0.2514 | 33/43, 11/52, 0/80 |
| `rlvr_v3_stage4a_s50` (`think16k`, t=0.6, test6 slice) | 35 (`0.2000`) | 34 (`0.1943`) | 43 / 175 | 0.2457 | 34/43, 9/52, 0/80 |
| `opd_v1_stage4b_s25` (`MiniCPM5-2B` Hybrid OPD+RLVR, `think16k`, t=0.6) | **36 (`0.2057`)** | 43 (`0.2457`, `76.8%` given closure) | 48 / 175 | 0.2743 | 37/43, 11/52, 0/80 (AtC 31/112, LC 17/63) |
| `opd_v1_stage4b_s50` (`MiniCPM5-2B` Hybrid OPD+RLVR, `think16k`, t=0.6) | 35 (`0.2000`) | 43 (`0.2457`, `72.9%` given closure) | 46 / 175 | 0.2629 | 38/43, 8/52, 0/80 (AtC 29/112, LC 17/63) |
| `opd_v1_stage4b_s75` (`MiniCPM5-2B` Hybrid OPD+RLVR v2, `think16k`, t=0.6) | 32 (`0.1829`) | 42 (`0.2400`, `77.8%` given closure; Med `11/12`) | 48 / 175 | 0.2743 | 37/43, 11/52, 0/80 (AtC 32/112, LC 16/63) |
| **`opd_v1_stage4b_s100` (`MiniCPM5-2B` Hybrid OPD+RLVR v2, `think16k`, t=0.6; ALL-TIME `latest175` RECORD) ★★★★** | 32 (`0.1829`) | **50 (`0.2857`) ★★★★** (**`50/58 = 86.2%`** given closure!) | **52 / 175 ★★★★** | **0.2971** | **39/43 (90.7%) ★**, **11/52**, **2/80** (AtC **33/112 ★**, LC **19/63 ★**) |

### Full `release_v6` Split (1,055 tasks)

| Checkpoint / Run | NoThink | Think | Union Passed | Union Pass@1 | Easy / Med / Hard |
|---|---:|---:|---:|---:|---|
| `rlvr_v2_stage3a_s50` (`think8k`, t=0.6) | 228 (`0.2161`) | 281 (`0.2664`) | 328 / 1055 | 0.3109 | 226/322, 93/383, 9/350 |
| `rlvr_v2_stage3a_s50` (`think16k`, t=0.6) | 228 (`0.2161`) | 287 (`0.2720`) | 338 / 1055 | 0.3204 | 231/322, 95/383, 12/350 |
| `rlvr_v3_stage4a_s25` (`think16k`, t=0.6) | 230 (`0.2180`) | 292 (`0.2768`) | 348 / 1055 | 0.3299 | 232/322, **104/383 ★**, 12/350 (AtC 188/602, CF **6/9**, LC 154/444) |
| `rlvr_v3_stage4a_s50` (`think16k`, t=0.6; `nothink` record) | **236 (`0.2237`) ★** | 285 (`0.2701`) | 335 / 1055 | 0.3175 | 227/322, 97/383, 11/350 (AtC 183/602) |
| **`opd_v1_stage4b_s100` (`MiniCPM5-2B` Hybrid OPD+RLVR v2, `think16k`, t=0.6; ALL-TIME `full1055` RECORD) ★★★★** | 226 (`0.2142`) | **313 (`0.2967`) ★★★★** (**`313/411 = 76.2%`** given closure; `test6` slice `39/175`, Union `46/175`) | **356 / 1055 ★★★★** | **0.3374** | **245/322 (76.1%) ★**, 96/383, **15/350 ★** (AtC **193/602 ★**, CF 4/9, LC **159/444 ★**) |


---

## 2026-12-28 Robust `pass@5` Re-Evaluation Addendum (`Stage 2 Decay` & `CPT v3`)

Re-evaluating the preserved `Stage 2 Decay` and `CPT v3` checkpoints under the unified 14-checkpoint audit ([2026-12-28-v3-cpt-pass5-audit/REPORT.md](../2026-12-28-v3-cpt-pass5-audit/REPORT.md), RTX 5070 Ti BF16, greedy `T=0, batch=16` + sampled `T=0.6, top_p=0.95, n=5, seed=42`) revealed a large **`+6.71 pp` HumanEval `pass@5` gain** on `CPT v3 soup_w4` that greedy `T=0` (`48.17%` vs `48.17%`) completely hid:

| Checkpoint (`sha256`) | HE Greedy | HE `T=0.6` `p@1` / `p@5` | MBPP Greedy | MBPP `T=0.6` `p@1` / `p@5` | MBPP+ Greedy | MBPP+ `T=0.6` `p@1` / `p@5` | Macro `p@5` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `stage2_decay_732k` (`157c073589`) | 48.17% | 42.80% / 67.68% | 65.34% | 60.48% / 80.42% | 53.44% | 49.21% / 69.05% | 68.37% |
| `cpt_v3_verified_3b_final` (`a29beba767`) | 46.34% | 48.05% / 70.73% | 65.87% | 62.86% / 81.48% | 53.44% | 51.11% / 70.11% | 70.42% |
| `cpt_v3_verified_3b_soup_w4` (`7e231b4346`) | 48.17% | 48.05% / **74.39%** | 65.61% | 61.85% / 79.89% | 53.44% | 51.01% / 69.84% | **72.12%** |

Paired `pass@5` (`cpt_v3_soup_w4` vs `stage2_decay_732k`): `+11` net HumanEval (`23 vs 12`), `+3` net MBPP+ (`22 vs 19`).
