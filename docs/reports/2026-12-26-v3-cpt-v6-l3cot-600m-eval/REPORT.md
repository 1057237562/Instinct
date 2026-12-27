# Instinct V3 CPT v6-L3CoT (600M Uncompressed-ArgsCoT 70/15/15) Validation Report

Initialized directly from **`CPT v4 Final`** (`59.76% HE / 66.93% MBPP / 15.04 WT2`), `36,621` microsteps (`600M` tok @ 16K, `~4.6h` RTX 5090), **`3e-6 -> 1.5e-7` cosine**, **`--adam_embed_lr_scale 0.15`**, `70%` Uncompressed `v4/v5`-matched Long Code (`50% l3_py` + `8% cp_py` + `6% l3_cpp` + `6% codeio`; **Args:/Returns: CoT 100% preserved, `0% l2_py`, `0` CJK, `0` 3rd-party imports, `0` `raise ValueError`**) + `15%` Math + `15%` Clean English.

## Trajectory (Every ~16% Pull-and-Benchmark, Local RTX 5070 Ti BF16)

| Checkpoint | Progress | HumanEval (164) | MBPP Base (378) | MBPP+ (378) | Args% / Raise% | GSM8K (300) | MMLU | BoolQ norm | WT2 (2K / 16K) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Init `CPT v4 Final` (`244k`) | 0.0% (init) | 59.76% (`98/164`) | 66.93% (`253/378`) | 54.23% (`205/378`) | 98.4% / 13.5% | 44.67% | 27.35% | 62.20% | 15.04 / 14.86 |
| **CPT v6-L3CoT `m08` (`step 3,000`)** | 8.2% | **56.71%** (`93/164`) | **68.78%** (`260/378`) | **56.08%** (`212/378`) | 98.4% / 10.3% | — | — | — | **13.99 / 13.74** |
| **CPT v6-L3CoT `m16` (`step 6,000`)** | 16.4% | **53.66%** (`88/164`) | **66.40%** (`251/378`) | **55.56%** (`210/378`) | 97.6% / 8.5% | — | — | — | **13.64 / 13.39** |
| CPT v6-L3CoT `m33` (`target >= 12,000`, resume) | ~33% | Pending | — | — | — | — | — | — | — |
| CPT v6-L3CoT `m49` (`target >= 18,000`, resume) | ~49% | Pending | — | — | — | — | — | — | — |
| CPT v6-L3CoT `m66` (`target >= 24,000`, resume) | ~66% | Pending | — | — | — | — | — | — | — |
| CPT v6-L3CoT `m82` (`target >= 30,000`, resume) | ~82% | Pending | — | — | — | — | — | — | — |
| CPT v6-L3CoT `final` (`target >= 36,621`, final) | ~100% | Pending | — | — | — | — | — | — | — |
| CPT v6-L3CoT `soup_w4` (`target >= 36,621`, soup) | ~100% | Pending | — | — | — | — | — | — | — |

## Archived Milestones

- **`m08` (`step 3,000`, `2026-12-26 20:32:17`):** [`v3_cpt_v6_l3cot_m08_step3000_benchmark_summary.json`](v3_cpt_v6_l3cot_m08_step3000_benchmark_summary.json) | `.npz` SHA `d9f157e68df2487c...` | Gates: ABORT_HE: HumanEval=56.71% (< 57.5%)
- **`m16` (`step 6,000`, `2026-12-26 20:56:35`):** [`v3_cpt_v6_l3cot_m16_step6000_benchmark_summary.json`](v3_cpt_v6_l3cot_m16_step6000_benchmark_summary.json) | `.npz` SHA `e13ea4d0403d08ad...` | Gates: ABORT_HE: HumanEval=53.66% (< 57.5%); ABORT_MBPP: MBPP=66.40% (< 66.8%)

## Clean Pause & Forensic Root Cause (`step 7,344`)

- **Cleanly paused at `step 7,344` (`2026-12-26 20:57 CST`)** via `/dev/shm/cpt_v6_l3cot_ckpt/.pause_request` (`verified full state at step 7344`, GPU `0%`, saved `~3.9h` RTX 5090 compute).
- **Root Cause Found (`shuf_k` Reuse Stratification Bug in `cpt_v6/l3cot.rs:199,252`):**
  - `l3cot.rs` sorted each lane by `a.shuf_k` to select its quota (concentrating oversupplied `Math` & `EN` lanes into the bottom `[0, 0.35]` range of `shuf_k`), and then globally sorted all `picked` rows by the **same** `a.shuf_k` instead of an independent second-stage shuffle key.
  - As a result, `0M–300M` (covering both `m08` and `m16` at peak LR `2.9–3.0e-6`) was actually **`53.4%` Math + English (`26.7%` Math + `26.7%` EN) and only `26.1%` `l3_py`** (`+ 10.6%` `cp_py`, `6.7%` `l3_cpp`, `3.2%` `codeio`), while `400M–600M` was `81–92%` `l3_py` + `8–11%` `codeio` with **`0.0%` Math and `0.0%` EN**!
  - Despite receiving double the intended non-code ratio (`53.6%`), `m08` (`49M` tok) still boosted MBPP **`+1.85 pp`** (`66.93% -> 68.78%`), MBPP+ **`+1.85 pp`** (`54.23% -> 56.08%`), and WT2 **`-1.05`** (`15.04 -> 13.99`) with `98.4%` `Args:` CoT intact — confirming the uncompressed-CoT hypothesis while pinpointing why `m16` slid (`NameError 8 -> 12`, `HE 53.66%`) under sustained `53%` high-loss Math/EN gradients.
  - **Fix:** Use an independent second-stage shuffle hash (`global_shuf_k`) + enforce a mandatory `50M`-slice quota tolerance assertion (`<= ±3%`) in the Rust builder before packing.




---

## 2026-12-28 Robust `pass@5` Re-Evaluation Addendum

Under the unified 14-checkpoint Base/CPT audit ([2026-12-28-v3-cpt-pass5-audit/REPORT.md](../2026-12-28-v3-cpt-pass5-audit/REPORT.md), RTX 5070 Ti BF16, greedy `T=0, batch=16` + sampled `T=0.6, top_p=0.95, n=5, seed=42`), **`cpt_v6_l3cot_m08` actually achieved the #3 HumanEval `pass@5` (`75.00%`, `123/164`)** and largest HumanEval frontier (`84` tasks at `1–4/5`), ahead of `v2 m10` (`73.78%`), though it lagged on MBPP+ `pass@5` (`67.99%` vs `70.11–70.90%`):

| Checkpoint (`sha256`) | HE Greedy | HE `T=0.6` `p@1` / `p@5` | MBPP Greedy | MBPP `T=0.6` `p@1` / `p@5` | MBPP+ Greedy | MBPP+ `T=0.6` `p@1` / `p@5` | Macro `p@1` / `p@5` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cpt_v6_l3cot_m08` (`d6a8ee2dc1`) | 56.71% | 50.85% / **75.00%** | 68.25% | 62.91% / 78.84% | 55.82% | 51.90% / 67.99% | 51.38% / 71.49% |
