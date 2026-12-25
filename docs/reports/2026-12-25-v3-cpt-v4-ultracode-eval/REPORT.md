# Instinct V3 CPT v4 UltraCode Evaluation Report (2026-12-25)

Evaluation archive for `CPT v4 UltraCode Pruned Clean 4.0B` (initialized from `instinct_v3_cpt_v3_verified_3b_soup_w4.npz`, `244,155` total steps, `16K` context, `v2_mxfp8_16k` profile).

## 1. Mid-Run Checkpoint: `step 125,418` (`51.4%`) — Code Selector

Source: [`eval_cpt_v4_ultracode_step125418_vs_v3_soup_w4.json`](eval_cpt_v4_ultracode_step125418_vs_v3_soup_w4.json) (`eval_cpt_selector.py`, RTX 5090, greedy `T=0`, `max_new_tokens=384`, `batch_size=32`).

| Candidate | Step | Weight Health | HumanEval (164) | MBPP Base (378) | Combined | Eval Time |
|---|---:|---|---:|---:|---:|---:|
| `cpt_v3_verified_3b_soup_w4` (baseline) | `183,116` | 355 tensors, 0 NaN/Inf, max\|w\| `4.5149` | `49.39%` (`81/164`) | `64.81%` (`245/378`) | `57.10%` | `242.0s` |
| **`cpt_v4_ultracode_step125418`** | `125,418` | 355 tensors, 0 NaN/Inf, max\|w\| `4.5529` | **`56.71%` (`93/164`)** (+7.32 pp) | **`66.93%` (`253/378`)** (+2.12 pp) | **`61.82%`** (+4.72 pp) | `273.6s` |

- **Winner SHA-256**: `9edc61c7ea17738f463c494bcbd529675489c968e5381ddcd0c456b98330f375`

## 2. Mid-Run Checkpoint: `step 192,000` (`78.6%`) — Local 5-Dimension Suite

Source: [`v3_cpt_v4_ultracode_step192000_benchmark_summary.json`](v3_cpt_v4_ultracode_step192000_benchmark_summary.json) (`scripts/eval_base_suite.py`, RTX 5070 Ti, BF16, weights-only snapshot extracted from `/dev/shm` resume checkpoint without interrupting training; `.npz` SHA-256 `f20ae4307ec7e18900395fd92a2a6ebe7034cfe563400581bc7f4f021ca76576`).

- **Weight Health**: `354` tensors, `0` NaN/Inf, `global_max_abs = 4.5625` (`model.norm.weight`), `q_norm` RMS `[1.274, 1.536]`, `k_norm` RMS `[1.265, 1.529]`.

| Dimension / Benchmark | CPT v3 `155,640` | **CPT v4 UltraCode `192,000`** | Δ vs CPT v3 |
|---|---:|---:|---:|
| **Code — HumanEval Base** (`164`, T=0) | `50.00%` (`82/164`) | **`57.93%` (`95/164`)** | **`+7.93 pp`** |
| **Code — MBPP Base** (`378`, T=0) | `64.55%` (`244/378`) | **`67.46%` (`255/378`)** | **`+2.91 pp`** |
| **Code — MBPP+** (`378`, WASI) | `54.50%` (`206/378`) | **`55.82%` (`211/378`)** | **`+1.32 pp`** |
| **Math — GSM8K 4-shot** (`300`, `answer_is`) | `45.00%` (`135/300`) | **`46.00%` (`138/300`)** (`95.0%` fmt) | **`+1.00 pp`** |
| **Knowledge — MMLU 0-shot** (`14,042`) | `27.71%` (STEM `26.39%`) | **`26.95%`** (STEM **`26.83%`**) | `-0.76 pp` (STEM `+0.44 pp`) |
| **Reasoning — ARC-Challenge** (`1,172`) | `30.89% / 33.36%` | `29.18% / 32.51%` (`acc / acc_norm`) | `-1.71 / -0.85 pp` |
| **Reading — BoolQ val** (`3,270`) | `62.48% / 62.26%` | `57.40% / 62.26%` (`acc / acc_norm`) | `-5.08 / 0.00 pp` |
| **LM — WikiText-2 PPL** (`2K / 4K / 8K / 16K`) | `11.05 / 11.49 / 10.87 / 10.69` | `14.94 / 15.64 / 14.80 / 14.75` (`BPB 1.0681` @2K) | `+3.89` @2K / `+4.05` @16K |

## 3. Scheduled Milestone 5-Dimension Evaluations

Remote watcher (`/root/instinct-runtime/v4_milestone_eval_scheduler.py`, poll interval `300s`) pauses cleanly at each milestone, runs:
- **Code**: `eval_cpt_selector.py` (HumanEval 164 + MBPP Base 378)
- **5-Dimension Suite**: `scripts/eval_base_suite.py` (Weight health, GSM8K 300 4-shot, MMLU 0-shot 14,042, ARC-Challenge 1,172, BoolQ 3,270, WikiText-2 raw PPL 2K/4K/8K/16K)

and resumes training cleanly afterwards.

| Milestone | Target Step | Status |
|---|---:|---|
| `p0850` | `~207,532` | Pending |
| `p0920` | `~224,623` | Pending |
| `p0960` | `~234,389` | Pending |
