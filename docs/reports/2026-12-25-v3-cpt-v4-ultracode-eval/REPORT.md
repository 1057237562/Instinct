# Instinct V3 CPT v4 UltraCode Evaluation Report (2026-12-25)

Evaluation archive for `CPT v4 UltraCode Pruned Clean 4.0B` (initialized from `instinct_v3_cpt_v3_verified_3b_soup_w4.npz`, `244,155` total steps, `16K` context, `v2_mxfp8_16k` profile).

## 1. Mid-Run Checkpoint: `step 125,418` (`51.4%`) — Code Selector

Source: [`eval_cpt_v4_ultracode_step125418_vs_v3_soup_w4.json`](eval_cpt_v4_ultracode_step125418_vs_v3_soup_w4.json) (`eval_cpt_selector.py`, RTX 5090, greedy `T=0`, `max_new_tokens=384`, `batch_size=32`).

| Candidate | Step | Weight Health | HumanEval (164) | MBPP Base (378) | Combined | Eval Time |
|---|---:|---|---:|---:|---:|---:|
| `cpt_v3_verified_3b_soup_w4` (baseline) | `183,116` | 355 tensors, 0 NaN/Inf, max\|w\| `4.5149` | `49.39%` (`81/164`) | `64.81%` (`245/378`) | `57.10%` | `242.0s` |
| **`cpt_v4_ultracode_step125418`** | `125,418` | 355 tensors, 0 NaN/Inf, max\|w\| `4.5529` | **`56.71%` (`93/164`)** (+7.32 pp) | **`66.93%` (`253/378`)** (+2.12 pp) | **`61.82%`** (+4.72 pp) | `273.6s` |

- **Winner SHA-256**: `9edc61c7ea17738f463c494bcbd529675489c968e5381ddcd0c456b98330f375`

## 2. Scheduled Milestone 5-Dimension Evaluations

Remote watcher (`/root/instinct-runtime/v4_milestone_eval_scheduler.py`, poll interval `300s`) pauses cleanly at each milestone, runs:
- **Code**: `eval_cpt_selector.py` (HumanEval 164 + MBPP Base 378)
- **5-Dimension Suite**: `scripts/eval_base_suite.py` (Weight health, GSM8K 300 4-shot, MMLU 0-shot 14,042, ARC-Challenge 1,172, BoolQ 3,270, WikiText-2 raw PPL 2K/4K/8K/16K)

and resumes training cleanly afterwards.

| Milestone | Target Step | Status |
|---|---:|---|
| `p0850` | `~207,532` | Pending |
| `p0920` | `~224,623` | Pending |
| `p0960` | `~234,389` | Pending |
