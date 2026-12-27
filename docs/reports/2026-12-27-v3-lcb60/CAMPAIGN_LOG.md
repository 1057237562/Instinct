# Instinct V3 | LiveCodeBench v6 Campaign Breakthrough Log (2026-12-27 → 2026-12-28)

Live campaign record anchored to [REPORT.md](REPORT.md) and [CODE_AUDIT.md](CODE_AUDIT.md).
All primary comparisons follow the locked **greedy (`T=0, seed=42`)** Python-only WASI protocol (`nothink@4096`, `think@16384`, 6s/test, MXFP8 E4M3 KV for Instinct, BF16 for `MiniCPM5-2B`), reporting single-mode scores separately from 2-mode unions and sampled `T=0.6` runs.

---

## 1. Zero-Leakage Dataset Certificates (0/0/0/0 vs 1,055 LCBv6 + 18,299 Holdouts)

| Dataset | Rows / Tokens | SHA-256 / Audit Report | LCBv6 Hits (`qid / body / 13-gram`) |
|---|---:|---|---:|
| `instinctv3_rlvr_v3/code_train.jsonl` | 25,321 rows | `463c6f8c24f9...` (`dataset/decontam_audit_20261227_rlvr_v3.json`) | `0 / 0 / 0` |
| `instinctv3_rlvr_v3/code_train_opd_medhard_v3.jsonl` | 14,567 rows (4,929M / 3,486H; 5,027 CF / 3,431 LC / 2,976 AC) | `bc683846d747...` (`dataset/decontam_audit_20261227_rlvr_v3.json`) | `0 / 0 / 0` |
| `instinctv3_rlvr_v3/code_train_phase2_unseen_medhard.jsonl` | 15,117 rows | `827d3afedf04...` (`dataset/decontam_audit_20261227_rlvr_v3.json`) | `0 / 0 / 0` |
| `instinctv3_sft_ultrahard_32k_v1_packed` | 20,308 × 32K blocks (642.68M valid tok) | `dataset/decontam_audit_20261227_sft_ultrahard_32k_v1*.json` | `0 / 0 / 0` |
| `instinctv3_sft_pilot8m_16k_packed` | 515 × 16K blocks (8.34M valid / 7.25M sup tok) | Drawn verbatim from certified `sft_ultrahard_32k_v1` | `0 / 0 / 0` |

---

## 2. Locked Greedy (`T=0, seed=42`) `latest175` Leaderboard

| Checkpoint / Model | Params (Active) | `nothink@4K` | `think@16K` (Primary) | `think@16K` (`E / M / H`) | Platform (`AC / LC`) | Closed / Prec / Loops (`u5<0.7`) | 2-Mode Union (Ref) |
|---|---|---:|---:|---|---|---|---|
| **Stage 4B s100** *(Prev all-time best Instinct)* | 1.038B | 33/175 (18.86%) | 36/175 (20.57%) | 31/43 · 5/52 · 0/80 | 25/112 · 11/63 | 43 · 83.7% · 132 loops | 43/175 (24.57%) |
| **Arm A Dense Control** *(8M pilot SFT, 12.58M down-only)* | 1.076B | 36/175 (20.57%) | 33/175 (18.86%) | 28/43 · 5/52 · 0/80 | 23/112 · 10/63 | 45 · 73.3% · 130 loops | 44/175 (25.14%) |
| **Arm B 8L Shared MoE** *(8M pilot SFT, 50.43M down+router)* | 1.189B (1.076B) | **38/175 (21.71%)** | 28/175 (16.00%) | 26/43 · 2/52 · 0/80 | 17/112 · 11/63 | 35 · 80.0% · 140 loops | 41/175 (23.43%) |
| **Phase 2A FP32-RLVR s15** *(15 FP32 AdamW RLVR steps)* | 1.038B | 32/175 (18.29%) | 41/175 (23.43%) | 32/43 · 8/52 · 1/80 | 28/112 · 13/63 | 73 · 60.3% · 107 loops | 45/175 (25.71%) |
| **Phase 2A FP32-RLVR s19** *(New locked-greedy record!)* | 1.038B | 33/175 (18.86%) | **43/175 (24.57%, +7)** | **34/43 · 8/52 · 1/80** | **30/112 · 13/63** | **67 · 64.2% · 108 loops** | **45/175 (25.71%)** |
| **Phase 2B Hybrid OPD+RLVR s25** *(pre-length-fix)* | 1.038B | 35/175 (20.00%) | 40/175 (22.86%) | 31/43 · 8/52 · 1/80 | 25/112 · **15/63** | 58 · **69.0%** · 117 loops | 44/175 (25.14%) |
| *Reference Teacher: `MiniCPM5-2B`* *(locked `T=0`)* | *2.0B* | *56/175 (32.00%)* | *75/175 (42.86%)* | *40/43 · 26/52 · 9/80* | *44/112 · 31/63* | *91 · 84.3% · 53 loops* | *—* |

---

## 3. Verified Engineering & Scientific Breakthroughs

1. **Resolved All P0 & P1 Code Audit Blockers (`94/94` CPU + Blackwell GPU tests passing):**
   - Fixed silent stale expert inference cache (`p.data.copy_()` bypassed `_version` + `inference_mode` tensor freeze) across `trainer/train_opd.py`, `trainer/train_packed_sft_pt.py`, `model/moe_dispatch.py`, `model/inference_runtime.py`.
   - Implemented exact 8-layer Shared + Zero-Init MoE (`1.189B / 1.076B active`) and matched 1,024-wide Dense Residual Control (`1.076B`) with `0.0` Step-0 logit error, unified `trainer/moe_trainability.py` policy, FP32 router softmax, non-padding valid-token router load accounting, and detached chunked CE backward (`5.3–5.9 GiB` VRAM at 16K).
   - Fixed `MiniCPM5-2B` evaluator parity (`--model_backend hf`, auto `enable_thinking`, single-BOS `16/16`, dual EOS `[1, 130073]`, clean stop-token stripping).
2. **Controlled 8M Shared MoE vs Dense Control Pilot Decision:**
   - Throughput gate cleared (`Arm B` = `93%` of `Arm A` train speed, `94.8%` `think@16K` decode speed).
   - Quality gate (`REPORT.md` §5): Both 8M pure-SFT arms improved `nothink@4K` (`Arm A +3`, `Arm B +5`, Medium `2→6`), proving `sft_ultrahard_32k_v1` injects real Medium/Hard knowledge (`Arm B nothink` solved 7 tasks missed by `RLVR s19 think@16K`). However, pure SFT worsened greedy `think@16K` looping (`Arm B` `28/175` vs `Arm A` `33/175` vs Anchor `36/175`), so Arm B failed the MoE promotion gate and we retired MoE expansion in favor of the proven 1.04B Dense FP32-master track.
3. **Breakthrough #1 — FP32-Master AdamW RLVR (`rlvr_fp32_s4c_step00019`):**
   - Eliminating BF16 rounding deadlock via lossless CPU FP32 master weights lifted locked greedy `latest175` `think@16K` monotonically: `36/175 (20.57%) → 41/175 (23.43%) → 43/175 (24.57%, +4.00 pp)` in 19 steps (`sha256=abe0a708607a...`), with Easy `79.1%`, Medium `+60%` (`5→8`), Hard `0→1`, and zero `nothink` regression.
   - **New All-Time `latest175 pass@5` (`T=0.6`, 875 samples) Record:** **`58/175 (33.14%)`** (`Easy 38/43=88.4%`, `Medium 17/52=32.7%`, `Hard 3/80=3.75%`, `AC 36/112`, `LC 22/63`, `pass@1=23.43%`), beating previous all-time best `Stage 4B s100` (`55/175 = 31.43%`, `+3 tasks / +1.71 pp`) while cutting `no_code` loops from `~61%` down to `53.7%` (`470/875`).
   - **New All-Time Locked Greedy (`T=0, seed=42`) `full1055` Records:**
     - `nothink@4096`: **`250/1,055 (23.70%)`** (`E=183/322, M=59/383, H=8/350`, `805` code completions) — beats Stage 4B s100 (`226`) by **`+24 tasks`** and prev all-time `nothink@4K` record (`sft_budget16k_v5`: `238`) by **`+12 tasks`**.
     - `think@16384`: **`293/1,055 (27.77%)`** (`E=200/322, M=86/383, H=7/350`, `AC=159/602, LC=132/444`, `562` closed, `523` loops vs Stage 4B's `644`) — beats prev locked greedy `16K` high (`226`) by **`+67 tasks (+6.35 pp)`**, beats every historical `T=0.6` RLVR run (`RLVR 4A s25` `292`, `RLVR 3A s50` `287`), and exceeds Stage 4B's Medium count (`86` vs `79`) using pure greedy `T=0`. (2-mode greedy union ref: **`353/1,055 = 33.46%`**, `E=235, M=107, H=11`.)
   - **Phase 3 (`instinctv3_rlvr_fp32_p3`, Pure FP32 DAPO+MGPO RLVR on `14,567` Med+Hard `0/0/0/0` at 16K):** Step 15 (`sha256=4516d82fd52a...`) hit a **new all-time internal val record `36/100`** (vs Stage 4B `29/100`, `s4c s15` `33/100`) while driving `unclosed_rate` down `33.3% → 26.3%` and `avg_gen_tok` down `6,702 → 5,750`.
4. **Teacher Calibration & Paired Bottleneck Diagnosis (`MiniCPM5-2B` vs `RLVR s19`):**
   - `MiniCPM5-2B` achieved `75/175 (42.86%)` locked greedy `think@16K`, including **+34 teacher-only wins** (`8 Easy, 18 Medium, 8 Hard`) with `median = 7,731` tokens (vs `RLVR s19`'s passing `median = 424` tokens, `p90 = 1,917`).
   - **23 of those 34 misses (68%)** were `RLVR s19` looping to 16K (`no_code`) rather than writing wrong code.
5. **Breakthrough #2 — Root-Cause Fix for OPD CoT Length Explosion (`opd_utils.py` / `train_opd.py`):**
   - Diagnosed why Stage 4B (`1.3K→7.2K`), OPD Cycle 2 (`8.0K→10.4K`), and Phase 2B (`5.5K→9.1K`, despite raising closed precision `64.2%→69.0%` and LeetCode `13→15`) all inflated CoT length: `combine_and_normalize_advantages` lacked positive length normalization (`--length_norm_pos 1`), legacy `--neg_ratio 0.50` forced `+0.05/tok` positive net advantage while suppressing `loop_tail_penalty`, and `--align_eos 1` allowed uncentered negative reverse-KL on EOS.
   - Added `--length_norm_pos 1` (verified `24/24` in `tests/test_opd_trainer.py`) and launched **Phase 2C (`instinctv3_opd_fp32_p2c`)** with `--length_norm_pos 1 --neg_ratio 0.85 --align_eos 0 --opd_weight 0.20 --rlvr_weight 1.0 --curriculum_mode mgpo`. Across Steps 1–10: `fin_m` dropped 6× (`+0.050 → +0.008`), `avg_gen_tok` **shrank** (`6,851 → 5,339`), `unclosed_think` dropped (`9.6 → 6.6/32`), and `pass_rate` climbed (`20.0% → 25.6%`) at `99.86%` alignment coverage.
