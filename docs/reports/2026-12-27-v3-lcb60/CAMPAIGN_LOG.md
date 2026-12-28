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
| `instinctv3_sft_p4a_replay35m_16k_packed` | 2,040 × 16K blocks (32.80M valid / 25.93M sup tok; 19.2% unique verified replay) | `94fc6b43b56b...` ([audit_sft_p4a_replay33m_16k.json](audits/audit_sft_p4a_replay33m_16k.json)) | `0 / 0 / 0` *(1 FP grid-zeros shingle verified unrelated)* |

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
| **Phase 2C Hybrid OPD+RLVR s25** *(`length_norm_pos=1`)* | 1.038B | 36/175 (20.57%) | 36/175 (20.57%) | 28/43 · 8/52 · 0/80 | 24/112 · 12/63 | 52 · **69.2%** · 123 loops | 44/175 (25.14%) |
| **Phase 3 FP32-RLVR MedHard s15** *(`val 36/100`)* | 1.038B | 31/175 (17.71%) | 42/175 (24.00%) | 32/43 · **9/52** · 1/80 | 30/112 · 12/63 | 74 · 59.2% · 104 loops | **46/175 (26.29%)** |
| **Phase 3 FP32-RLVR MedHard s30** *(over-penalized)* | 1.038B | 32/175 (18.29%) | 39/175 (22.29%) | 31/43 · 7/52 · 1/80 | 28/112 · 11/63 | 81 · 49.4% · 96 loops | 42/175 (24.00%) |
| **Phase 4A Replay-Protected SFT p0330** *(10.8M)* | 1.038B | 35/175 (20.00%) | 36/175 (20.57%) | 28/43 · 8/52 · 0/80 | 25/112 · 11/63 | 95 · 41.9% · 89 loops | 43/175 (24.57%) |
| **Phase 4A Replay-Protected SFT p0670** *(22.0M)* | 1.038B | 34/175 (19.43%) | 36/175 (20.57%) | 30/43 · 6/52 · 0/80 | 24/112 · 12/63 | 105 · 39.6% · 84 loops | 42/175 (24.00%) |
| **Phase 4A Replay-Protected SFT final** *(32.8M)* | 1.038B | 35/175 (20.00%) | 37/175 (21.14%) | 30/43 · 7/52 · 0/80 | 24/112 · 13/63 | **104** · 37.8% · **77 loops** | 41/175 (23.43%) |
| **Phase 4B FP32-RLVR Balanced s08 (`fb91744b`)** ★ | 1.038B | 33/175 (18.86%) | 41/175 (23.43%) | 32/43 · **9/52** · 0/80 | 27/112 · **14/63** | 81 · 53.9% · 94 loops | **46/175 (26.29%)** |
| **Phase 4B FP32-RLVR Balanced s16 (`3e1b00fe`)** | 1.038B | 33/175 (18.86%) | 39/175 (22.29%) | 31/43 · 8/52 · 0/80 | 26/112 · 13/63 | 74 · 54.9% · 101 loops | 44/175 (25.14%) |
| **Phase 4B FP32-RLVR Balanced s24 (`fdf627b5`)** | 1.038B | 33/175 (18.86%) | **43/175 (24.57%)** | 33/43 · **10/52** · 0/80 | 29/112 · **14/63** | 71 · 65.2% · 109 loops | **46/175 (26.29%)** |
| *Reference Teacher: `MiniCPM5-2B`* *(locked `T=0`)* | *2.0B* | *56/175 (32.00%)* | *75/175 (42.86%)* | *40/43 · 26/52 · 9/80* | *44/112 · 31/63* | *91 · 84.3% · 53 loops* | *—* |

### 2A. Low-Variance `latest175 pass@5` (`T=0.6, top_p=0.95, n=5, seed=42`, 875 draws/ckpt)

| Checkpoint | SHA-256 (8) | `pass@1` (Unbiased, `n=5`) | **`pass@5`** | `pass@5` (`E / M / H`) | Platform (`AC / LC`) | Closed / Loops (`u5<0.7`) |
|---|---|---:|---:|---|---|---|
| **Stage 4B s100** *(Prev all-time best)* | `952ad836` | 23.66% (207/875) | 55/175 (31.43%) | — | — | — |
| **Phase 4A SFT final** *(32.8M stdio-heavy)* | `sft_p4a` | — | 50/175 (28.57%) | — | `+3 AC / -7 LC` vs `s19` | — |
| **Phase 2A FP32-RLVR s19** | `abe0a708` | 24.11% (211/875) | 58/175 (33.14%) | 38/43 · 17/52 · 3/80 | 36/112 · 22/63 | 421 / 454 loops |
| **Phase 4B FP32-RLVR Balanced s08** ★ | `fb91744b` | **24.80% (217/875)** | **59/175 (33.71%)** | 37/43 · **18/52** · **4/80** | **37/112 · 22/63** | **466 / 429 loops** |
| **Phase 4B FP32-RLVR Balanced s24** *(late narrowing)* | `fdf627b5` | 22.17% (194/875) | 52/175 (29.71%) | 36/43 · 13/52 · 3/80 | 35/112 · 17/63 | 402 / 489 loops |

---

## 2B. Full 1,055-Task LiveCodeBench v6 (`full1055`) Official Comparison

| Checkpoint | Protocol | `nothink@4K` (`T=0`) | `think@16K` (`T=0` Locked Greedy) | `think@16K` (`T=0.6`, Apples-to-Apples) | `think@16K` (`E / M / H`) | Platform (`AC / LC / CF`) | 2-Mode Union (Ref) |
|---|---|---:|---:|---:|---|---|---:|
| **Stage 4B s100** *(Prev all-time best)* | Historical `T=0.6` / `T=0` | 226/1,055 (21.42%) | 226/1,055 (21.42%) | 313/1,055 (29.67%) | `220 · 79 · 14` *(T=0.6)* | — | 356/1,055 (33.74%, T=0.6) |
| **Phase 3 FP32-RLVR MedHard s15** | Locked Greedy `T=0` | 241/1,055 (22.84%) | 285/1,055 (27.01%) | — | `195 · 81 · 9` *(T=0)* | `164 · 118 · 3` | 354/1,055 (33.55%, T=0) |
| **Phase 2A FP32-RLVR s19 (`abe0a708`)** | **ALL-TIME `full1055` RECORD** | **250/1,055 (23.70%)** | **293/1,055 (27.77%)** | **322/1,055 (30.52%, +9!)** | **`210 · 103 (+24!) · 9`** *(T=0.6)* | **`174 · 146 · 2`** *(T=0.6)* | 353/1,055 (33.46%, T=0) |
| **Phase 4B FP32-RLVR Balanced s08 (`fb91744b`)** | **ALL-TIME `pass@5` RECORD (`59/175`)** | — | — | **315/1,055 (29.86%, +2 vs 4B)** | **`216 · 89 · 10`** *(T=0.6)* | **`173 · 138 · 4`** *(T=0.6)* | — |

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
6. **Breakthrough #3 — First >30% Single-Mode `full1055` Record (`322/1,055 = 30.52%`) & Zero-Forgetting Verification on `s19`:**
   - Verified `rlvr_fp32_s4c_step00019.pth` (`sha256=abe0a708607a...`) directly on `T=0.6 full1055` (`think@16K`, apples-to-apples vs `Stage 4B s100`): **`322/1,055 (30.52%)`**, beating the prior all-time record (`313/1,055 = 29.67%`) by **`+9` tasks (`+0.85 pp`)**, led by a **`+24` jump on Medium** (`103/383 = 26.89%` vs `79/383`), `647` closed thoughts, and `424` loops (down from `644`).
   - Complete `eval_base_suite.py` verification on `s19` confirmed zero catastrophic forgetting: `0` NaN/Inf across 354 tensors, `HumanEval 56.10% (92/164)`, `MBPP 55.82% (211/378)` / `MBPP+ 47.88% (181/378)`, `GSM8K 4-shot 50.33% (151/300)`, `MMLU 0-shot 26.08%`, `ARC-C 32.68%/34.90%`, `BoolQ 61.22%/63.98%`, `WikiText-2 2K PPL 12.439 / 16K PPL 12.030` (`12k-16k` bucket `11.982`).
7. **Phase 4A Replay-Protected Ultra-Hard SFT (`32.8M`) Diagnosis & Phase 4B Pivot (`s4c_v2`):**
   - Built a spotless `0/0/0/0` 32.80M-token 16K bell-curve dataset (`98.1%` fill, `close_rate=1.000`, `19.2%` unique WASI-verified passing replay) and trained all 2,040 blocks in 22 min on native `train_cublas.py` (`~30K tok/s`).
   - `sft_p4a_final` cut greedy loops sharply (`108 → 77`, `104` closed) and raised `nothink@4K` (`33 → 35`), **but its `pass@5` gate (`50/175 = 28.57%`) dropped `-8` tasks vs `s19` (`58/175`)**: paired analysis revealed it gained `+3` new AtCoder solves (including 1 Hard `abc388_e`) while losing `7` LeetCode `class Solution` tasks because `sft_ultrahard_32k_v1` is overwhelmingly stdio competitive programming.
   - Added `--fp32_master_device cpu|cuda` to `trainer/train_packed_sft_pt.py` (`10/10` CPU tests passing) and launched **Phase 4B (`instinctv3_rlvr_fp32_s4c_v2`)** directly from `s19` on balanced `code_train.jsonl` (`25,321` rows: `35%` LeetCode / `30%` AtCoder / `35%` CF, `0/0/0/0`) with deeper `G=12` rollouts/problem, `T=0.90`, `entropy_floor=0.22`, and precision-first shaping (`lr=1.0e-6`, `neg_ratio=0.40`, `pass_len_bonus=0.15`, `overlong_penalty=0.12`).
8. **Breakthrough #4 — New All-Time `latest175 pass@5` (`59/175 = 33.71%`) & Unbiased `T=0.6 pass@1` (`24.80%`) Record on `s4c_v2_step00008`:**
   - `instinctv3_rlvr_fp32_s4c_v2_step00008.pth` (`sha256=fb91744b79e1...`) lifted `latest175 pass@5` to **`59/175 (33.71%)`** (`Easy 37/43`, `Medium 18/52`, `Hard 4/80`, `AC 37/112`, `LC 22/63`) and unbiased `T=0.6 pass@1` to **`24.80%` (`217/875` = `43.4/175`, `+0.69 pp` vs `s19`)** while cutting `n=5` loops from `454 → 429` (`466/875 = 53.3%` closed).
   - Step 24 (`fdf627b5`) tied greedy (`43/175`, union `46/175`) but dropped on `pass@5` (`52/175`, `LC 17/63`, `489` loops) after entropy dipped to `0.123` at step 19 — proving once again that `pass@5` catches late-RLVR exploration narrowing that greedy misses.
   - **Pivot to 1-Week (`168h`) Fixed-`1.038B` Spectrum-to-Signal (SSP) Campaign from `CPT v6-L3CoT v2 m30` (`73.16%` Macro `pass@5`, #1 base):** Implemented 24-core Rust `sft_ssp_v6.rs` ingesting `rStar-Coder` + `Nemotron-Cascade-SFT2` + `AM-Thinking` + `UltraData-SFT-2605` + `SYNTHETIC-2-SFT-verified` + `codeforces_cots` + certified `0/0/0/0` WASI RLVR traces (`~4.4B` tok Stage 1 @ `16K`, `~1.5B` tok Stage 2 @ `32K`, `0/0/0/0` decontaminated, `100%` AST-verified) to widen `latest175 pass@5` to `42–48%` before multi-stage `16K → 32K` FP32 RLVR.
