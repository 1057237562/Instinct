# Instinct V3 1B Dense — Muse-Glimmer-1.5 Distillation & OPD Plan (Toward LCBv6 60%)

**Date:** 2026-12-24  
**Goal:** Push Instinct V3 1B Dense (`1,038.20M` params, native `32K` context, `model_v3` `24,576` BPE) to **>= 60%** verified LiveCodeBench `release_v6` (`>= 105/175` `latest175`, `>= 633/1,055` `full1055`).

---

## 1. Starting Baselines (Verified Local WASI)

| Checkpoint | `latest175` `nt@4K` | `latest175` `t16K` | `latest175` `t32K` | `latest175` Union | `full1055` (`t16K` / Union) | Notes |
|---|---:|---:|---:|---:|---:|---|
| `stage4b_step00100.pth` | 36 | **50** | — | 52/175 (29.71%) | **313 / 356 (33.74%)** | All-time `full1055` record |
| `sft_best_medhard_32k_p0670.pth` | 33 | 47 | 47 | **53/175 (30.29%)** | — | Best 3-mode `latest175` (`Med 13/52`) |
| `opd_v2_cycle2_step00100.pth` | 29 | 43 | 41 | 51/175 (29.14%) | — | Best `latest175` Hard (`3/80`), plateaued on 2B teacher |
| `opd_v2_init.npz` (`soup(stage4b, p0670)`) | — | — | — | — | — | Starting init for Phase 1 below |

---

## 2. Teacher, Hardware & Memory Budget (Remote AutoDL RTX 5090)

- **Frontier Teacher:** `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (`29.6B` dense, `vocab_size = 202,048`, 3:1 SWA-2048 : Global, Apache 2.0), cached in `/dev/shm/muse_models/Muse-Glimmer-1.5-30B-NVFP4` (`17.43 GB`, SHA-256 verified, `5.87s` load to GPU, `15.03 GiB` GPU weight footprint).
- **Serving Engine:** `vLLM 0.36.0rc1.dev694` (`/root/autodl-tmp/vllm-venv`), native `MuseGlimmerForConditionalGeneration`, `--reasoning-parser muse_glimmer`, `enable_sleep_mode=True`.
- **Container Memory Budget:** Cgroup limit `90.0 GiB` (`18.0 GiB` `/dev/shm` + `4.6 GiB` active RSS → **`~67 GiB` usable free RAM**), easily fitting sleeping Muse weights (`15.03 GiB`) + offloaded 1B student/optimizer (`~4–6 GiB`) + optional ref model (`2.1 GiB`) during Phase 2 single-GPU OPD.
- **Compute Policy:** Keep local RTX 5070 Ti free; run all training, teacher serving, and LCBv6 generation (`--generate_only`) on the remote RTX 5090, and run WASI verification locally on CPU.

---

## 3. Data Pool & Decontamination Audit

Source pool: `dataset/instinctv3_rlvr_v3/code_train.jsonl` (`25,321` unique WASI-testable problems, `19,927` non-Easy):
- `hard`: `3,208` | `medium`: `3,631` | `unknown`: `13,088` (incl. `3,519+` Codeforces & `4,512+` PrimeIntellect) | `easy`: `5,394` (excluded).
- **Independent Audit against all `1,055` LCBv6 tasks (`test.jsonl`–`test6.jsonl`):**
  - `exact_match = 0`, `head20_match = 0`, `0` true overlaps (3 cross-platform title coincidences and 7 boilerplate substring false positives manually verified as unrelated problems; upstream holdout self-test `18,299/18,299`).
  - Phase 1 `verified_sft.jsonl`: **`0` exact, `0` prefix, `0` slug, `0` 12-gram** hits.

### Partitioning Across Phases (Strict Train/OPD Split)

| Partition | Problem Count | Difficulty & Platform Breakdown | Used In |
|---|---:|---|---|
| **Phase 1 Off-Policy Verified Set** | **3,107** unique | `1,427` Hard + `1,680` Medium (`1,771` CF, `1,051` LC, `208` AtCoder, `77` other; `97.5%` LCBv6 platform match) | Phase 1 Calibrated 32K SFT |
| **Phase 2 Unseen OPD+RLVR Pool** | **16,820** unique | `1,781` unseen Hard + `1,951` unseen Medium + `13,088` unseen Unknown (100% excluded from Phase 1) | Phase 2 On-Policy Muse OPD + Fixed WASI RLVR |
| **Phase 1 Hard Retries (Optional)** | `~1,000` Hard | Hard problems failed in Pass 0 (`effort=medium`), available for `effort=high` Pass 1 or Phase 2 RLVR | Phase 2 / Cycle 4 |

---

## 4. Phased Execution Plan

### Phase 1 — Cycle 3A Off-Policy Teacher-Calibrated 32K Distillation (`COMPLETED — REGRESSED & PRUNED`)
- **Goal:** Transfer `Muse-Glimmer-1.5`'s Hard+Medium algorithms and crisp sub-3K-token reasoning style into Instinct V3 1B while preserving multi-epoch entropy.
- **Data Hygiene:** 100% WASI-verified, pure Python stdlib (`stdlib_only=1`), surgical prompt-echo stripped (`strip_prompt_echo=1`), abrupt-cutoff filtered, Rust `audit_sft_loops.exe` verified `0.0%` loops / `0` structural leaks.
- **Teacher Logprob Calibration (`202,048 ↔ 24,576` cross-tokenizer):**
  - Scored all `3,107 / 3,107` traces via `score_muse_offpolicy_logprobs.py` (`9,472 prefill tok/s`, `99.69%` span alignment, `0` errors).
  - Packed into **`401` fixed-32K Arrow shards** (`12.97M` valid tokens, `10.96M` supervised tokens, **`100.0%` doc SHA-256 match**, **`99.84%` calibrated supervised tokens**).
  - Smooth teacher-ceiling CE in `model/dense_triton/elementwise.py` (`--teacher_cal_alpha_min 0.15 --teacher_cal_beta 1.5 --teacher_cal_margin 0.25`): full `1.0×` gradient when student lags Muse, smooth damping to `0.15×` once matched/exceeded.
- **Outcome:** Regressed to `34/175` 3-mode union (`p0330` `t16K=22`, `final` `t16K=26`, `64–89/175` severe loops). Root-caused to high LR (`2.0e-5`, 0% replay) forgetting + 30B telegraphic CoT capacity mismatch (see Section 5 autopsy). All Cycle 3A checkpoints pruned locally & remotely.

### Phase 2 — On-Policy `Muse-Glimmer-1.5` OPD + Correctness-First WASI RLVR (`PHASE 2B LIVE`)
- **Goal:** Eliminate off-policy exposure bias and style shock by training directly on the 1B student's *own* Hard+Medium rollouts with live `Muse-Glimmer-1.5-30B` token-level reverse-KL (`log P_T(span) - log P_S(span)`) + correctness-first WASI RLVR.
- **Dataset:** `code_train_phase2_unseen_medhard.jsonl` — **`15,117` unique WASI-testable problems** (`1,781` Hard + `1,951` Medium + `11,385` CF/AtCoder/LC/PI/CodeChef Unknown; `0` Phase 1 overlap, `0` LCBv6 overlap).
- **Single-GPU 30B Swapping Architecture (Verified Live):**
  - `vLLM 0.36` (`--enable-sleep-mode --max-model-len 20480 --gpu-memory-utilization 0.85`): `/sleep?level=1` frees `26.52 GiB` in `0.42s` (`892 MiB` resident, `31.22 GiB` free); `/wake_up` restores 30B model in `0.41s` (`8,034–8,436 prefill tok/s`).
  - Resume checkpoints placed on `/dev/shm` (`28 GiB` free) so `/root/autodl-tmp` (`12 GiB` free) only holds compact persistent weight snapshots (`2.1 GiB` each).
- **Phase 2A Autopsy (26 steps, cleanly paused & discarded):**
  - `Val step=25` collapsed to `4/100` (`87/100` `unclosed_think`) despite 26 OOM-free steps.
  - **Root Cause 1 (Wiring Bug):** `trainer/train_opd.py`'s sampled OPD branch was missing `rlvr_group_pass_counts`, `rlvr_skip_zero_pass`, `rlvr_skip_all_pass`, and `opd_clamp_failed_pos` in `combine_and_normalize_advantages(...)`, silently defaulting all 4 to `False`. Fixed and locked with a regression guard in `tests/test_muse_distillation.py` (`29/29` passed).
  - **Root Cause 2 (Copy-Induction Loop Hacking under `--skip_unclosed_think 0`):** On a `14,336`-token repetition loop, both student and 30B teacher predict `log P ≈ -0.01` via in-context copying (`raw_adv ≈ 0.0`), while genuine closed prose reasoning has `raw_adv ≈ -0.35`. Under `--adv_norm whiten`, subtracting `raw_mean = -0.28` gave every repetition-loop token `+0.37` positive advantage and every genuine closed trace `-0.28` negative advantage.
- **Phase 2B Autopsy (26 steps, cleanly paused & discarded — Major Repo-Wide Bug Catch):**
  - `Val step=25` dropped from `26/100` → `1/100` (`98/100 unclosed_think`), even at `T=0.6` (`0/8` closed) and `T=0.85` (`1/8` closed).
  - **Root Cause (`BatchedMuon(use_mantissa=True)` BF16 Truncation-Toward-Zero Shock):** The true FP32 master weights moved only `0.0099%` (`scale_ratio = 1.000000`), while `BatchedMuon`'s truncating BF16 split dropped 50% of all 224 hidden linear layers by `-1 ULP` immediately (`scale_ratio = 0.997212`, `rel_diff = 0.004020` = **`40.6×` larger** than the actual RL update). Reconstructing the exact same `step00026` weights with round-to-nearest BF16 instantly restored greedy Easy8 from `1/8` closed (`7/8` severe loops) to `4/8` closed (`0/8` severe loops).
  - **Secondary Fix:** Trailing `\r\n` immediately before `</think>` received `-4.0` from Muse (`<|eom|>` omits trailing newline). Fixed in `trainer/opd_utils.py`, and implemented lossless `FP32MasterWeightOptimizer` (`--fp32_master_weights 1`) in `trainer/train_opd.py` (31/31 tests green).
- **Phase 2C (FP32 Master Weights + AdamW + Muse-30B OPD `w=0.30` + WASI RLVR `w=1.00`, 21 steps, cleanly paused):**
  - Eliminated entropy collapse completely (`ent = 0.18–0.29` stable across all 21 steps, `177` passing traces archived → `399` total across Phase 2A/2B/2C).
  - `Val step=20` improved dramatically over Phase 2B (`1/100` → **`18/100`**), **but** still trailed `Val step=0 = 26/100` (`Hard 0/9`, `Med 2/25`, `65/100 unclosed_think`) due to cross-style Muse prose penalty + `cpt_v3`'s `3.0B`-token algorithmic prior ceiling.

### Phase 3 — CPT v4 Algorithmic Foundation Expansion (7.0B Algo archived; 4.0B UltraCode LIVE on AutoDL RTX 5090)
- **Strategic Pivot (User-Approved):** Push algorithmic foundation depth from `3.0B` (`cpt_v3`) to **`10.0B` cumulative algo CPT** (`+7.00B` tokens in CPT v4) before the next 32K SFT + FP32-master Correctness-First WASI RLVR cycle.
- **Expanded 7.00B Corpus (`pretrain_v3_cpt_v4_7b_algo_clean`, multithreaded Rust `compcode_builder`):**
  - **`4,966,713` rows**, exact **`7,000,000,000` tokens** (`90.3%` Rank-1 unique prompts).
  - **Mix:** `2.15B` (`30.7%`) worked competitive programming, deep algorithm analysis (`556M` analysis tokens), C++ CP (`222M`), & execution traces (`106M` CodeIO); `3.16B` (`45.1%`) strict algorithmic code & complexity lessons (Python, C++, Java, Go, JS, Rust, L2+L3); `1.76B` (`24.2%`) discrete math & mathematical proofs (`FineMath-4+`, `UltraData-Math L3`, `NuminaMath`, `MegaMath`).
  - **Verification:** `100%` row-by-row Rust audit passed with **`0` flags** against `18,814` holdout controls (`1,061` LCBv6), `56.47M` prior-pretrain doc IDs, and `892K` SFT solution hashes; `14` byte-shuffled `.bin.xz` shards (`6.805 GB`, SHA-256 verified) uploaded to `/root/autodl-tmp/dataset/cpt_v3_v4_7b_algo_clean_xz/` + local Parquet archive `dataset/pretrain_v3_cpt_v4_7b_algo_clean.parquet` (`7.38 GB`).
- **7.0B Algo run — cleanly paused and archived at step 81,798 (`2026-12-24 21:38`):**
  - Launched as `PID 819809` (`/root/instinct-runtime/run_v3_cpt_v4_7b.sh`) from the protected CPT v3 soup.
  - Init: protected `instinct_v3_cpt_v3_verified_3b_soup_w4.npz`.
  - Recipe: native 16K MXFP8 cuBLAS (`v2_mxfp8_16k`, Tier 0 `ckpt=5 hybrid=24`, `B=1, seq=16384, accum=6`, `427,246` microsteps / `71,208` opt steps, `LR=4e-5` sqrt schedule, `3%` warmup → `2%` min).
  - Stopped through save-and-pause at microstep **81,798** / cursor 81,798: **1,340,178,432 processed tokens**, last loss `0.47129`, verified full state. No milestone soup was reached before the stop.
  - Full weights (`2,303,263,354` bytes, SHA-256 `3e94916d…c49623`) and resume state (`8,608,480,858` bytes, SHA-256 `b1174bea…b00e4de8`) are archived locally under `checkpoints/cpt_v4_7b_step81798/` with `checkpoint_manifest.json` and the original launch script/log. The remote 7B Algo dataset and old output were removed only after both local files passed full SHA-256 verification.
- **UltraCode restart — LIVE (`PID 841929`, `/root/instinct-runtime/run_v3_cpt_v4_ultracode.sh`, started `2026-12-24 22:18:19`):**
  - New corpus: `pretrain_v3_cpt_v4_ultracode_pruned_clean`, **2,731,726 documents / 4,000,000,000 tokens** (UltraData-Code L3 only, globally shuffled seed 20261223). Eight byte-shuffled XZ shards plus manifest (`4.017 GB`) uploaded to `/root/autodl-tmp/dataset/cpt_v3_v4_ultracode_pruned_clean_xz/`; every shard matched the manifest SHA-256 remotely.
  - Fresh run and optimizer state from the same protected `instinct_v3_cpt_v3_verified_3b_soup_w4.npz`. All model/training hyperparameters and flags are identical to the 7B Algo run above; only the data path and output/cache/prefix names changed (new prefix `pretrain_v3_cpt_v4_ultracode`, outputs `/root/autodl-tmp/cpt_v4_ultracode_out`, resume `/dev/shm/cpt_v4_ultracode_ckpt`, milestones `/root/instinct-runtime/cpt_v4_ultracode_soup`).
  - The run reports **244,155 microsteps** for the 4.0B-token corpus at 16K. Startup verified on RTX 5090; first logged points (24/48/72 microsteps) had loss `0.5500 / 0.5731 / 0.4642` and roughly `38.5k tok/s`, with GPU memory ~27.9 GiB and 100% utilization.
  - **Mid-run verified evaluations (Dec 25):**
    - `step 125,418` (2.05B tokens, remote code check vs `cpt_v3_soup_w4`): HumanEval **`56.71%`** (`93/164` vs `49.39%`), MBPP **`66.93%`** (`253/378` vs `64.81%`).
    - `step 192,000` (3.146B tokens, `78.64%`, local RTX 5070 Ti full 5-dimension suite `eval/v3_cpt_v4_ultracode_step192000_benchmark_summary.json`, `0` NaN/Inf):
      - **Code:** HumanEval **`57.93%`** (`95/164`, `+7.93 pp` vs CPT v3), MBPP **`67.46%`** (`255/378`), MBPP+ **`55.82%`** (`211/378`).
      - **Math:** GSM8K 4-shot (`n=300`, `answer_is`) **`46.00%`** (`138/300`, `95.0%` format).
      - **Knowledge:** MMLU 0-shot (`n=14,042`) **`26.95%`** (STEM **`26.83%`**, `+0.44 pp` vs CPT v3).
      - **Reasoning / Reading:** ARC-Challenge `29.18% / 32.51%`, BoolQ `57.40% / 62.26%` (`acc / acc_norm`).
      - **LM / Long Context:** WikiText-2 PPL `14.94 / 15.64 / 14.80 / 14.75` (`2K / 4K / 8K / 16K`; flat across 16K buckets, expected pure-code domain shift).
- **Post-CPT-v4 Pipeline (Toward 60% LCBv6):**
  1. Build 4-way CPT v4 soup + verify base/fast-SFT-probe jump on LCBv6 `latest175`.
  2. Clean 32K SFT (`sft_best_medhard_32k` prose + verified on-policy/Muse passing traces) on CPT v4 soup.
  3. **Pure Correctness-First WASI RLVR (`--fp32_master_weights 1 --optimizer adamw --opd_weight 0.0 --rlvr_weight 1.0`, zero BF16 truncation, zero cross-style penalty)** + iterative RFT cycles until verified LCBv6 reaches `>= 60%`.

---

## 5. Experiment & Milestone Tracking Log

| Run / Checkpoint | Phase | Data / Steps | `latest175` `nt@4K` | `latest175` `t16K` | `latest175` `t32K` | `latest175` Union (E/M/H) | `full1055` | Status |
|---|---|---|---:|---:|---:|---|---:|---|
| `muse_offpolicy_c3_p0330` | Phase 1 (Ep 1) | 3,107 cal traces (~200 steps, LR=2e-5) | 25 | 22 | — | — (E:21 M:1 H:0 in t16k; 89 loops) | — | **REGRESSED (pruned)** |
| `muse_offpolicy_c3_final` | Phase 1 (Ep 3) | 3,107 cal traces (601 steps, LR=2e-5) | 25 | 26 | 23 | **34/175 (19.43%)** (E:27 M:7 H:0; 64–69 loops) | — | **REGRESSED (pruned)** |
| `muse_opd_p2a` | Phase 2A (buggy) | 26 steps (`skip_unclosed=0`, unwired guards) | — | — | — | Val `4/100` (`87` unclosed loops) | — | **PAUSED & DISCARDED (91 passes archived)** |
| `muse_opd_p2b` | Phase 2B (trunc bug) | 26 steps (`BatchedMuon` BF16 truncation shock) | — | — | — | Val `1/100` (`98` unclosed loops) | — | **PAUSED & DISCARDED (131 passes archived)** |
| `muse_opd_p2c` | Phase 2C (FP32 AdamW) | 21 steps (`fp32_master=1`, `opd_w=0.30`, stable ent) | — | — | — | Val `18/100` (`65` unclosed; `H:0/9 M:2/25`) | — | **PAUSED & DISCARDED (177 passes archived)** |
| `pretrain_v3_cpt_v4_7b` | **Phase 3 CPT v4 7.0B** | **7.00B algo+math+CP (`427,246` microsteps, 16K)** | — | — | — | — | — | **PAUSED & ARCHIVED at microstep 81,798 (1.340B tokens; full checkpoint local SHA-verified)** |
| `pretrain_v3_cpt_v4_ultracode` | **Phase 3 CPT v4 UltraCode** | **4.00B UltraCode L3 pruned clean (`244,155` microsteps, 16K)** | — | — | — | — | — | **LIVE (`PID 841929`, RTX 5090, started 22:18)** |

### Cycle 3A Off-Policy Autopsy (2026-12-24)
- **Verified NOT a code/kernel bug:** GPU parity check on Triton `cross_entropy_scaled` matched float64 exact reference (`loss diff = 5.33e-5`, `dX/dW rel_err = 2.4–2.9e-3`), `opd_v2_init.npz == .pth` (`max_abs_diff = 0.0`), and training `close_rate = 1.000`.
- **Root Cause 1 — Catastrophic Forgetting (`LR=2.0e-5, accum=2, 0% replay` on `3,107` traces):** Embedding drift hit `0.0206` in Ep 1 and `0.0300` by Ep 3 (`1.5×–2.2×` larger than `sft_best_medhard_32k_p0670`'s `0.0135` across 660M tokens!), causing even `nothink@4K` to drop `36 → 25` and Easy `think@16K` to drop `37/43 → 21/43`.
- **Root Cause 2 — 30B Telegraphic CoT Capacity Mismatch:** `Muse-Glimmer-1.5-30B` writes ultra-terse whiteboard fragments (`"N up to 50. We need simulate..."`) while executing algebra silently inside 30B weights. Overwriting our 1.04B model's explicit step-by-step scratchpad with terse fragments caused careless Easy bugs and `64–89/175` verbatim repetition loops on Medium/Hard.
- **Corrective Pivot:** Discard `muse_offpolicy_c3`, return to our verified record **`stage4b_step00100.pth` (`356/1,055` full / `52/175` latest175)**, and launch **Phase 2 On-Policy `Muse-Glimmer-1.5-30B` OPD (`--teacher_vllm_sleep 1`) + Fixed Correctness-First WASI RLVR** on the `15,117` unseen pool so the 1B student stays in its own working step-by-step reasoning style while getting dense 30B token-level error correction + verified WASI rewards.
