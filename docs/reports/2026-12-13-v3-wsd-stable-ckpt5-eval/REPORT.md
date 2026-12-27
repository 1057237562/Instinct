# Instinct V3 Stable Stage (`ckpt5`, 39.9B tokens) — Local GPU Benchmark Report

- **Date**: 2026-12-13
- **Source checkpoint**: `out/pretrain_v3_wsd_stable_ckpt5_1536.npz` (SHA-256: `626f1deb71e7540de6a3b52518a4ae9ec1ef2319b1f37a8563a0e1c1f113b52d`, archived 2026-12-13 13:38:01)
- **Converted weights (local, git-ignored)**: `out/pretrain_v3_wsd_stable_ckpt5_1536.pth` via `scripts/convert_cublas_checkpoint.py --dtype bf16`
- **Model**: Instinct V3 Dense (`standard`, 32 layers, `hidden_size=1536`, `intermediate_size=5504`, 16Q/4KV GQA, `head_dim=96`, QK-norm, `vocab_size=24576` tied, `rope_theta=1e6`, `max_position_embeddings=4096`)
  - Total parameters: **1,038,196,224** (1.038B)
  - Non-embedding parameters: **1,000,447,488** (1.000B)
- **Training progress**: Stage 1 Warmup+Stable (`pretrain_v3_wsd_stable_40b_xz`), `epoch=1`, `steps=3,246,744`, `processed_tokens=39,895,990,272` (~39.9B tokens, constant LR plateau prior to Stage 2 Decay & SFT)
- **Hardware & precision**: Local `NVIDIA GeForce RTX 5060 Ti` (8 GiB), `bfloat16` weights & compute

---

## 1. Weight Health & Inference Profile

| Check | Value |
|---|---|
| Tensors / NaN / Inf | 355 tensors, **0 NaN**, **0 Inf** |
| Global max `\|w\|` | `3.7969` (`model.layers.31.mlp.down_proj.weight`) |
| `q_norm` RMS (min / mean / max) | `1.171 / 1.295 / 1.407` |
| `k_norm` RMS (min / mean / max) | `1.171 / 1.277 / 1.395` |
| Linear weight RMS range | `0.0296` (`layers.10.self_attn.q_proj`) – `0.0454` (`layers.25.self_attn.v_proj`) |
| Final RMSNorm (`model.norm.weight`) | RMS `0.942`, range `[-0.004, 2.359]` |
| VRAM footprint | `1.98 GiB` weights (BF16); `4.04 GiB` peak during `batch=1` static-cache decode |
| Warm decode (`batch=1`, `inference_compile=auto`) | **142.6 tok/s** median (`143.1 / 142.5 / 142.6` across 3×128-token runs after 1×64-token warmup) |
| Batched decode (`batch=16`, HumanEval warm batches) | **1,496–1,713 tok/s** aggregate |

---

## 2. Benchmark Results (Base Pretrain, BF16)

| Benchmark | Split / Protocol | Metric | Score | Notes |
|---|---|---|---:|---|
| **HumanEval** | Official 164 tasks, `prompt_style=base`, greedy `T=0` | `pass@1` | **25.0%** (41/164) | 92.7% syntax+indentation valid; failures: 96 `AssertionError`, 10 `SyntaxError`, 2 `IndentationError`, 5 `TypeError`, 5 `NameError`, 2 `ValueError`, 1 `IndexError`, 1 `RecursionError`, 1 `Timeout` |
| **GSM8K** | First 300 test tasks, 4-shot base CoT, greedy | `exact` | **10.33%** (31/300) | **88.0%** `####` answer-format compliance |
| **WikiText-2** | Raw test (355,586 tok), ctx=2048 / stride=1024 | `PPL` / `BPB` | **13.91** / **1.042** | `3.646` UTF-8 bytes/token (`avg_nll=2.6327`) |
| **ARC-Easy** | Full test (2,376), 0-shot | `acc` / `acc_norm` | **59.72%** / 54.92% | Strong on only 4.4B EN FineWeb-Edu tokens |
| **ARC-Challenge** | Full test (1,172), 0-shot | `acc` / `acc_norm` | 28.75% / **30.55%** | Above 25% chance |
| **PIQA** | Full val (1,838), 0-shot | `acc` / `acc_norm` | **61.92%** / 61.81% | Physical commonsense |
| **BoolQ** | Full val (3,270), 0-shot | `acc` / `acc_norm` | **62.02%** / 62.20% | Reading comprehension |
| **MMLU** | Full test (14,042, 57 subj), 0-shot | `acc` | **28.91%** | Other `31.12%`, Social Sciences `28.76%`, Humanities `28.33%`, STEM `27.72%` |
| **HellaSwag** | First 2,000 val, 0-shot | `acc` / `acc_norm` | 33.10% / **41.95%** | Commonsense completion |
| **WinoGrande** | Full val (1,267), 0-shot | `acc` | **52.09%** | Coreference |
| **LAMBADA-OpenAI** | Full test (5,153), 0-shot | `acc` / `PPL` | **28.62%** / 57.77 | Narrative fiction last-word prediction |

---

## 3. Interpretation vs. Stage 1 Corpus Mix

Stage 1 (`STABLE_COMPONENTS` in `scripts/data_builder/v3_wsd_plan.py`) allocates **70.0% Code (28.0B) / 14.0% Math (5.6B) / 11.0% EN Edu (4.4B) / 5.0% ZH Edu (2.0B)**:

- **Code**: **25.0% HumanEval pass@1** pre-decay on 40B total tokens (decontaminated) confirms strong code-token efficiency and clean MXFP8+Muon optimization. Most remaining failures (96/123) are `AssertionError` logic/edge-case misses rather than syntax breakdown.
- **General English**: ARC-Easy (59.7%), PIQA (61.9%), BoolQ (62.0%), WikiText-2 (1.042 BPB), and 0-shot MMLU (28.9%, above chance across all 4 categories) show healthy cross-domain transfer despite only 4.4B general EN tokens.
- **Expected pre-decay gaps**:
  - Multi-step arithmetic precision on GSM8K (10.3% despite 88% format compliance) should improve sharply during Stage 2 Decay (20% math + LR annealing) and post-training.
  - Chinese prose (only 2.0B tokens, 5% of Stage 1) exhibits greedy repetition loops (`地处我国北方的中部...`), whereas English prose and Python code remain fluent.

---

## 4. Archived Files in This Directory

- `v3_wsd_stable_ckpt5_benchmark_summary.json` — consolidated metrics & hardware metadata
- `v3_wsd_stable_ckpt5_humaneval.jsonl_metrics.json` — official HumanEval `pass@1` summary
- `v3_wsd_stable_ckpt5_humaneval.jsonl_analysis.md` — per-problem HumanEval failure breakdown
- `v3_wsd_stable_ckpt5_gen_bench.json` — GSM8K 4-shot summary/samples, decode throughput, and qualitative completions
- `pretrain_v3_wsd_stable_ckpt5_1536.json` — sanitized PyTorch model config sidecar
- `pretrain_v3_wsd_stable_ckpt5_1536.SHA256SUMS.json` — source `.npz` checkpoint checksums (binary weights are intentionally excluded from git)


---

## 2026-12-28 Robust `pass@5` Re-Evaluation Addendum

Re-evaluated under the unified 14-checkpoint Base/CPT audit ([2026-12-28-v3-cpt-pass5-audit/REPORT.md](../2026-12-28-v3-cpt-pass5-audit/REPORT.md), RTX 5070 Ti BF16, greedy `T=0, batch=16` + sampled `T=0.6, top_p=0.95, n=5, seed=42`):

| Checkpoint (`sha256`) | HE Greedy | HE `T=0.6` `p@1` / `p@5` | MBPP Greedy | MBPP `T=0.6` `p@1` / `p@5` | MBPP+ Greedy | MBPP+ `T=0.6` `p@1` / `p@5` |
|---|---:|---:|---:|---:|---:|---:|
| `stage1_wsd_stable_ckpt5` (`21dba2627a`) | 24.39% | 22.20% / 38.41% | 47.62% | 40.16% / 61.38% | 38.89% | 32.75% / 53.97% |
