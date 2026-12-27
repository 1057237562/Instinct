# Instinct V3 1B — `50/50 soup(v4_final, l3cot_m08)` 5-Dimension Evaluation Report (2026-12-26)

Complete 5-dimension base-model evaluation for **`50/50 soup(v4_final, l3cot_m08)`**, an equal linear weight merge (`0.50 / 0.50` in FP32, stored back in native dtype) of:

- **Parent A (`CPT v4 Final`, `step 244,155`):** `out/pretrain_v3_cpt_v4_ultracode_final_step244155_1536.pth` (`.pth` SHA-256 `388ac24cfe3d1a94...`, `.npz` SHA-256 `fc27bac7d7491cca...`)
- **Parent B (`CPT v6-L3CoT m08`, `step 3,000`, `49M` tok):** `out/cpt_v6_l3cot_milestones/pretrain_v3_cpt_v6_l3cot_m08_step3000_1536.pth` (`.npz` SHA-256 `d9f157e68df2487c...`; relative L2 drift from Parent A: `embed = 0.112%`, `trunk = 0.460%`)

---

## 1. Checkpoint & Harness Metadata

- **Merged Checkpoint:** `eval/cpt_v6_anchor_probe/soup_v4final_50_l3cot_m08_50_1536.pth` (`2.15 GiB`, SHA-256 `22cea0d7fcb7490c29e80c58ab5abb39d19dea08d2e0b0f9106a9ef9fd0be10c`)
- **Summary JSON:** [`soup_v4_50_m08_50_summary.json`](soup_v4_50_m08_50_summary.json)
- **Raw Task Artifacts:**
  - HumanEval: `eval/cpt_v6_anchor_probe/soup_v4_50_m08_50_he.jsonl`, `_metrics.json`, `_results.jsonl`, `_analysis.json`, `_analysis.md`
  - MBPP / MBPP+: `eval/cpt_v6_anchor_probe/soup_v4_50_m08_50_mbpp/mbpp_base_results.jsonl`, `mbpp_base_samples.jsonl`
- **Model & Precision:** Instinct V3 1B Dense (`1,038.20M` params), `scripts/eval_base_suite.py`, local `NVIDIA GeForce RTX 5070 Ti`, `torch.bfloat16`, `max_position_embeddings=16384`, `rope_theta=1000000.0`, tokenizer `./model_v3`, greedy `T=0`
- **Weight Health:** `354` live model tensors (`355` state-dict entries), `0` NaN, `0` Inf, `global_max_abs = 4.5625` (`model.norm.weight`), `q_norm` RMS `[1.274, 1.536]`, `k_norm` RMS `[1.265, 1.529]`, `1.93 GiB` VRAM weights

---

## 2. Full 5-Dimension Comparison vs Parents & Prior Checkpoints

| Dimension / Benchmark | CPT v3 `155k` | CPT v4 Final `244k` (Parent A) | CPT v6-L3CoT `m08` `3k` (Parent B) | `50/50 soup(v4, v5_m12)` (Prior Soup) | **`50/50 soup(v4_final, l3cot_m08)`** | Δ vs `v4_final` |
|---|---:|---:|---:|---:|---:|---:|
| **Code — HumanEval Base** (`164`, T=0) | `50.00%` (`82`) | **`59.76%`** (`98`) | `56.71%` (`93`) | `53.66%` (`88`) | **`58.54%` (`96/164`)** | `-1.22 pp` (`-2`) |
| **Code — MBPP Base** (`378`, T=0, WASI) | `64.55%` (`244`) | `66.93%` (`253`) | **`68.78%`** (`260`) | `68.52%` (`259`) | **`68.78%` (`260/378`)** | **`+1.85 pp`** (`+7`) |
| **Code — MBPP+** (`378`, WASI) | `54.50%` (`206`) | `54.23%` (`205`) | **`56.08%`** (`212`) | **`56.35%`** (`213`) | **`56.08%` (`212/378`)** | **`+1.85 pp`** (`+7`) |
| **Combined Code** `(HE + MBPP Base)/2` | `57.28%` | `63.34%` | `62.75%` | `61.09%` | **`63.66%`** | **`+0.32 pp`** |
| **Math — GSM8K 4-shot** (`300`, `answer_is`) | `45.00%` (`135`) | `44.67%` (`134`) | — | **`46.33%`** (`139`) | `43.33%` (`130/300`, `96.7%` fmt) | `-1.34 pp` (`-4`) |
| **Knowledge — MMLU 0-shot** (`14,042`) | `27.71%` (`26.39%` STEM) | `27.35%` (`27.31%` STEM) | — | **`28.09%`** (`26.99%` STEM) | **`27.45%`** (**`27.37%`** STEM) | **`+0.10 pp`** (`+0.06` STEM) |
| **Reasoning — ARC-Challenge** (`1,172`) | `30.89% / 33.36%` | `29.01% / 32.94%` | — | `29.95% / 33.87%` | **`29.78% / 32.94%`** (`acc / norm`) | **`+0.77` / `0.00 pp`** |
| **Reading — BoolQ val** (`3,270`) | `62.48% / 62.26%` | `57.13% / 62.20%` | — | `61.28% / 62.72%` | **`61.93% / 61.99%`** (`acc / norm`) | **`+4.80`** / `-0.21 pp` |
| **LM — WikiText-2 PPL** (`2K / 4K / 8K / 16K`) | `11.05 / 11.49 / 10.87 / 10.69` | `15.04 / 15.74 / 14.90 / 14.86` | `13.99 / — / — / 13.74` | `12.68 / — / — / 12.41` | **`14.37 / 15.01 / 14.22 / 14.14`** | **`-0.67` @2K / `-0.72` @16K** |

---

## 3. Detailed Sub-Benchmark Breakdown

### 3.1 Code Synthesis Diagnostics (HumanEval & MBPP / MBPP+)

- **HumanEval (`96/164 = 58.54%`, `39.6s`, avg completion `253.8` chars):**
  - **Per-task flip diff:**
    - vs `v4_final` (`98/164`): **`+4 / -6`** (net `-2`, `-1.22 pp`)
    - vs `l3cot_m08` (`93/164`): **`+10 / -7`** (net **`+3`**, **`+1.83 pp`**)
    - Emergent win (neither parent passed): `HumanEval/117`; shared-pass drops: `HumanEval/110`, `HumanEval/124`.
  - **Failure taxonomy (`68` failed):** `AssertionError 55`, **`NameError 7`** (lower than both `v4_final` `8` and `m08` `8`), `SyntaxError 2`, `RecursionError 1`, `TypeError 1`, `ValueError 1`, `IndexError 1`.
- **MBPP Base (`260/378 = 68.78%`) & MBPP+ (`212/378 = 56.08%`, gen `72.6s`, WASI grade `47.1s`):**
  - **Per-task flip diff:**
    - Base vs `v4_final`: **`+13 / -6`** (net **`+7`**, **`+1.85 pp`**); vs `l3cot_m08`: `+10 / -10` (net `0`; `2` emergent passes, `2` shared-pass drops).
    - Plus vs `v4_final`: **`+12 / -5`** (net **`+7`**, **`+1.85 pp`**); vs `l3cot_m08`: `+10 / -10` (net `0`).
  - **Style & CoT diagnostics:** `google_doc_rate = 98.15%`, `defensive_raise_rate = 11.9%` (`-1.6 pp` vs `v4_final`'s `13.5%`), `sanitized_empty_count = 10`, `avg_doc_chars = 293.5`, `avg_code_lines = 15.3`.
  - **Failure taxonomy (`118` failed):** **`AssertionError 92`** (down from `97` on `v4_final` and `94` on `m08`), `TypeError 10`, `KeyError 8`, **`NameError 4`** (down from `6` on `v4_final`), `ValueError 2`, `IndexError 1`.

### 3.2 Math, Knowledge, Reasoning & Reading Comprehension

- **GSM8K 4-shot (`300`, `answer_is`, `62.8s`):** `43.33%` (`130/300`), format compliance **`96.67%`** (`+2.34 pp` over `v4_final`'s `94.33%`).
- **MMLU 0-shot (`14,042`, `67.0s`):** `27.45%` overall — `Other 29.67%`, **`STEM 27.37%`**, `Humanities 27.18%`, `Social_Sciences 25.71%`.
  - Top 5 subjects: `public_relations` (`38.18%`), `conceptual_physics` (`37.87%`), `human_aging` (`36.32%`), `machine_learning` (`35.71%`), `international_law` (`35.54%`).
  - Bottom 5 subjects: `high_school_physics` (`20.53%`), `econometrics` (`20.18%`), `college_chemistry` (`20.00%`), `security_studies` (`19.18%`), `high_school_statistics` (`17.59%`).
- **ARC-Challenge (`1,172`, `12.2s`):** `29.78%` raw acc (`+0.77 pp` vs `v4_final`), `32.94%` length-normalized acc (`0.00 pp`).
- **BoolQ val (`3,270`, `40.9s`):** **`61.93%`** raw acc (**`+4.80 pp`** recovery over `v4_final`'s `57.13%`), `61.99%` length-normalized acc (`-0.21 pp`).

### 3.3 Long-Context Language Modeling (WikiText-2 Raw Test, 16K RoPE)

| Context Window | Stride | Scored Tokens | Avg NLL | PPL | BPB | Eval Time |
|---|---:|---:|---:|---:|---:|---:|
| `2,048` | `1,024` | `354,127` | `2.6654` | **`14.374`** | `1.0528` | `30.9s` |
| `4,096` | `4,096` | `354,041` | `2.7088` | `15.011` | `1.0699` | `13.9s` |
| `8,192` | `8,192` | `354,084` | `2.6544` | `14.217` | `1.0485` | `18.2s` |
| `16,384` | `16,384` | `354,106` | `2.6490` | **`14.140`** | `1.0463` | `26.8s` |

- **16K Position Buckets:** `0k–4k: 14.564` | `4k–8k: 13.603` | `8k–12k: 14.115` | `12k–16k: 14.302` — completely flat across `16K`, confirming intact long-context RoPE tracking after merging.

---

## 4. Takeaways

1. **Best Balanced Code Score to Date (`63.66%` Combined):** Merging `v4_final` with `l3cot_m08` in their tight linear basin (`0.46%` trunk drift, `0.11%` embed drift) preserves **100%** of `l3cot_m08`'s **`+1.85 pp`** MBPP Base (`68.78%`) and **`+1.85 pp`** MBPP+ (`56.08%`) uplift while recovering **`+1.83 pp`** HumanEval (`58.54%`, reducing `NameError` to `7` and MBPP `AssertionError` to `92`).
2. **Sharp Reading-Comprehension & Fluency Recovery Without Breaking Code:** Even with only half weight on `49M` rebalanced tokens, BoolQ raw accuracy jumps **`+4.80 pp`** (`57.13% -> 61.93%`), ARC-C raw accuracy rises `+0.77 pp`, MMLU STEM ticks up to `27.37%`, and WikiText-2 improves `-0.67` (`@2K`) / `-0.72` (`@16K`) with flat 16K buckets.
3. **Remaining Gap to Target (`60%` HE / `70%` MBPP / `<= 12.5` WT2):** `50/50 soup(v4_final, l3cot_m08)` sits `1.46 pp` (`3` tasks) shy of `60.0%` HumanEval, `1.22 pp` (`5` tasks) shy of `70.0%` MBPP Base, and still needs lower English perplexity (`14.37 -> <= 12.5`) and stronger GSM8K (`43.33% -> >= 45%`), which the uniformly shuffled `80/10/10` **`CPT v6-L3CoT v2 500M`** run is directly targeting.
