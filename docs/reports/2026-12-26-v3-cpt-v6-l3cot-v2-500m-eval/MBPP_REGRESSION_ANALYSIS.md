# Instinct V3 1B · CPT v6-L3CoT v2 (`m39` / `step 15,000`) MBPP Regression & Plateau Forensic Analysis

**Date:** 2026-12-26  
**Model:** Instinct V3 1B Dense (`1,038.20M`, BF16, `16K` context, initialized from `CPT v4 Final step 244,155`)  
**Eval Harness:** Local RTX 5070 Ti, `scripts/eval_base_suite.py` (0-shot greedy, EvalPlus sanitized MBPP/MBPP+, `n = 378`, `max_new_tokens = 384`, WASI sandbox)  
**Primary Sources:**
- `docs/reports/2026-12-26-v3-cpt-v6-l3cot-v2-500m-eval/REPORT.md`
- `eval/v3_cpt_v4_ultracode_final_step244155_mbpp/`
- `eval/cpt_v6_l3cot_v2_milestones/v3_cpt_v6_l3cot_v2_{m10,m20,m30,m39}_*_mbpp/`
- `eval/cpt_v6_l3cot_milestones/v3_cpt_v6_l3cot_m08_step3000_mbpp/`
- `eval/cpt_v5_milestones/v3_cpt_v5_rebalance_m12_step21000_mbpp/`

---

## Executive Summary

At `CPT v6-L3CoT v2` `m39` (`step 15,000` = `49.2%`, `246M` tokens), **MBPP Base dipped to `66.40%` (`251/378`)** — `-0.53 pp` (`-2` tasks) below init `CPT v4 Final` (`66.93%`, `253/378`), `-1.32 pp` (`-5` tasks) below `v2 m10` (`67.72%`, `256/378`), and `-3.71 pp` (`-14` tasks) below `CPT v5 m12` (`70.11%`, `265/378`).

Code-level and weight-drift forensics establish **two distinct mechanisms**:

1. **The `-2`-task dip vs `v4_final` is mild boundary noise — not structural degradation.** Docstring `Args:` Chain-of-Thought stayed intact (`98.4%`), defensive `raise` dropped (`16.4% → 7.4%`), mid-function 384-token truncations improved (`15 → 9`), and `MBPP+` remained `+1.06 pp` above `v4_final` (`55.29%` vs `54.23%`). Only 1 pre-`def` prose stop (`Mbpp/113`), 1 markdown `...` ellipsis hallucination (`Mbpp/145`, lost `m30 → m39`), and 7 single-line edge-case slips account for the dip.
2. **The deeper reason MBPP plateaued near `67%` instead of climbing to `70%+` is distribution lock-in / under-perturbation relative to `CPT v4 Final`.** Of the **32 tasks** where `v5 m12` (`70.11%`) beats `v2 m39` (`66.40%`), **26 / 32 (`81.3%`) already failed `v4_final`**. `v2 m39` agrees with `v4_final` on **`95.77%` (`362/378`)** of MBPP pass/fail outcomes and produces character-for-character identical buggy openings on `13/26` of the tasks `v5 m12` learned to solve. Training with `70%` `l3_py` (the exact UltraData-Code L3 distribution `v4` just trained 4.0B tokens on), gentle `2e-6` LR, and only `10%` EN / `10%` Math moved the trunk by just **`0.595%`** (`WT2 = 13.66` vs `v5 m12`'s `11.95`): ideal for protecting HumanEval (`59.15%–62.20%`), but insufficient to break `v4_final`'s entrenched natural-language spec-misreading habits.

---

## 1. Cross-Run Trajectory: Accuracy, Structure, and Weight Drift

| Checkpoint | Tokens | Peak LR / Embed Scale | Mix (Actual) | Embed / Trunk Drift vs `v4` | HE (`164`) | MBPP Base (`378`) | MBPP+ (`378`) | WT2 `2K` | `Args%` | `Raise%` | Mid-`def` Trunc Fails | New MBPP vs `v4` (`+gain / -loss`) |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `CPT v4 Final` (`244k`) | init | — | `100%` L3 Code | `0.000% / 0.000%` | `59.76%` (`98`) | `66.93%` (`253`) | `54.23%` (`205`) | `15.04` | `98.4%` | `16.4%` | `15` | baseline |
| **`v2 m10` (`3,000`)** | `49M` | `2e-6` / `0.10` | `80%` Code / `10%` Math / `10%` EN | `0.038% / 0.418%` | **`62.20%` (`102`)** | `67.72%` (`256`) | `55.29%` (`209`) | `14.22` | `98.4%` | `10.1%` | `12` | `+3` net |
| `v2 m20` (`6,000`) | `98M` | `2e-6` / `0.10` | `80%` Code / `10%` Math / `10%` EN | `0.086% / 0.469%` | `58.54%` (`96`) | `67.20%` (`254`) | `55.82%` (`211`) | `13.98` | `98.1%` | `10.3%` | `11` | `+1` net |
| `v2 m30` (`9,000`) | `147M` | `2e-6` / `0.10` | `80%` Code / `10%` Math / `10%` EN | `0.132% / 0.520%` | `59.15%` (`97`) | `67.46%` (`255`) | **`56.61%` (`214`)** | `13.84` | `98.1%` | `9.8%` | `13` | `+2` net |
| **`v2 m39` (`15,000`)** | `246M` | `2e-6` / `0.10` | `80%` Code / `10%` Math / `10%` EN | **`0.205% / 0.595%`** | `59.15%` (`97`) | **`66.40%` (`251`)** | `55.29%` (`209`) | `13.66` | `98.4%` | **`7.4%`** | **`9`** | **`+7 / -9` (`-2`)** |
| `v1 m08` (`3,000`) | `49M` | `3e-6` / `0.15` | `46%` Code / `27%` Math / `27%` EN *(stratified)* | `0.112% / 0.460%` | `56.71%` (`93`) | `68.78%` (`260`) | `56.08%` (`212`) | `13.99` | `98.4%` | `13.5%` | `8` | **`+19 / -12` (`+7`)** |
| **`v5 m12` (`21,000`)** | `344M` | `1.5e-5` / `1.00` | `60%` Code / `20%` Math / `20%` EN | `11.080% / 3.767%` | `47.56%` (`78`) | **`70.11%` (`265`)** | `56.35%` (`213`) | **`11.95`** | `98.9%` | `20.9%` | `6` | **`+30 / -18` (`+12`)** |

**Key Structural Observations:**
- **Error-type distribution is flat on `v2 m39` vs `v4_final`:**
  - `v4_final`: `AssertionError: 97, TypeError: 10, KeyError: 7, NameError: 6, ValueError: 3, IndexError: 1, RecursionError: 1`
  - `v2 m39`: `AssertionError: 98, TypeError: 10, KeyError: 7, NameError: 4, ValueError: 3, IndexError: 1, AttributeError: 1`
  - `v5 m12`: **`AssertionError: 89`** (`-9` fewer logic/spec failures than `v2 m39`), `TypeError: 8, NameError: 5, KeyError: 5, ValueError: 4, IndexError: 1, ZeroDivisionError: 1`
- **No docstring collapse or truncation regression:** `avg_doc` stayed `297.4c → 285.2c`, `Args:` held at `98.4%`, and `trunc_mid_def_fail` dropped from `15` (`v4_final`) to `9` (`v2 m39`). Trailing example assertions (`assert ...` after `return`) rose from `192 → 246` (increasing `hit384` from `245 → 279`), which occurs *after* the function body completes and did not raise mid-function truncation errors.
- **GSM8K co-movement:** On `v2`, GSM8K 4-shot held at `44.67%` (`134/300`) at `m10` (`49M` tok) and softened to `41.67%` (`125/300`, `-3.00 pp`) at `m39` (`246M` tok) despite `96.3%` format compliance — consistent with `10%` Math share diluting arithmetic sharpness relative to `70%` `l3_py`.

---

## 2. Exact Task-Level Breakdown of `m39` Regressions

### A. All 9 Tasks Regressed from `v4_final → v2 m39` (`+7 gained / -9 lost`)

| Task | `m10` | `m20` | `m30` | `v5 m12` | `m39` Error | Root Cause Observed in Generated Code |
|---|:-:|:-:|:-:|:-:|---|---|
| `Mbpp/102` | F | F | F | P | `AssertionError` | Ambiguous `snake_to_camel`: `v4` returned `PascalCase`; `m39` returned lower `camelCase` (`parts[0] + ...`). |
| `Mbpp/113` | P | P | P | P | `KeyError` | **Pre-`def` prose EOS:** stopped at 32 tokens with `"The test code above includes a comment..."` and emitted no `def check_integer`. |
| `Mbpp/223` | P | P | F | F | `AssertionError` | Binary-search majority-element boundary slip. |
| `Mbpp/240` | P | P | P | F | `AssertionError` | Slice-assignment slip: `result[-1:] = list2` (`v4`, `m30`) → `result[-1] = list2` (`m39`, nests list instead of splicing). |
| `Mbpp/455` | F | F | F | P | `AssertionError` | 31-day calendar list slip: `[1, 3, 5, 7, 8, 10, 12]` → `[5, 6, 7, 8, 9, 10, 11, 12]`. |
| `Mbpp/597` | F | F | F | P | `WASI trap` | Switched from `v4`'s passing solution to a binary-search partition loop that hit the WASI deadline. |
| `Mbpp/805` | P | F | F | P | `AssertionError` | Return-type wrap slip: `max_list = lst` → `result = [lst]`. |
| `Mbpp/92` | F | F | F | F | `AssertionError` | `prev_diff` initialization boundary slip in undulating-number check. |
| `Mbpp/94` | P | P | F | P | `AssertionError` | Return-field slip: `return min_tuple[0]` (`v4`) → `return min_tuple` (`m39`, omits `[0]`). |

### B. Notable Additional `m30 → m39` Flip (`+3 gained / -7 lost`)
- **`Mbpp/145` (`max_Abs_Diff`):** Passed in `m10`, `m30`, and `v5 m12` (`return max(arr) - min(arr)`), failed in `m39` with `TypeError: '>' not supported between instances of 'ellipsis' and 'int'` after generating literal markdown pseudocode `return max(abs(arr[0] - arr[-1]), abs(arr[1] - arr[-2]), abs(arr[2] - arr[-3]), ...)`.

---

## 3. Why MBPP Plateaued Near `67%` Instead of Reaching `70%+` (`v5 m12` Gap)

Comparing **`v5 m12` (`70.11%`, `265/378`)** against **`v2 m39` (`66.40%`, `251/378`)**:

- **Total flip set:** `v5 m12` passes **32 tasks** that `v2 m39` fails (`27 AssertionError`, `2 KeyError`, `1 TypeError`, `1 RecursionError`, `1 WASI trap`), while `v2 m39` passes **18 tasks** that `v5 m12` fails (net `-14` tasks).
- **81.3% of the gap (`26 / 32` tasks) ALREADY failed `v4_final`:**  
  `Mbpp/108, 120, 131, 137, 145, 16, 162, 274, 389, 392, 397, 419, 420, 453, 472, 477, 581, 624, 64, 742, 744, 781, 787, 86, 89, 9`.
  - Of these 26 tasks, `v1 m08` (`49M` tok) already passed **7**, whereas `v2 m10` passed only **3** and `v2 m39` passed **0**.
  - On **13 / 26 (`50%`)** of these tasks, `v4_final` and `v2 m39` share **identical first-200-character completions** — copying the exact same `v4` mistake verbatim:
    - **`Mbpp/108` (`merge_sorted_list`):** Both `v4_final` and `v2 m39` emit the exact same buggy 3-pointer `while` loop; `v5 m12` writes a clean `merged.sort()` and passes.
    - **`Mbpp/131` (`reverse_vowels`):** Both `v4_final` and `v2 m39` emit the exact same `vowels = set('aeiou')` (omitting uppercase); `v5 m12` writes `set('aeiouAEIOU')` and passes.
    - **`Mbpp/137` (`zero_count`):** Both `v4_final` and `v2 m39` emit the exact same spec-misreading bug `zero_count / len(arr)`; `v5 m12` accurately parses the English specification (`zero_count / non_zero_count`) and passes.
    - **`Mbpp/16` (`text_lowercase_underscore`) & `Mbpp/162` (`sum_series`):** `v2 m39` repeats `v4`-style partial spec checks (`any(part.islower()...)`, `i += 1` instead of `n - 2*i`); `v5 m12` parses the exact English constraints and passes.
- **Overall Lock-In Metric:**
  - `v4_final` vs `v2 m39` pass/fail agreement: **`362 / 378` (`95.77%`)** (`trunk drift = 0.595%`).
  - `v4_final` vs `v5 m12` pass/fail agreement: **`330 / 378` (`87.30%`)** (`trunk drift = 3.767%`).
  - **Union ceiling:** `v2 m10 | v5 m12` covers **`287 / 378` (`75.93%`)** of MBPP Base, proving the underlying 1B capacity is well above `70%`.

---

## 4. Mechanistic Diagnosis & Actionable Recommendations for Branching from `v2 m10`

| Factor | What Worked (Keep) | What Limited MBPP (Fix) |
|---|---|---|
| **Embedding protection (`--adam_embed_lr_scale 0.10`)** | Held embed drift to `0.038%–0.205%` (vs `11.08%` in `v5 m12`), lifting HE to **`62.20%` (`m10`)** and holding `59.15%` at `m39`. | Keep `adam_embed_lr_scale` at `0.10–0.15` so HE stays `>= 60%`. |
| **Uncompressed `Args:/Returns:` CoT & zero `raise`** | Preserved `98.4%` `Args:` CoT, cut `Raise%` to `7.4%`, and achieved record `56.61%` `MBPP+` at `m30`. | Also filter out literal `...` ellipsis pseudocode lines (`Mbpp/145`) and pre-`def` test-comment chatter (`Mbpp/113`) during corpus selection. |
| **Data diversity & EN/Math balance (`70% l3_py / 10% Math / 10% EN`)** | Protected `v4`'s Python syntax precision. | `70% l3_py` is the **same UltraData-Code L3 distribution `v4` already trained 4.0B tokens on**, leaving `WT2 = 13.66` and `GSM8K = 41.67%`. Branching from **`v2 m10` (`62.20%` HE, `67.72%` MBPP)** should increase **natural-language comprehension + math (`~18–20%` clean EN + `~15–18%` Math)** and mix **diverse non-`l3_py` clean CoT Python** (e.g. clean algorithmic/spec-to-code exercises with uncompressed reasoning, `0% l2_py`, `0% CJK`, `0% raise`, `0% ...`) so the model breaks `v4`'s verbatim MBPP spec-misreading habits while keeping embeddings locked. |
| **Trunk update budget (`2e-6` LR → `0.595%` trunk drift)** | Zero collapse risk. | Slightly higher trunk mobility (e.g. `3.5e-6–5.0e-6` peak cosine with `--adam_embed_lr_scale 0.10` locked so trunk moves `~1.0–1.5%` while embeddings stay `< 0.25%`) is needed to revise `v4`'s entrenched `AssertionError` habits without hurting HumanEval. |
