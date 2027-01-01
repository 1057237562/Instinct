# Instinct V3 Clean Medium/Hard Stage 2 (`sft_ssp_v9`) — Build & Deployment Audit

**Date:** 2027-01-01  
**Branch:** `feat/jax-optimized`  
**Audit basis:** [`docs/reports/2027-01-01-ssp-stage2-v8-audit/REPORT.md`](../2027-01-01-ssp-stage2-v8-audit/REPORT.md)  
**Builder:** [`scripts/data_builder/compcode_builder/examples/sft_ssp_v9.rs`](../../../scripts/data_builder/compcode_builder/examples/sft_ssp_v9.rs) (`sft_ssp_v8.rs` preserved untouched)  
**Runbook:** [`RUNBOOK.md`](RUNBOOK.md)

> **Executive Verdict (Updated after Scaled Production Build & Remote 5090 Deployment): `PASS_ZERO_LEAKAGE` · LIVE ON RTX 5090 (`PID 401111`).**  
> Sections 1–5 preserve the earlier VM Build 3 (`18.38M`-token validation slice) audit trail. Section 6 records the full 10-wave scaled `v9` corpus (`550,680` post-WASI rows / `565.56M` valid packed tokens across `19,762` fixed-`32,768` blocks, **`PASS_ZERO_LEAKAGE`** on `1,055` LCBv6 tasks, `0` core CoT loop violations, `0` supervised empty thinking blocks) deployed to the idle remote RTX 5090 (`sft_ssp_v8_32k` weights untouched) and actively training at `100%` GPU (`close_rate=1.000`, `unclosed=0`).

---

## 1. Materialized Build 3 Artifacts (Git-Ignored)

Root: `/home/antigravity/1057237562/Instinct/dataset/instinctv3_sft_ssp_v9_32k_medhard/`

| Path | Contents | Verified Status |
|---|---|---|
| `train_jsonl/part-00.jsonl` … `part-15.jsonl` | `16` shards × `190` rows = **`3,040`** rows (`18,381,773` tokens) | `3,040 / 3,040` unique SHA-256, `0` CRLF, `0` dupes |
| `provenance/part-00.jsonl` … `part-15.jsonl` | Paired metadata, oracle ratings, CoT counters & SHA-256 | `3,040 / 3,040` exact SHA-256 & metric parity |
| `train_parquet/part-00.parquet` … `part-15.parquet` | Zstd-compressed SFT Parquet compiled via Rust `dataset_compiler` | **`16 / 16` full-row `verify` passed (`value_mismatches=0`)** |
| `build.report.json` | Canonical pre-prune build report (`"report_phase": "pre_wasi_prune"`) | Exact match with recomputed totals, lanes & sources |
| `used_payload_hashes.txt` | `3,040` payload SHA-256 digests | Exact 1-to-1 match |

Parquet Arrow schema (identical across all 16 shards):  
`Field { "conversations": nullable List(Struct("role": Utf8, "content": Utf8, "reasoning_content": Utf8)) }`

Downloaded ungated VM raw inputs (~44 GB / 98 GB used):
- `dataset/v3_sft_sources/holdouts_v3_sft.jsonl` (`2,624` items incl. all `1,055` streamed LCBv6 tasks) & `dataset/v3_sft_sources/holdouts/lcbv6_all1055.jsonl`
- Oracles: `dataset/taco/ALL` (`21,429`), `dataset/v3_sft_sources/open_r1_codeforces` (`9,745` rated), `dataset/v3_rlvr_sources/leetcode_dataset/LeetCodeDataset-train.jsonl` (`2,641`)
- Sources: `dataset/v3_sft_sources/rstar_coder/seed_sft` (`20/20` shards, ZERO `synthetic_sft`), `dataset/v3_sft_sources/synthetic_2_sft_verified` (`6` shards), `dataset/v3_sft_sources/codeforces_cots` (`6` shards), `dataset/v3_sft_sources/nemotron_cascade_sft2_code/code_{10..14}.jsonl` (`5` shards, `14.90 GiB`).

---

## 2. Build 1 → Build 2 → Build 3 Progression

*Build 1 shards were superseded by Build 2 and Build 3; Build 1 values come from its build log and pre-cap inspection. Build 2 and Build 3 values come directly from their `build.report.json` and independent audit JSONs (`/tmp/audit_v9_results.json`, `/tmp/audit_v9_build3_results.json`).*

| Metric | Build 1 (pre-Wait-cap, `code_12..14`) | Build 2 (+Wait caps, `code_10..14`) | **Build 3 (+audit remediations, `code_10..14`)** |
|---|---:|---:|---:|
| **Rows / Unique problems** | `4,967` / — | `3,439` / `2,157` | **`3,040` / `1,932`** |
| **Tokens (exact)** | `34.93M` | `21,973,161` (`21.97M`) | **`18,381,773` (`18.38M`)** |
| **Rated M/MH/H token share** | `100.0%` | `100.0%` (`50.66%` M / `31.07%` MH / `18.26%` H) | **`100.0%` (`51.60%` M / `31.35%` MH / `17.05%` H)** |
| **Strict `{medium, hard}` (excl. `med_hard`)** | — | `68.93%` (`15.15M` tok) | **`68.65%` (`12.62M` tok)** |
| **`fn` token share** | `10.4%` | `26.42%` | **`28.33%`** (`5,208,025` tok) |
| **`avg_think_hesit_per_1kch`** | `1.57` | `0.88` *(lane avgs `0.33–1.22`)* | **`0.85`** |
| **`rstar:synth` rows / tokens** | `0` / `0` | `0` / `0` | **`0` / `0`** |
| **`Wait,` count (p50 / p90 / max)** | `rstar:seed_passed` p50=`25`, p90=`36`, max=`44` | `0` violations (`<=1.5/1K`, `<=12`) | **p50=`0` / p90=`3` / max=`11` (`0` violations)** |
| **`\bwait\b` count (max)** | `rstar:seed_passed` max=`138` | `0` violations (`<=2.5/1K`, `<=18`) | **p50=`3` / p90=`10` / max=`18` (`0` violations)** |
| **`u5_tail < 0.80`** | `0` | `0` | **`0`** (min `0.8000`) |
| **Rust sliding-512w step-128 `r_u5_win512_min < 0.80`** | *(not gated)* | `189` (min `0.7244`) | **`0`** (min `0.8012`) |
| **Collapsed-digit (`\d+ -> #`) sliding-512w `< 0.70`** | *(not gated)* | `104` (min `0.2067`) | **`0`** (min `0.7008`) |
| **Restart `>2.5/1K` / abs cap / burst `>=5` in 2,500ch** | *(burst not gated)* | `0` / `0` / `0` | **`0` / `0` / `0`** (cluster max `4`) |
| **`rc/code > 120x` (`>150x` / `>250x`, max)** | *(not gated)* | `38` `>150x` / `18` `>250x` (max `836.2x`) | **`0` `>120x`** (p50 `18.39x`, p90 `48.27x`, max **`118.00x`**) |
| **`<image` / `<img` tags** | *(not gated)* | `88–90` | **`0`** *(31 literal `[Image]` caught in audit → patched)* |
| **Q# / quantum rows (`open_r1_cf`)** | *(not gated)* | `7` | **`0`** (`0` `open_r1_cf` rows retained) |
| **Cyrillic in CoT (`reasoning_content`)** | *(not gated)* | `5` | **`0`** *(4 full-Russian `user` prompts caught → patched)* |
| **Duplicate fenced blocks `>=90` chars** | *(threshold 120)* | `2` | **`0`** |
| **`dup_para_ge3` (`>=120` norm chars, `>=3x`)** | *(not gated)* | `26` | **`1`** (`part-01.jsonl:104`, benign boilerplate → patched) |
| **Truncated / missing `</think>` / EOS / AST fail** | `0` | `0` | **`0`** |

Build 3 run summary: `elapsed_sec = 585.31s` (`4` threads, `--strict-mh-long --strict-mh-deep --strict-mh-only --allow-missing-stage1 --num-shards 16`), AST check `49,836` checked / `242` failed (`99.51%` pass), sibling bloat filter dropped `3,244 / 49,594` (`6.54%`).

### Build 3 Per-Lane Breakdown

| Lane | Rows | Tokens | Unique Probs | Rated M/MH/H | Strict M/H | `diff_tier` (M / MH / H rows) | `fn` % | `rtok` p50 / p90 / max | `hesit/1kch` | Sources (OCR / syn2 / rstar) |
|---|---:|---:|---:|---:|---:|---|---:|---|---:|---|
| `compcode_think_crisp_2k` | `897` | `1,443,801` | `602` | `100.0%` | `72.38%` | `570 / 271 / 56` | `58.25%` | `708 / 1,866 / 2,196` | `0.32` | `851 / 41 / 5` |
| `compcode_think_med_4k` | `605` | `2,536,347` | `435` | `100.0%` | `73.27%` | `413 / 160 / 32` | `43.90%` | `3,244 / 4,243 / 4,491` | `0.97` | `591 / 13 / 1` |
| `compcode_think_deep_8k` | `898` | `6,595,240` | `615` | `100.0%` | `66.51%` | `500 / 298 / 100` | `32.90%` | `6,264 / 7,949 / 8,487` | `1.11` | `860 / 38 / 0` |
| `compcode_think_hard_14k` | `632` | `7,639,111` | `484` | `100.0%` | `67.86%` | `274 / 204 / 154` | `14.19%` | `10,675 / 13,263 / 14,479` | `1.13` | `606 / 26 / 0` |
| `compcode_think_extreme_30k` | `8` | `167,274` | `8` | `100.0%` | `86.36%` | `0 / 1 / 7` | `0.00%` | `19,954 / 22,643 / 24,825` | `1.05` | `0 / 8 / 0` |
| **Total** | **`3,040`** | **`18,381,773`** | **`1,932`** | **`100.0%`** | **`68.65%`** | **`1,757 / 934 / 349`** | **`28.33%`** | — | **`0.85`** | **`2,908 / 126 / 6`** |

Sources by tokens: `r1_0528:OpenCodeReasoning` `17,489,694` (`95.15%`, Tier 2), `synthetic2:prime_rl_code` `876,027` (`4.77%`, Tier 1), `rstar:seed_passed` `16,052` (`0.09%`, Tier 1). Difficulty origins: `taco` `3,019` rows (`18,269,637` tok, `99.39%`), `leetcode` `21` rows (`112,136` tok, `0.61%`), `open_r1_cf` `0` rows. Empty lanes in this VM slice: `onpolicy_verified_rlvr_sdpo`, `compcode_nothink`, `compcode_debug_and_trace`, `math_reasoning_combo`, `en_stem_and_if`, `zh_bilingual`, `tool_calling`, `identity_instinct` (all `0` rows).

---

## 3. Dual Independent Subagent Re-Audit Verdicts (Build 3)

### A. `MedHard & Leakage Auditor` — **`CONDITIONAL PASS`**
- **Parity:** `16/16` SHA-256 (`3,040/3,040`, `0` mismatch, `0` CRLF, `0` dupes), `16/16` Parquet schema & `dataset_compiler verify` (`value_mismatches=0`), exact `build.report.json` match.
- **Leakage (`0` true leaks):**
  - vs `lcbv6_all1055.jsonl` (`1,055` tasks): `0` exact, `0` prefix-200, `0` substring-200; `33/33` unique 13-gram hits & `39/39` fuzzy rare 8-gram hits (max Jaccard `0.0294`) manually verified non-leaks.
  - vs `holdouts_v3_sft.jsonl` (`2,624` items): `0` exact, `0` prefix-200.
- **Hygiene (`0` violations):** `3,040/3,040` `ast.parse` + `compile(..., "exec")` + stdlib-only (no untrusted code executed), `0` special/control-token leaks, `0` unbalanced fences, `0` identity leaks (`9` benign `"created by"` matches), `0` interactive/`flush=True`, `0` `is_fn` style mismatches, `0` `rstar:synth`, `0` Easy / Easy `>4.5K`, `0` `CF>=2500`, `0` Q# (`2` classical FWHT `"Hadamard"` hits), `0` `<image`/`<img`, `0` Cyrillic in CoT.
- **Format variants (`0` unintended anomalies):** `2,274/2,274` (`problem_hash % 4 != 0`) and `301/301` (`problem_hash % 4 == 0 && is_fn`) use `('system','user','assistant')`; `465/465` (`problem_hash % 4 == 0 && !is_fn`) use the intentional legacy `('user','assistant')` system-less format variant inherited from `v6`/`v8`.
- **Filter escapes flagged:** `6` April Fools / hardcoded-lookup rows (3× `CF 290A` US Presidents list, 2× `CF 290D` AprilFool `[Image]`, 1× statement-less `APRILFOOL` example-only), `31` literal `[Image]` placeholders in `user` prompts, `4` full-Russian `user` prompts in `crisp_2k` (plus `23` single-char homoglyph hits like `С++`).

### B. `CoT Loop & Defect Auditor` — **`CONDITIONAL PASS`**
- **Automated gates (`11/12` at `0/3,040`):**
  - `0` `r_u5_win512_min < 0.80` (min `0.8012`, p50 `0.8563`)
  - `0` collapsed-digit `u5_win512_min < 0.70` (min `0.7008`, p50 `0.8406`)
  - `0` `u5_tail < 0.80` (min `0.8000`, p50 `0.9047`)
  - `0` `Wait,` (`>1.5/1K` or `>12`; max `11`, `1.496/1K`)
  - `0` `\bwait\b` (`>2.5/1K` or `>18`; max `18`, `2.423/1K`)
  - `0` restart `>2.5/1K`, abs cap, or burst `>=5` in `2,500` chars (cluster max `4`)
  - `0` `rc/code > 120x` (max `118.00x`)
  - `0` `extreme_medium_bloat` (`diff_tier <= 2 && rc_toks > 14,500`)
  - `0` duplicate fenced code blocks `>=90` chars
  - `0` `<image`/`<img`/missing-image admissions, `0` hardcoded `if/elif` chains, `0` Q#/April Fools regex hits
  - `0` truncation / missing `</think>` / special-token / EOS / provenance mismatches
  - **`1` minor hit:** `dup_para_ge3` at `part-01.jsonl:104` (`6e7701c2d98b`, un-fenced 6-line `stdin`-parsing boilerplate repeated `3x`).
- **Verbatim 10 worst-case rows:** **9 `CLEAN`** (incl. `part-02.jsonl:105` verbose `118.00x` `medium` `"VwV"` and `part-02.jsonl:75` `113.42x` Fibonacci divisibility proof), **1 `MILD DEFECT`** (`part-02.jsonl:32`, repetitive `4^N - 2^N` re-verification), **`0` infinite loops, `0` hallucinations, `0` missing-image or lookup corruption**.

---

## 4. Post-Audit Hardening Patched into `sft_ssp_v9.rs`

All 4 concrete Build 3 escapes are now patched and unit-tested directly in [`sft_ssp_v9.rs`](../../../scripts/data_builder/compcode_builder/examples/sft_ssp_v9.rs) (the release binary was rebuilt to stay in sync; Build 3 shards on disk predate this micro-patch and were **not** regenerated because this VM slice is not the 5090 training corpus):

1. `audit_remediation_prompt_ac()` now rejects literal `"[image]"` (`31` hits in Build 3) and `"aprilfool"` (`3` hits).
2. Added `is_statementless_prompt()` rejecting prompts starting with `"-----Input-----"` or `"Input\n"`/`"Input\r\n"` after optional `"### Question:"` (`23` statement-less prompts in Build 3, including all `3` `CF 290A` US Presidents lookup rows and the statement-less `APRILFOOL` row).
3. Added `cyrillic_prompt` guard dropping prompts with `>= 20` Cyrillic codepoints (`\u{0400}..=\u{04FF}`), removing all `4` full-Russian statements while keeping English prompts with stray homoglyphs (`С++`, `Сhef`).
4. Upgraded `dup_para_ge3` in `has_extra_cot_loop()` from `rc.split("\n\n")` to blank-line (`ln.trim().is_empty()`) paragraph splitting so whitespace-only blank lines (`\n \n`) are split consistently.

---

## 5. Remote RTX 5090 Replacement Readiness Gate — **`NOT READY`**

Do **not** replace or restart the live remote 5090 `v8` Stage 2 run with this VM-built dataset:

| Blocker | VM Build 3 (`instinctv3_sft_ssp_v9_32k_medhard`) | Required for Remote 5090 Stage 2 (`RUNBOOK.md`) |
|---|---|---|
| **Token scale & mixture** | `18.38M` tok (`3,040` rows), M/H-thinking only | `~260M` matched-token pilot (`--target-scale 0.40`) or full `~649M` Stage 2 (vs `v8` `931.35M`) |
| **Missing lanes & sources** | `0` `compcode_nothink`, `0` Stage 1 retention anchors (`debug/math/en/zh/tool/identity`), `0` `onpolicy`, `0` `UltraData-SFT-2605`/`OCR-2`/`AM-Thinking`, only `8` `extreme_30k` rows | All `D:\AI\Instinct` sources + `instinctv3_sft_ssp_v6_16k` prior Stage 1 state |
| **WASI execution verification** | `report_phase: "pre_wasi_prune"`, `wasi_receipt_tokens = 0` (no WASI runtime in VM) | `report_phase: "post_wasi_prune"` via `verify_ssp_v9_wasi.py` (`100%` of `rlvr_test_id` matches + optional example screen) |
| **Packed format & certification** | Unpacked `train_jsonl/` + `train_parquet/` (`16` shards) | Fixed-`32,768` Arrow IPC (`manifest.json`) via `pack_v3_sft_16k.py` + `PASS_ZERO_LEAKAGE` via `certify_sft_lcbv6.py` against full `18,299`-item `D:` holdouts + active `rlvr_v4` val/repair |
| **Remote access & policy** | No `~/.ssh` credentials in this VM | Run from `D:\AI\Instinct`; per `AGENTS.md` and `v8-audit/REPORT.md`, let `v8` finish (preserving `p0500` & `final`) or use `.pause_request` save-and-pause (never `kill`/`pkill`) |

### Residual Caveats
- **`pre_wasi_prune`:** No candidate Python code was executed in this Linux VM; AST/compile/stdlib checks confirm syntax & import safety only, not functional correctness.
- **TACO difficulty-label inflation:** `99.39%` of Build 3 tokens derive from upstream TACO difficulty labels (`medium`/`med_hard`/`hard`), so some easier tasks remain upstream-labeled `medium`/`med_hard`. The `rc/code <= 120x` and `extreme_medium_bloat` caps remove the worst inflated outliers.
- **Intentional format diversity:** `465` `(problem_hash % 4 == 0) && !is_fn` rows omit the `system` turn and include a brief summary after the closing code fence by design (inherited from `v6`/`v8`).

---

## 6. Scaled Production Build (`instinctv3_sft_ssp_v9_32k_scaled`) & Remote RTX 5090 Launch

After `sft_ssp_v8_32k` completed cleanly (`30,023 / 30,023` steps; both `p0500` and `final` `.npz` preserved untouched on `/root/autodl-tmp`), the full 10-wave scaled `v9` Stage 2 corpus was built with disk-bounded wave pools (`--emit-pool` / `--load-pools --allow-clean-rest-fill`), independently audited by both subagents, surgically scrubbed, WASI-verified, packed to fixed `32,768`, LCBv6-certified, and launched on the remote RTX 5090.

### 6.1 10-Wave Clean Supply & Merge Summary
- **External difficulty/test oracles (6):** `taco` (`21,429`), `apps` (`5,000`), `code_contests_rated` (`7,818`), `open_r1_codeforces_rated` (`9,745`), `leetcode_dataset` (`2,641`), `rlvr_v4_preverified` (`16,177`) + `code_val_verified.jsonl` (`103` exact / `20,045` 13-grams).
- **10 wave pools merged (`881.8M` clean AST-verified supply → `559.07M` selected before scrub):** `w1_local` (`125.4M`), `w2a_ocr2` + `w2b_ocr2` (`12.7M` Tier-1 pass@1 hydrated), `w3a_r1_1to3` + `w3b_r1_4to9` (`377.4M`), `w4a_am_code` (`60.6M`), `w4b_oci` (`271.3M` `OpenCodeInstruct` Tier-1 pass@1 with `average_test_score >= 0.999` & `>=3` all-pass unit tests), `w4c_anchors` (`48.6M` Stage 1 retention anchors: `zh`, `math`, `en_stem_if`, `tool`, `identity`), `w5_cp_v2_00` + `w5_cp_v2_01` (`Nemotron-SFT-Competitive-Programming-v2` Python shards 00 & 01, `~150M` pure competitive programming).
- **Pre-scrub merge totals:** `553,164` rows (`488,565` unique problems, `65,060` unique coding-thinking problems), `559.07M` tokens (`313.79M` coding-think: `91.92M` oracle-confirmed M/H + `157.91M` unmatched compcode/algorithmic + `63.96M` short Easy `<=4.5K`; `200.00M` Tier-1 `compcode_nothink`; `45.28M` anchors), `avg_think_hesit_per_1kch = 0.48`, `0` `rstar:synth`.

### 6.2 Dual Independent Full-Corpus Audits + Surgical Scrub
Both auditors scanned 100% of all `553,164` rows across 32 shards:
- **Core CoT loop & structure gates (`0` violations across `130,566` thinking rows):** `0` `Wait, > 12` or `> 1.5/1K`, `0` `\bwait\b > 18` or `> 2.5/1K`, `0` restarts `> 2.5/1K`, `0` restart bursts `>=5/2500ch`, `0` `u5_tail < 0.80`, `0` sliding-512w `u5 < 0.80`, `0` collapsed-digit `u5 < 0.70`, `0` `rc/code > 120x` in `compcode_think_*`, `0` `dup_para >= 3`, `0` special-token/`<think>` leaks, `0` non-ZH Cyrillic CoT, `0` AST/compile/stdlib errors, `0` LCBv6 leaks, and `20/20` longest `extreme_30k` (`25K–26K` tok) traces clean.
- **Post-audit surgical scrub (`2,353` rows dropped = `0.43%`, LF-only streaming with 100% per-row SHA-256 verification):** dropped `1,507` `<image`/`[Image]` placeholders (mostly `rlvr_v4_preverified` `nothink`), `316` statement-less prompts, `290` non-assistant-ending `tool_calling` rows, `113` mid-sentence truncated `r1_0528` `reasoning_content` rows, `89` `"as an AI"` CoT leaks, `13` full-Russian prompts, `11` explicit audit-flagged hashes (`2` wrapper-stripped `code_val:taco_2123` overlaps, `1` `CF 290A`, `7` dup-fenced blocks, `1` truncated `H4`), `8` UTF-8 `\ufffd`, `6` April Fools → **`550,811` rows / `553.92M` tokens**.

### 6.3 Remote Isolated WASI Pruning, 32K Packing & LCBv6 Certification
- **Isolated WASI full-suite verification (`verify_ssp_v9_wasi.py --workers 20 --timeout 3 --skip-preverified`):** `12,797` `rlvr_v4_preverified` rows trusted + **`1,315/1,315`** unverified `rlvr_test_id` matches executed in isolated `wasmtime` (`421.7s`): **`1,183` passed (`90.0%`), `131` failed/timed out and pruned** → **`550,680` rows / `553.16M` pre-pack tokens** (`report_phase: "post_wasi_prune"`).
- **Fixed-`32,768` Arrow IPC packing (`pack_v3_sft_16k.py`, `161.03s`):**
  - `total_blocks = 19,762` (`min_block_width = max_block_width = 32,768`, `16` shards)
  - **`total_valid_tokens = 565,555,214` (`565.56M`)**
  - **`total_supervised_tokens = 397,641,776` (`397.64M`, `70.31%` supervised)**
  - `supervised_empty_thinking_blocks = 0` (`431,316` unsupervised empty think / `431,316` supervised answers after empty think / `130,006` nonempty thinking blocks)
- **LCBv6 `1,055`-task Zero-Leakage Certificate (`audit_sft_ssp_v9_lcbv6.json`, `15.39s`):**
  - **Verdict:** **`PASS_ZERO_LEAKAGE`**
  - `checked_docs = 550,680`, `exact_hits = 0`, `prefix_220char_hits = 0`, `multi_16gram_non_degenerate_prose_hits_ge2 = 0`
  - Packed sample decode audit (`1,031` docs): `double_eos_docs = 0`, `double_think_docs = 0`, `bad_tail_docs = 0`
  - `manifest_sha256`: `9abf24b277bccb09dfb114bcd71b5f4b00267c4f0c9b881d7a0aebcf1d3847fc`
  - `build_report_sha256`: `a5dfa275eb3c789050ec74eb5f9bdbb57ab3b326c1d029b19b50886c5c69646f`

### 6.4 Remote RTX 5090 Stage 2 `v9` Launch Telemetry
- **Launcher:** `/root/instinct-runtime/run_v3_sft_ssp_v9_32k.sh` (`PID 401111`, log `/root/autodl-tmp/sft_ssp_v9_32k_out/train.log`)
- **Init weights:** Stage 1 final `/root/autodl-tmp/sft_ssp_v6_16k_out/instinctv3_sft_ssp_v6_16k_1536.npz` (`sha256: 51ff8ad44af344d5dd52b0e84f43873caf8ed8b5e1037f56644fd2217b5e1115`)
- **Dataset:** `/root/autodl-tmp/dataset/instinctv3_sft_ssp_v9_32k_scaled_packed/manifest.json` (superseded `v8` packed dataset & stale `3.1G` HF cache removed → `7.2G` free on `/root/autodl-tmp`, `21G` free on `/dev/shm`; `v8` `p0500` and `final` `.npz` preserved untouched)
- **Verified live run (`2027-01-02 03:09` CST):** RTX 5090 `100%` GPU util, `26,118 / 32,607 MiB` VRAM, `577.2 W`, `79°C`; step `64/19,762`: `loss = 0.150164`, `28,560.6 tok/s`, ETA `~329.5 min` (`~5.5h`), `ThinkStats: close_rate = 1.000, unclosed = 0` across all logged windows (`16/32/48/64`).

