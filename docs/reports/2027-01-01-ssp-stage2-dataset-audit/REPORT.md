# Stage 2 (`32K`) SSP Dataset Deep Audit — Root Cause of Distribution Shift, Looping, and Weakened Capability

- **Date:** 2027-01-01 (`01:18 CST`)
- **Audited Corpus:** `dataset/instinctv3_sft_ssp_v6_32k_clean` (`436,666` rows · `346,143` unique problems · `1,464.20M` selected tokens · `45,963 × 32,768` packed blocks · `PASS_ZERO_LEAKAGE` under [audit_sft_ssp_v6_32k_clean.json](../2026-12-27-v3-lcb60/audits/audit_sft_ssp_v6_32k_clean.json))
- **Audit Mode:** 100% CPU-only (`0` GPU touch; zero training or dataset modifications)
- **Tools & Raw Artifacts:**
  - 24-core Rust full-corpus auditor (`22.25s`, 100% of `436,666` rows): [audit_stage2_ssp.rs](../../../scripts/data_builder/compcode_builder/examples/audit_stage2_ssp.rs) → [stage2_full_audit.json](./stage2_full_audit.json)
  - 16-worker WASI executable correctness audit (`195.5s`, `1,500` stratified rows across `1,320` unique 100%-WASI-preverified `rlvr_v4` problems): [wasi_executable_audit.json](./wasi_executable_audit.json) · [wasi_executable_audit_clean_summary.json](./wasi_executable_audit_clean_summary.json) · [wasi_audit_details.jsonl](./wasi_audit_details.jsonl)
  - Full `hard_14k` + `extreme_30k` hygiene & unmatched-source inspection (`23s`): [hygiene_and_unmatched_samples.json](./hygiene_and_unmatched_samples.json)
  - Real `extreme_30k` specimens: [extreme_specimens.json](./extreme_specimens.json)
  - Builder source & build reports audited: [sft_ssp_v6.rs](../../../scripts/data_builder/compcode_builder/examples/sft_ssp_v6.rs) · [Stage 2 build.report.json](../../../dataset/instinctv3_sft_ssp_v6_32k_clean/build.report.json) · [Stage 1 build.report.json](../../../dataset/instinctv3_sft_ssp_v6_16k/build.report.json)

---

## Executive Verdict

**Stage 2 (`1.464B` tokens) is structurally clean and zero-leakage (`0/0/0/0`), but its training distribution is severely miscalibrated for a `1.038B` Dense model.** We identified **six independent, quantitatively verified defects** that directly explain why Stage 2 trailed Stage 1 on remote RTX 5090 `16K` (`47` vs `56` `pass@5`) and `32K` (`50` vs `54` `pass@5`), increased `no_code` looping (`+92` on `32K`), and failed to yield passing answers beyond `16K` during `32K` greedy RLVR evaluations:

1. **Nearly one-third (`29.0%`) of executable `extreme_30k` solutions are WRONG or TLE** (`203/286 = 70.98%` clean oracle-matched WASI pass rate, collapsing from **`98.89%`** in `crisp_2k`!). In `r1_0528:OpenCodeReasoning` (`188.9M` tokens — **45.0% of `extreme_30k`**), **`36.0%` (`58/161`) fail execution** (`63.98%` pass rate).
2. **Double Difficulty Mismatch — Trivial-Problem Overthinking + Grandmaster Capacity Overshoot:**
   - **Too easy (overthinking bloat):** `27.35%` of matched `hard_14k` (`29.5M` tok) and `11.10%` of matched `extreme_30k` (`25.4M` tok) are **Easy** problems. Worse, **`392.3M` tokens (`46.7%` of `hard_14k + extreme_30k`)** come from two unmatched aggregators (`ud_think:rStar-Coder` `332.3M` + `r1_0528:opc-sft-stage2` `59.9M`) saturated with **9K–22K-token overthinking on trivial 15–35 line problems** (e.g., `16,700` tok for `add_without_operators`, `8,858` tok for 24-hour clock angle, `15,815` tok with `78` restarts for `wordPatternMatch`).
   - **Too hard (capacity overshoot):** Among `6,471` Elo-rated Codeforces rows in `extreme_30k`, **`44.3%` (`2,867`) are CF `2500–3500` (Grandmaster / IGM)** and **`64.8%` are CF `2200+`** — well beyond `1.038B` Dense capacity, where the teacher itself is wrong `~30–36%` of the time.
3. **Algorithm-Restart & Overthinking Epidemic:** `84.5%` (`15,888/18,792`) of `extreme_30k` and `72.1%` (`25,186/34,941`) of `hard_14k` traces contain **`>= 5` algorithm restarts**; **`51.7%` of `extreme_30k` have `>= 10` restarts** (`1,698` have `>= 20`), with median reasoning-to-code ratio **`51.9–55.3×`** (`p90 = 147–154×`). Across all lanes, higher restart count directly predicts lower WASI correctness (`92.3%` at `0–4` restarts → `79.8%` at `10–14` restarts).
4. **Severe Cross-Solution Bloat:** `48.3%` (`9,070/18,792`) of `extreme_30k` and `21.8%` (`7,619/34,941`) of `hard_14k` rows have a **shorter sibling for the exact same `problem_hash`** in `Stage 1 ∪ Stage 2` (`4,066` `hard_14k` rows were already solved in `<= 8.5K`, `1,086` in `<= 4.5K`; `3,219` rows across `hard_14k + extreme_30k` are `>= 2×` bloated over a sibling!).
5. **True Novelty is Far Lower Than Reported `35.8%`:**
   - **Exact byte-for-byte Stage 1 payload replay:** **`90.09%`** of all non-`extreme_30k` tokens (`940.67M / 1,044.16M`) are exact Stage 1 replays (`crisp_2k 88.6%`, `med_4k 99.5%`, `deep_8k 98.7%`, `hard_14k 84.8%`, `nothink 96.8%`). **`80.23%` of all unseen tokens (`420.04M / 523.53M`) live inside `extreme_30k` alone.**
   - **Same-problem overlap with Stage 1:** **`91.53%` of rows (`399,666 / 436,666`) and `81.91%` of tokens** are on problems already trained in Stage 1 (`hard_14k` is `92.09%` Stage 1 problems; `extreme_30k` is `49.79%` Stage 1 problems). Truly new competitive-coding rows across the entire `1.464B` corpus total only **`12,281` rows (`16.7%` of tokens)**.
6. **Builder Selection Bugs Starved Verified Sources & Collapsed `fn`-Call Balance:**
   - Our genuinely execution-verified sources (`synthetic2:prime_rl_code`: **`100.0%` WASI pass** `23/23`; `rstar:seed_passed`: **`100.0%`**) received only **`0.42%` combined** (`0.37% + 0.05%`), because `sft_ssp_v6.rs` set `quality_tier = 0` identically for verified and unverified sources and dropped `358,417` verified `rStar-Coder` rows on `hesit_gt_cap`.
   - `fn`-call (LeetCode) share collapsed from `57–58%` in `crisp/med/deep` to **`18.2%`** in `hard_14k` and **`11.55%`** in `extreme_30k`.
   - `90` non-stdlib solutions (`50` `numpy`, `28` `qiskit`, `8` `scipy`, `3` `pandas`, `1` `torch`) and **`289` interactive problems** (`230` in `extreme_30k`, `59` in `hard_14k`) slipped past syntax-only AST checks.

**Recommendation:** **Do NOT rerun the `1.464B` Stage 2 recipe.** Keep `Stage 1 final` as our primary SFT baseline, finish the running remote 5090 `32K` RLVR diagnostic queue (`P0/P1`), and — once authorized — test a strictly difficulty-gated, execution-verified, low-restart **`256M`-token Stage 2 v2 controlled pilot** initialized from `Stage 1 final` (Section 8).

---

## 1. Executable Correctness Audit (1,500 Stratified Solutions in WASI Sandbox)

We matched Stage 2 thinking rows by normalized `problem_hash` against our 100%-WASI-preverified `rlvr_v4` pool (`16,177` tasks), sampled `300` rows per thinking lane (`1,500` total spanning `1,320` unique problems), and executed every solution inside `scripts/wasi_lcb_judge.py` (`timeout = 3s`, `16` workers).

- **Harness integrity check:** `1,500/1,500` rows matched `is_fn` vs `stdio` interface cleanly (`0` interface-mode mismatches; `0` multi-answer/special-judge hints). Across all `1,500` rows, `91` failing `fn`-call rows were pure function-name mismatches (`def nextLetter` vs harness `next_letter`, `def isHappy` vs `is_happy`, because `OpenCodeReasoning` lacked starter signatures; **`0` passing rows** lacked the expected `def <fn>`). Excluding those `91` naming mismatches yields **`1,409` clean oracle-compatible solutions**, where `crisp_2k` achieves **`98.89%` (`268/271`)** — proving `< 1.1%` harness false-negative rate.

### 1.1 Executable Pass Rate Collapses Monotonically With Reasoning Length

| Stage 2 Lane | Raw WASI Pass (`n=300`) | Excl. `fn` Name Miss | Clean Oracle Pass Rate | Genuine Failures (`fail/n`) | Partial WA | Zero-Pass WA/RE | 3s TLE | `stdio`-Only Pass | `fn`-Matched Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `compcode_think_crisp_2k` (`≤2.2K`) | 89.33% (`268/300`) | 29 | **98.89%** (`268/271`) | **1.11%** (`3`) | 1 | 2 | 0 | 98.7% (`76/77`) | 99.0% (`192/194`) |
| `compcode_think_med_4k` (`2.2–4.5K`) | 84.67% (`254/300`) | 23 | **91.70%** (`254/277`) | **8.30%** (`23`) | 10 | 12 | 1 | 91.7% (`110/120`) | 91.7% (`144/157`) |
| `compcode_think_deep_8k` (`4.5–8.5K`) | 84.67% (`254/300`) | 15 | **89.12%** (`254/285`) | **10.88%** (`31`) | 12 | 18 | 1 | 89.0% (`113/127`) | 89.2% (`141/158`) |
| `compcode_think_hard_14k` (`8.5–14.5K`) | 82.33% (`247/300`) | 10 | **85.17%** (`247/290`) | **14.83%** (`43`) | 25 | 15 | 3 | 85.6% (`179/209`) | 84.0% (`68/81`) |
| **`compcode_think_extreme_30k` (`>14.5K`)** | **67.67%** (`203/300`) | 14 | **70.98%** (`203/286`) | **29.02%** (`83`) | **37** | **31** | **15** | **69.1%** (`152/220`) | **77.3%** (`51/66`) |
| **Total Stratified (`n=1,500`)** | **81.73%** (`1,226/1,500`) | 91 | **87.01%** (`1,226/1,409`) | **12.99%** (`183`) | 85 | 78 | 20 | 83.7% (`630/753`) | 90.9% (`596/656`) |

### 1.2 Clean Executable Pass Rate by Source & in `hard_14k` / `extreme_30k`

| Source | All Lanes Clean Pass | Partial WA / Zero / TLE | In `hard_14k` Clean Pass | In `extreme_30k` Clean Pass | Stage 2 Tokens in `hard+extreme` |
|---|---:|---|---:|---:|---:|
| `synthetic2:prime_rl_code` *(verified)* | **100.00%** (`23/23`) | `0 / 0 / 0` | **100.0%** (`5/5`) | `100.0%` (`1/1`) | `3.77M` (`0.45%`) |
| `rstar:seed_passed` *(verified)* | **100.00%** (`1/1`) | `0 / 0 / 0` | — | — | `0.01M` (`0.00%`) |
| `r1_0528:TACO` | **92.92%** (`394/424`) | `16 / 14 / 0` | **88.24%** (`45/51`) | **91.30%** (`21/23`) | `14.60M` (`1.74%`) |
| `am_thinking:code` | **89.66%** (`78/87`) | `2 / 6 / 1` | **100.0%** (`5/5`) | `100.0%` (`1/1`) | `9.71M` (`1.16%`) |
| `ud_think:OpenCodeReasoning-2` *(OCR-2)* | **84.75%** (`50/59`) | `3 / 3 / 3` | — | **84.62%** (`44/52`) | `86.52M` (`10.30%`) |
| **`r1_0528:OpenCodeReasoning`** *(OCR-1, unverified!)* | **84.18%** (`633/752`) | `55 / 49 / 15` | **84.21%** (`192/228`) | **63.98%** (`103/161`) | **`291.59M` (`34.71%`)** |
| **`ud_think:OpenCodeReasoning`** *(OCR-1, unverified!)* | **75.44%** (`43/57`) | `7 / 6 / 1` | — | **70.21%** (`33/47`) | **`40.48M` (`4.82%`)** |

**Key takeaway:** Unverified `OpenCodeReasoning` v1 (`r1_0528:OpenCodeReasoning` + `ud_think:OpenCodeReasoning`) accounts for **`224.4M` tokens (`53.4%`) of `extreme_30k`** and fails WASI execution **`34.6%` of the time (`72/208`)** — meaning Stage 2 spent **`~78M` tokens inside `extreme_30k` supervising objectively wrong or TLE teacher traces!**

### 1.3 More Teacher Restarts Directly Predict Wrong Solutions (Clean Oracle-Matched, `n=1,409`)

| Restart Pivots in Teacher CoT | Clean Oracle-Matched Pass Rate | Delta vs `0–4` |
|---|---:|---:|
| **`0–4` restarts** | **92.29%** (`539/584`) | baseline |
| **`5–9` restarts** | **86.75%** (`347/400`) | **−5.54 pp** |
| **`10–14` restarts** | **79.84%** (`206/258`) | **−12.45 pp** |
| **`15+` restarts** | **80.24%** (`134/167`) | **−12.05 pp** |

---

## 2. True Algorithmic Difficulty vs Reasoning-Length Bucketing

We matched every Stage 2 row against **6 independent external difficulty oracles** (`TACO` `21,429`, `rlvr_v4` `16,177`, `code_contests` `7,983`, `open_r1_codeforces` `7,584`, `APPS` `5,000`, `LeetCodeDataset` `2,641`), yielding `33,338` matched thinking rows (`25.3%` of `hard_14k`, `58.8%` of `extreme_30k`), plus AST/keyword algorithmic complexity classification across 100% of rows.

### 2.1 External Difficulty Distribution Across Thinking Lanes (`%` of Oracle-Matched Rows)

| Lane | Rows | Matched (`%`) | Easy | Medium | Med-Hard | Hard | Very Hard | Code AST: `basic_impl` | `fn`-Call (`%`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `crisp_2k` | 58,818 | 6,485 (`11.0%`) | **88.42%** | 7.37% | 2.76% | 1.45% | 0.00% | **78.8%** | 56.97% |
| `med_4k` | 35,654 | 2,577 (`7.2%`) | **72.72%** | 18.67% | 6.09% | 2.44% | 0.08% | **57.8%** | 58.26% |
| `deep_8k` | 34,955 | 4,380 (`12.5%`) | **57.99%** | 26.94% | 9.59% | 4.29% | 1.19% | **45.5%** | 56.80% |
| **`hard_14k`** | 34,941 | 8,842 (`25.3%`) | **27.35%** (`29.5M` tok) | **33.33%** | 16.65% | 14.18% | 8.49% | **30.5%** (`10,645`) | **18.22%** |
| **`extreme_30k`** | 18,792 | 11,054 (`58.8%`) | **11.10%** (`25.4M` tok) | 17.76% | 15.06% | **26.67%** | **29.41%** | 10.4% (`1,960`) | **11.55%** |

### 2.2 Codeforces Elo Rating Breakdown (`hard_14k` vs `extreme_30k`)

| Codeforces Elo Bucket | `hard_14k` (`n=4,345` rated) | `extreme_30k` (`n=6,471` rated) | Fit for `1.038B` Dense Model |
|---|---:|---:|---|
| `CF ≤ 1200` (Easy) | **801 (`18.4%`)** | 247 (`3.8%`) | **Overthinking bloat** (should be `≤ 2K`) |
| `CF 1300–1500` (Easy-Med) | **773 (`17.8%`)** | 365 (`5.6%`) | Should be `≤ 4.5K` |
| `CF 1600–1800` (Medium) | **988 (`22.7%`)** | 703 (`10.9%`) | **Prime target** (`2K–8.5K`) |
| `CF 1900–2100` (Med-Hard) | **760 (`17.5%`)** | 961 (`14.9%`) | **Prime target** (`4K–14.5K`) |
| `CF 2200–2400` (Hard) | 441 (`10.1%`) | **1,328 (`20.5%`)** | Stretch upper bound (`8.5K–20K`, verified only) |
| **`CF 2500+` (GM / IGM)** | 582 (`13.4%`) | **2,867 (`44.3%`)** | **Severe capacity overshoot + ~30–45% wrong!** |

### 2.3 What Is Inside the Unmatched `392.3M` Tokens of `hard_14k + extreme_30k`?

Two unmatched synthetic/general SFT aggregators account for **`46.7%` (`392.3M / 840.1M` tokens)** of `hard_14k + extreme_30k`:
- **`ud_think:rStar-Coder`:** `20,040` rows (`235.61M` tok = **56.1% of `hard_14k`**) + `4,728` rows (`96.74M` tok = **23.0% of `extreme_30k`**) = **`332.35M` tokens** (`0.01%` oracle match because problems are LLM-paraphrased synthetic variants).
- **`r1_0528:opc-sft-stage2`:** `3,927` rows (`44.31M` tok in `hard_14k`) + `856` rows (`15.63M` tok in `extreme_30k`) = **`59.95M` tokens** (`0%` oracle match — general OpenCoder SFT prompts).

Direct specimen inspection ([hygiene_and_unmatched_samples.json](./hygiene_and_unmatched_samples.json), [extreme_specimens.json](./extreme_specimens.json)) shows these unmatched lanes are packed with **introductory / Easy-Medium tasks padded into 9K–22K-token monologues**:
- `r1_0528:opc-sft-stage2` (`extreme_30k`, **`rc = 16,700` tok**, `15` lines): *"Write a function to find the sum of two integers without using the + and - operators."* (LeetCode 371 Easy/Med!)
- `r1_0528:opc-sft-stage2` (`extreme_30k`, **`rc = 15,815` tok**, **`78` restarts**, `38` lines): `wordPatternMatch` (LeetCode 291 backtracking)
- `r1_0528:opc-sft-stage2` (`hard_14k`, **`rc = 10,280` tok**): *"implement the Radix Sort algorithm"*
- `r1_0528:opc-sft-stage2` (`hard_14k`, **`rc = 9,602` tok**): Kakao darts game scoring (Easy!)
- `ud_think:rStar-Coder` (`hard_14k`, **`rc = 8,858` tok**, `27` lines): *"angle between the hour and minute hand of a 24-hour analog clock"*
- `ud_think:rStar-Coder` (`hard_14k`, **`rc = 12,609` tok**, `31` lines): subarray product sign parity (CF 1215B, rating 1400)
- `ud_think:rStar-Coder` (`hard_14k`, **`rc = 8,736` tok**, `35` lines): count non-rival pairs with even `s_a + s_b` (parity counting, ~CF 1000)
- `r1_0528:TACO` (`extreme_30k`, **`rc = 14,614` tok**, `21` lines): `sum_fib(n)` (TACO Easy — sum of factorials of first `n` Fibonacci numbers!)

---

## 3. Repetition, Restarts, Self-Verification & Overthinking Pathology

| Lane | `rc_tok` (`p50 / p90`) | Restarts (`mean / p50 / p90`) | Restarts `≥5` (`%`) | Restarts `≥10` (`%`) | Restarts `≥20` | `rc / code` Ratio (`p50 / p90 / p99`) | Verify Markers (`p50 / p90`) | Post-Impl Tail (`p50 / p90`) | `u5_tail < 0.80` (`%`) | `u5_tail < 0.70` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `crisp_2k` | `652 / 1,632` | `0.23 / 0 / 1` | 246 (`0.4%`) | 56 (`0.1%`) | 10 | `7.4× / 23× / 53×` | `0 / 3` | `23% / 59%` | 2,976 (`5.1%`) | 445 |
| `med_4k` | `3,104 / 4,169` | `2.31 / 2 / 5` | 5,033 (`14.1%`) | 458 (`1.3%`) | 113 | `24.0× / 59× / 166×` | `4 / 8` | `23% / 66%` | **9,467 (`26.6%`)** | 3,307 |
| `deep_8k` | `6,020 / 7,880` | `5.47 / 4 / 10` | 17,367 (`49.7%`) | 4,477 (`12.8%`) | 351 | `38.2× / 102× / 321×` | `8 / 15` | `22% / 70%` | **8,668 (`24.8%`)** | 3,065 |
| **`hard_14k`** | `10,997 / 13,654` | **`8.20 / 7 / 15`** | **25,186 (`72.1%`)** | **11,555 (`33.1%`)** | **986** | **`55.3× / 154× / 533×`** | **`10 / 20`** | `15% / 57%` | **4,507 (`12.9%`)** | **960** |
| **`extreme_30k`** | `20,633 / 26,837` | **`11.20 / 10 / 19`** | **15,888 (`84.5%`)** | **9,718 (`51.7%`)** | **1,698** | **`51.9× / 147× / 502×`** | **`10 / 22`** | `14% / 46%` | **2,462 (`13.1%`)** | **578** |

**Why did `sft_ssp_v6.rs` let this through?**
1. `pivot_ac()` ([sft_ssp_v6.rs:248](../../../scripts/data_builder/compcode_builder/examples/sft_ssp_v6.rs#L248)) matched only 14 narrow literal strings (`"but wait"`, `"wait,"`, `"hmm,"`) and missed `"Wait."`, `"Wait!"`, `"Wait..."`, `"Actually,"`, `"Let's rethink"`, `"No, that's wrong"`, `"Alternatively,"`, etc. — allowing traces with **20–78 genuine restarts** past `max_pivots = 16`.
2. `word_u5` tail filtering ([sft_ssp_v6.rs:1025](../../../scripts/data_builder/compcode_builder/examples/sft_ssp_v6.rs#L1025)) only ran for `rc_toks > 8,500`, leaving **`18,135` low-diversity tail rows (`u5_tail < 0.80`)** in `med_4k` and `deep_8k` completely unguarded, and used raw whitespace splitting (punctuation-sensitive) instead of normalized word n-grams.

This directly mirrors our benchmark pathology: training `57.4%` (`840M` tok) of Stage 2 on traces averaging **`8.2–11.2` restarts** and **`10–11` self-verification passes** taught a `1.038B` model to keep doubting and restarting forever rather than converging to code — causing **`+92` extra `no_code` responses at `32K`** (`530` vs `438`) and **`0/273` passing responses above `16K`** in greedy `32K` RLVR evaluations!

---

## 4. Cross-Solution Length Bloat (Same `problem_hash` in `Stage 1 ∪ Stage 2`)

Comparing every Stage 2 row's reasoning length against the **shortest sibling trace for the exact same `problem_hash`** across `Stage 1 ∪ Stage 2`:

| Lane | Rows With Shorter Sibling (`%`) | Sibling Exists `≤ 8.5K` | Sibling Exists `≤ 4.5K` | Bloated `≥ 2×` (`%` of lane) | Bloated `≥ 4×` | Bloat Ratio (`p50 / p90 / p99`) |
|---|---:|---:|---:|---:|---:|---:|
| `crisp_2k` | 14,970 (`25.5%`) | 14,970 | 14,970 | 4,008 (`6.8%`) | 1,005 | `1.46× / 3.27× / 7.96×` |
| `med_4k` | 8,566 (`24.0%`) | 8,566 | 8,566 | 4,721 (`13.2%`) | 2,848 | `2.26× / 10.92× / 20.88×` |
| `deep_8k` | 8,545 (`24.4%`) | 8,545 | 5,836 | 3,292 (`9.4%`) | 1,647 | `1.66× / 10.20× / 31.75×` |
| **`hard_14k`** | **7,619 (`21.8%`)** | **4,066** | **1,086** | **1,426 (`4.1%`)** | **489** | `1.34× / 2.87× / 33.41×` |
| **`extreme_30k`** | **9,070 (`48.3%`)** | **741** | **147** | **1,793 (`9.5%`)** | **144** | `1.45× / 2.34× / 4.95×` |

Nearly **half (`48.3%`) of `extreme_30k`** and **`21.8%` of `hard_14k`** teach the model a dramatically longer monologue for a problem that already has a much shorter solution in our own corpus (`4,807` `hard+extreme` rows already had a `≤ 8.5K` sibling; `1,233` already had a `≤ 4.5K` sibling!).

---

## 5. True Novelty vs Stage 1 Exact Replay & Problem Overlap

The builder reported `unseen_token_share = 35.76%` (`523.53M` tok). Computing **both exact payload-hash replay** and **same-`problem_hash` overlap** per lane exposes where that `35.76%` actually came from:

| Stage 2 Lane | Rows | Total Tokens | Exact Stage 1 Payload Replay (`rows` / `% tok`) | Unseen Payload Tokens | Same Problem in Stage 1 (`% tok`) | Truly New Problems (`rows` / `% tok`) |
|---|---:|---:|---:|---:|---:|---:|
| **`compcode_think_extreme_30k`** | 18,792 | `420.04M` | `0` (`0.0%`) | **`420.04M`** | **49.79%** (`9,370` rows) | `9,422` (`50.21%`) |
| **`compcode_think_hard_14k`** | 34,941 | `420.01M` | `29,662` (**84.8%**) | `63.66M` | **92.09%** (`32,082` rows) | `2,859` (`7.91%`) |
| `compcode_think_deep_8k` | 34,955 | `240.01M` | `34,535` (**98.7%**) | `3.06M` | **100.00%** | `0` (`0.0%`) |
| `compcode_think_med_4k` | 35,654 | `135.01M` | `35,494` (**99.5%**) | `0.64M` | **100.00%** | `0` (`0.0%`) |
| `compcode_think_crisp_2k` | 58,818 | `75.00M` | `51,170` (**88.6%**) | `8.54M` | **100.00%** | `0` (`0.0%`) |
| `compcode_nothink_stdio` | 75,066 | `70.44M` | `72,800` (**95.1%**) | `3.46M` | **100.00%** | `0` (`0.0%`) |
| `compcode_nothink_fn` | 79,984 | `41.37M` | `79,849` (**99.7%**) | `0.11M` | **100.00%** | `0` (`0.0%`) |
| `compcode_debug_and_trace` | 6,971 | `4.00M` | `6,971` (**100.0%**) | `0.00M` | **100.00%** | `0` (`0.0%`) |
| `onpolicy_verified_rlvr_sdpo` | 1,493 | `2.31M` | `1,065` (**77.0%**) | `0.53M` | **100.00%** | `0` (`0.0%`) |
| Non-code anchors (`math/en/zh/tool/id`) | 89,992 | `56.00M` | `43,003` (`58.1%`) | `23.49M` | `63.1%` | `24,719` (`36.9%`) |
| **ALL NON-`extreme_30k` COMBINED** | **417,874** | **`1,044.16M`** | **`354,549` (`90.09%`)** | **`103.49M` (`9.91%`)** | **94.84%** | `27,578` (`5.16%`) |
| **STAGE 2 GRAND TOTAL** | **436,666** | **`1,464.20M`** | **`354,549` (`64.24%`)** | **`523.53M` (`35.76%`)** | **`81.91%`** (`399,666` rows) | **`37,000` (`18.09%`)** *(only `12,281` compcode!)* |

**What Stage 2 actually trained on:** `90.1%` of every lane outside `extreme_30k` was **byte-for-byte replay of Stage 1**, while **`80.2%` of all unseen tokens came from `extreme_30k`** — the exact lane where `29.0%` of executable solutions fail tests, `44.3%` of CF ratings are Grandmaster `2500+`, `51.7%` have `≥ 10` restarts, and `88.5%` are stdio!

---

## 6. Hygiene Leaks & Builder Selection Bugs (`sft_ssp_v6.rs`)

### 6.1 Hygiene Leaks in `hard_14k` + `extreme_30k` ([hygiene_and_unmatched_samples.json](./hygiene_and_unmatched_samples.json))

| Hygiene Issue | `hard_14k` (`34,941` rows) | `extreme_30k` (`18,792` rows) | Total | Impact |
|---|---:|---:|---:|---|
| **Interactive CF problems** (`"problem is interactive"`, `flush=True` queries) | 59 | **230** (`1.22%`) | **289** | Un-evaluatable in stdio LCB/WASI; teaches invalid I/O protocol |
| **Non-stdlib imports** (`numpy`: 50, `qiskit`: 28, `scipy`: 8, `pandas`: 3, `torch`: 1) | 30 | **60** (`0.32%`) | **90** | Crashes with `ModuleNotFoundError` in standard Python / WASI (`from qiskit import QuantumCircuit`, `import numpy as np` for FFT!) |

### 6.2 Four Structural Selection Bugs Found in [sft_ssp_v6.rs](../../../scripts/data_builder/compcode_builder/examples/sft_ssp_v6.rs)

1. **`quality_tier = 0` for ALL sources:** Execution-verified `rstar_coder`, `synthetic2:prime_rl_code` (`100%` WASI pass), and `onpolicy_verified` got **zero** priority over unverified `ud_think:rStar-Coder` (`497.7M` tok) and `r1_0528:OpenCodeReasoning` (`320.6M` tok, `64.0%` pass in `extreme_30k`).
2. **Asymmetric hesitation filtering killed `rStar-Coder`:** `hesit_gt_cap` dropped **`358,417`** verified `rStar-Coder` rows (`rstar_coder` finished at `0.05%` of Stage 2!), while UltraData's repackaged `ud_think:rStar-Coder` sailed through for **`497.7M` tokens** (`34.0%` of Stage 2).
3. **`ocr2_pass1` (`open_code_reasoning_2_python`) yielded `0.0%` tokens** because its raw Parquet has redacted `-` questions ([sft_ssp_v6.rs:3062](../../../scripts/data_builder/compcode_builder/examples/sft_ssp_v6.rs#L3062)), so OCR-2 only entered indirectly via UltraData (`ud_think:OpenCodeReasoning-2` — which scored **`84.6%` WASI pass even in `extreme_30k`**, `+20.6 pp` above `r1_0528:OpenCodeReasoning`!).
4. **No external difficulty metadata, no sibling bloat guard, no non-stdlib / interactive filter:** Length alone routed easy problems into `hard_14k`/`extreme_30k` and let `CF 2500–3500` dominate `extreme_30k`.

---

## 7. Causal Link to Stage 2 & `32K` RLVR Benchmark Results

| Audit Defect | Observed Downstream Failure |
|---|---|
| `57.4%` (`840M` tok) in `hard_14k + extreme_30k`, with `72–85%` having `≥ 5` restarts (`51.7%` `≥ 10`) | Stage 2 `no_code` jumped `+92` on `5090 32K` (`438 → 530`) and `+33` on `5090 16K` (`585 → 618`); `P0 s08` + `P1 s08` greedy `32K` had `273` responses `>16K` with `0` passes (`136/137` P0 caps repeating) |
| `29.0%` of executable `extreme_30k` solutions wrong/TLE (`36.0%` in `r1_0528:OpenCodeReasoning`) + `44.3%` CF `2500+` | Training on `~80M+` wrong/unlearnable ultra-long traces gave zero Medium/Hard gain on `5090` (`16K M+H`: `16 → 10`; `32K M+H`: `15 → 12`) |
| `fn`-call collapsed to `18.2%` (`hard_14k`) & `11.55%` (`extreme_30k`), plus `90.1%` non-extreme exact Stage 1 replay | Stage 2 refreshed almost no new LeetCode/Medium problem-solving strategies while shifting style toward verbose stdio monologues |

---

## 8. Data-Backed Specification for Controlled `256M`-Token Stage 2 v2 Pilot (On Hold Pending Authorization)

Do **not** launch a full `1.46B` rebuild. Once current remote 5090 `32K` evaluations finish and the user authorizes a controlled experiment, build a **`256M`-token native-`32K` Stage 2 v2 pilot** initialized from **`Stage 1 final` (`51ff8ad4...`)** alongside an equal-token (`256M`) control sampled from the original Stage 2 mixture:

### 8.1 Mandatory Hard Filters (New `sft_ssp_v7` Builder Gates)

| Gate | Stage 2 (`v6`, broken) | Stage 2 v2 (`v7`, required) |
|---|---|---|
| **Difficulty Targeting (Independent of Length!)** | Length-only (`>8.5K` = "hard") | Join all 6 external oracles: **target `CF 1400–2200` / LeetCode Medium+Hard / TACO Med+MedHard+Hard**. Hard-cap `CF 2500+` at `≤ 5%` and **ban Easy (`CF ≤ 1300`) from `> 4.5K` lanes** |
| **Execution Verification Priority** | `quality_tier = 0` for all; unverified OCR-1 = `53%` of `extreme_30k` | **Tier 0 (Verified):** WASI-verified `rlvr_v4`-matched passing traces, `synthetic2:prime_rl_code` (`100%`), `rstar:seed_passed` (`100%`), `ud_think:OpenCodeReasoning-2` (`85%`), verified `onpolicy`. **Ban unverified `r1_0528:OpenCodeReasoning` & `ud_think:OpenCodeReasoning` `> 8.5K` unless WASI-verified passing!** |
| **Drop Bloat Aggregators from Long Lanes** | `ud_think:rStar-Coder` (`332M`) + `r1_0528:opc-sft-stage2` (`60M`) | **Hard-ban `r1_0528:opc-sft-stage2` from `> 4.5K`**, and **ban unmatched `ud_think:rStar-Coder` from `> 8.5K`** (recover direct verified `rstar_coder` `seed_sft` by calibrating hesitation cap!) |
| **Restart & Repetition Caps** | Narrow 14-phrase `pivot_ac` (`≤16`), `word_u5` only `>8.5K` | Expanded full-regex restart counter: **`≤ 4` restarts (`≤ 4.5K`), `≤ 6` (`4.5–8.5K`), `≤ 8` (`8.5–14.5K`), `≤ 10` (`> 14.5K`)**; apply normalized `u5_tail ≥ 0.85` across **ALL** thinking lanes |
| **Cross-Solution Bloat Cap** | None (`48.3%` of `extreme_30k` had shorter sibling) | **Hard-drop any trace `> 1.5×` its shortest verified sibling**; **ban `> 8.5K` traces whenever a verified `≤ 4.5K` sibling exists** for the same `problem_hash` |
| **Hygiene & Interface** | AST syntax only (`90` non-stdlib, `289` interactive, `11.5% fn`) | **Hard-drop non-stdlib imports** (`numpy/scipy/qiskit/pandas/torch/sympy`) and **interactive problems**; enforce **`≥ 35% fn`-call (LeetCode)** in `deep_8k` and **`≥ 25% fn`** in `hard_14k` |
| **Novelty vs Replay** | `90.1%` exact Stage 1 replay outside `extreme_30k` | Cap exact Stage 1 payload replay at **`≤ 30%`** (anchor retention only) and require **`≥ 70%` genuinely unseen verified traces / new Medium-Hard problems** |

### 8.2 Proposed `256M`-Token Pilot Mixture (Retaining Native `32K` Support)

| Component | Share | Tokens | Key Selection Rules |
|---|---:|---:|---|
| Verified concise reasoning (`≤ 4.5K`) | 25% | `64.0M` | `35–40%` Med/Hard concise expert solutions (teaching fast convergence!), `≤ 4` restarts, `≥ 40% fn` |
| Verified deep reasoning (`4.5–8.5K`) | 25% | `64.0M` | `CF 1500–2100` / LC Med+Hard / verified OCR-2 & TACO, `≤ 6` restarts, `≥ 35% fn` |
| Verified long reasoning (`8.5–14.5K`) | 20% | `51.2M` | Strictly Med-Hard/Hard (`CF 1700–2300`), WASI-verified or OCR-2/synthetic2, `≤ 8` restarts, `≤ 1.5×` sibling cap |
| Verified extreme reasoning (`14.5–26K`) | 10% | `25.6M` | **100% WASI-verified or OCR-2 `pass_rate=1.0` only**, `CF 1900–2400`, `≤ 10` restarts, zero `CF 2500+` unverified monologues |
| Direct competitive programming (`nothink`) | 10% | `25.6M` | `50% fn` / `50% stdio`, crisp retention (`37/175` floor) |
| Debugging, self-correction & on-policy RLVR | 5% | `12.8M` | Verified passing traces from Stage 1/2 `P0`/`P1` + `commitpackft` debug |
| General capability retention (`math/en/zh/tool/id`) | 5% | `12.8M` | Lean anchors (`≤ 2.5K` think) |
| **Total** | **100%** | **`256.0M`** | **Equal-token control from original Stage 2 clean mix (`256M`, identical init & LR)** |

### 8.3 Promotion Gate for Stage 2 v2 Pilot (Remote RTX 5090, `seed=42` + `seed=43`)
1. Preserves `Stage 1 final` `16K` `pass@5` and `nothink@4K` (`≥ 35/175`).
2. Improves `Medium + Hard` coverage on `16K` and `32K` without `no_code` inflation (`no_code ≤ Stage 1 final`).
3. Demonstrates verified, reproducible `> 16K` passing traces without looping across both seeds.
4. Beats the equal-token (`256M`) original-Stage-2 control on both `pass@1` and `pass@5`.
