# Stage 2 (`32K`) Audit Verification & Separate `sft_ssp_v7` Pilot/Control Repair Report

- **Date:** 2027-01-01
- **Mode:** 100% CPU-only (`0` GPU touch; zero training launched; original `dataset/instinctv3_sft_ssp_v6_32k_clean` and `dataset/instinctv3_sft_ssp_v6_16k` kept completely immutable)
- **Audited Report:** [2027-01-01-ssp-stage2-dataset-audit/REPORT.md](../2027-01-01-ssp-stage2-dataset-audit/REPORT.md)
- **Separate Output Corpus:** `dataset/instinctv3_sft_ssp_v7_32k_pilot/` (`pilot/` + matched `control/`, both compiled to Parquet via Rust `dataset_compiler` and packed to fixed-`32,768` Arrow IPC Stream shards)
- **Zero-Leakage Certificates:**
  - Pilot: [audit_sft_ssp_v7_32k_pilot.json](../2026-12-27-v3-lcb60/audits/audit_sft_ssp_v7_32k_pilot.json) (`PASS_ZERO_LEAKAGE`, `0/0/0/0`)
  - Control: [audit_sft_ssp_v7_32k_control.json](../2026-12-27-v3-lcb60/audits/audit_sft_ssp_v7_32k_control.json) (`PASS_ZERO_LEAKAGE`, `0/0/0` prose)
- **Builder & Verification Code:**
  - [sft_ssp_v7.rs](../../../scripts/data_builder/compcode_builder/examples/sft_ssp_v7.rs) (`cargo test --example sft_ssp_v7`: `5/5` passed)
  - [verify_ssp_v7.py](../../../scripts/data_builder/verify_ssp_v7.py) (AST/stdlib static checks + isolated WASI test execution)
  - [sft_ssp_v6.rs](../../../scripts/data_builder/compcode_builder/examples/sft_ssp_v6.rs) (`--repair-pool` + fixed `RlvrValIndex::from_files()` duplicate-file deduplication)

---

## 1. Audit of Gemini's Report — Confirmed Findings vs Overstatements & Auditor Bugs

Gemini's Stage 2 audit identified genuine quality, difficulty, hygiene, and replay problems in `instinctv3_sft_ssp_v6_32k_clean`, but cross-checking every claim directly against the JSONL shards, raw Parquet schemas, `audit_stage2_ssp.rs`, and `sft_ssp_v6.rs` surfaced five important corrections:

1. **WASI Sampling Truncated Later Sources (`audit_stage2_ssp.rs` lines 1020–1034):**
   - Gemini's auditor sorted `rlvr_v4`-matched candidates by `(source, problem_hash)` and took `i % step == 0` with `step = (vec.len() / 300).max(1)` until `taken < 300`. Integer division caused the loop to hit `300` before reaching the end of the sorted vector, silently cutting off lexicographically later sources (`synthetic2:*`, `ud_think:*`): `compcode_think_med_4k` and `compcode_think_hard_14k` sampled `0` `ud_think` rows, and `compcode_think_deep_8k` sampled `0` `ud_think:OpenCodeReasoning-2` rows.
   - Execution checks also cover only the subset of tasks with unambiguous matching `rlvr_v4` test suites, so source-level pass rates cannot be extrapolated blindly to unmatched sources.
2. **Restart Counter Includes Ordinary Reasoning Phrases (`audit_stage2_ssp.rs` `restart_pivot_ac`):**
   - The 28-phrase matcher counts `"counterexample"`, `"contradiction"`, `"is wrong"`, `"alternative approach"`, `"another approach"`, and `"backtrack"` alongside genuine hesitation pivots. We treat it strictly as a screening threshold (`<= 4 / 6 / 8 / 10` by reasoning-length band), not as literal proof of looping.
3. **`358,417` `hesit_gt_cap` Drops Combined Two Distinct `rStar-Coder` Sources:**
   - Inspecting the raw Parquet schemas under `dataset/v3_sft_sources/rstar_coder/` shows `seed_sft` (`20` files, `591,660` rows) has explicit `verified`, `is_passed`, and `code` columns, whereas `synthetic_sft` (`15` files, `398,183` rows) has **no** `verified` or `is_passed` columns.
   - Rebuilding a strict repair pool (`sft_ssp_v6 --repair-pool`) from only `seed_sft` rows with `is_passed == true`, `verified == true`, and `last_code_block.trim() == code.trim()`, plus `synthetic_2_sft_verified`, yielded **`57,645` unique rows (`296.43M` tokens: `55,133` `rstar:seed_passed` + `2,512` `synthetic2:prime_rl_code`)**.
4. **True Stage 1 Exact Payload Overlap Is Higher (`375,821` Rows, Not `354,549`), and `86.7%` of Fresh Candidates Already Hit the Cross-Stage Cap:**
   - Comparing SHA-256 hashes of the actual `train_jsonl` lines across Stage 1 (`1,246,616` rows, `1,190,191` unique SHA-256) and Stage 2 clean (`436,666` rows) finds **`375,821` exact repeated rows (`942.67M / 1,464.20M` tokens = `64.38%`)**. Gemini's `354,549` missed all `21,272` `identity_instinct` rows (`2.00M` tok) because `sft_ssp_v6.rs` line 3328 (`if !it.is_anchor`) omitted anchors from `used_payload_hashes.txt`.
   - Indexing the `57,645` newly screened repair-pool candidates against Stage 1 showed **`49,976` (`86.70%`) already have `>= 6` Stage 1 rows** for the same `problem_hash`. Rather than relaxing the 6-example cross-stage cap or padding with repeats, `sft_ssp_v7` keeps the cap (`prior + pilot <= 6`) and sizes the pilot strictly from eligible supply.
5. **Exact-Match WASI Verification Found Failures in Short and Direct Lanes Too (Especially `fn`-Call Answers):**
   - Executing **100%** of static-clean, exact-key `rlvr_v4`-matched candidates across Stage 2 clean (`3,996` gate-passing rows; `4,199` cached verdicts total including `203` superseded `orig2` keys never eligible under `orig3/orig4`) and the fresh pool (`431` rows):
     - `compcode_nothink_fn`: `200/489` passed (`40.9%`, `289` failed)
     - `compcode_nothink_stdio`: `329/789` passed (`41.7%`, `434` failed, `26` timeout)
     - `compcode_think_crisp_2k` (`fn=True`): `672/944` passed (`71.2%`, `272` failed); (`fn=False`): `351/354` (`99.2%`)
     - `compcode_think_med_4k` (`fn=True`): `55/92` passed (`59.8%`, `37` failed); (`fn=False`): `40/46` (`87.0%`)
     - `compcode_think_extreme_30k` (`fn=True`): `9/18` (`50.0%`); (`fn=False`): `121/160` (`75.6%`)
     - `onpolicy_verified_rlvr_sdpo`: `1,105/1,108` passed (`99.7%`: `646/646` `fn`, `459/462` `stdio`, `3` timeout)
     - Fresh pool (`rstar:seed_passed` + `synthetic2`): `419/431` passed (`97.2%`), with `9` `hard_14k` timeouts (`rstar:seed_passed`) and `3` failures (`2` `synthetic2` in `crisp_2k`, `1` `rstar:seed_passed` in `med_4k`).
   - Every candidate that failed or timed out in WASI is unconditionally excluded from `pilot`, and locally WASI-verified passes (`wasi`) are tracked separately in provenance from source-attested rows (`source_pass`, `source_reward`).
6. **Additional Decontamination Bug Caught & Fixed During Verification (`RlvrValIndex::from_files()`):**
   - Independent validation-overlap verification caught that `sft_ssp_v6.rs`'s `RlvrValIndex::from_files()` counted 13-gram document frequency (`df`) across input files without deduplicating identical problems. Passing both `dataset/instinctv3_rlvr_v3/code_val_verified.jsonl` and `dataset/instinctv3_rlvr_v4/code_val_verified.jsonl` (byte-identical `103`-row files) set `df = 2` on every shared validation problem and dropped all of their 13-grams (`if c == 1`), leaking `28` verbatim active `rlvr_v4` validation tasks into the first `pool` build.
   - **Fix applied in two layers:** (1) `sft_ssp_v6.rs` `RlvrValIndex::from_files()` now deduplicates core problem hashes (`seen_cores`) before incrementing `df`; (2) `sft_ssp_v7.rs` `index()` enforces a built-in deduplicated `ValGuard` over `dataset/instinctv3_rlvr_v4/code_val_verified.jsonl` (`103` tasks) and `dataset/ssp_repair_sources/clean.jsonl` (`78` tasks), covered by unit test `val_guard_dedups_duplicate_files`.

---

## 2. Separate Stage 2 v7 Pilot vs Matched Control (`5.0M`-Token Controlled Pair)

Both arms live under `dataset/instinctv3_sft_ssp_v7_32k_pilot/` (`seed = 20270101`, `budget = 5,000,000` builder tokens). Sizing at `5.0M` preserves every hard constraint (strict single-13-gram `ValGuard`, `<= 6` cross-stage cap, `<= 30%` Stage 1 exact replay, `<= 1.5x` sibling cap, and `100%` WASI-verified `direct` / `extreme` / `onpolicy` buckets) without padding or duplicating rows.

| Metric | Stage 2 v7 **Pilot** (`pilot/`) | Matched **Control** (`control/`) | Original Stage 2 Clean (`v6_32k_clean`, immutable) |
|---|---:|---:|---:|
| Rows (`unique SHA-256`) | **2,340** (`2,340`, `0` dups) | 1,521 (`1,429`, `92` dups) | 436,666 |
| Unique problems | **2,069** | 1,429 | 346,143 |
| Builder raw tokens | **5,009,426** | 5,009,826 (`+0.008%`) | 1,464,199,208 |
| Native packed `32,768` blocks | **159** (`95.53%` fill, `0` discarded) | **158** (`96.40%` fill, `0` discarded) | 45,963 (`0` discarded) |
| Packed **valid** tokens | **4,977,448** (`4.98M`) | **4,991,011** (`4.99M`) | 1,458,741,566 |
| Packed **supervised** tokens (`ratio`) | **3,942,827** (`79.21%`) | **4,469,779** (`89.56%`) | 1,307,752,103 (`89.65%`) |
| Exact Stage 1 SHA-256 replay | **27.10%** (`1,357,486` tok) | 65.03% (`3,257,922` tok) | 64.38% (`942.67M` tok; `375,821` rows) |
| Max cross-stage code rows/problem | **6** (`0` violations) | 6 | 6 |
| Externally rated Med / Med-Hard / Hard | **60.26%** (`3,018,903` tok) | 12.28% (`615,001` tok) | — |
| `fn`-call tokens | **26.51%** (`1,327,811` tok) | 27.62% (`1,383,669` tok) | 28.19% |
| Evidence: locally WASI-verified (`wasi`) | **65.84%** (`1,672` rows · `3.30M` tok) | `7` rows tested pass (`3` tested fail) | unverified mix |
| Evidence: `source_pass` (`rstar:seed_passed`) | **24.76%** (`177` rows · `1.24M` tok) | — | `0.05%` |
| Evidence: `source_reward` (`synthetic2`) | **4.41%** (`83` rows · `0.22M` tok) | — | `0.37%` |
| Evidence: general retention (`retention`) | **4.99%** (`408` rows · `0.25M` tok) | 3.94% (`196.5K` tok) | 3.82% |
| Min `u5_tail` (thinking lanes) | **0.8500** (`0` rows `< 0.85`) | 0.4990 (`185` rows `< 0.85`) | — |
| Max restart markers (`short/deep/long/ext`) | **4 / 6 / 8 / 10** (`0` over cap) | 9 / 38 / 21 / 28 (`126` over cap) | up to 78 |
| Tested WASI fail/timeout rows | **0** | 3 | — |
| Non-stdlib / relative-import / interactive | **0 / 0 / 0** | 26 / 3 / 1 | 90+ non-stdlib, 289+ interactive |
| `CF >= 2500` or `very_hard` / `long_easy` | **0 / 0** | 12 / 12 | 2,867+ CF 2500+ in `extreme` |
| `>8.5K` not Med–Hard / `long_opc` / `long_unmatched` | **0 / 0 / 0** | 156 / 45 / 86 | 392.3M tok unmatched aggregators |
| LCBv6 (`1,055` tasks) cert (`exact/pref/prose`) | **0 / 0 / 0** (`PASS_ZERO_LEAKAGE`) | **0 / 0 / 0** (`PASS_ZERO_LEAKAGE`) | **0 / 0 / 0** (`PASS_ZERO_LEAKAGE`) |
| `holdouts_v3_sft` (`18,299`) exact/prefix hits | **0 / 0** | **0 / 0** | 0 |
| Active `rlvr_v4/code_val_verified` (`103`) hits | **0** exact / **0** prefix / **0** 13-gram | **0** exact / **0** prefix / **0** 13-gram | 0 |
| Clean `ssp_repair_sources/clean.jsonl` (`78`) hits | **0** exact / **0** prefix / **0** 13-gram | **0** exact / **0** prefix / **0** 13-gram | 0 |

### Pilot Bucket Breakdown (`dataset/instinctv3_sft_ssp_v7_32k_pilot/pilot/build.report.json`)

| Bucket | Share Target | Selected Tokens (`Rows` / `Probs`) | `fn` Share | Locally WASI (`wasi`) | `source_pass` | `source_reward` | `retention` | Stage 1 Replay |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `extreme` (`>14.5K`) | 10% | `504,941` (`24` / `23`) | 29.4% | **100.0%** | 0% | 0% | 0% | 0.0% |
| `long` (`8.5–14.5K`) | 20% | `1,000,260` (`84` / `84`) | 10.7% | 62.3% | 33.2% | 4.5% | 0% | 8.4% |
| `deep` (`4.5–8.5K`) | 25% | `1,252,338` (`170` / `167`) | 9.3% | 35.5% | 61.7% | 2.8% | 0% | 20.7% |
| `short` (`1–4.5K`) | 25% | `1,250,719` (`973` / `806`) | 55.0% | 78.0% | 10.8% | 11.2% | 0% | 37.0% |
| `direct` (`nothink`) | 10% | `500,700` (`456` / `377`) | 20.4% | **100.0%** | 0% | 0% | 0% | 81.6% |
| `onpolicy` (`RLVR/SDPO`) | 5% | `250,418` (`225` / `225`) | 66.6% | **100.0%** | 0% | 0% | 0% | 55.3% |
| `anchor` (math/en/zh/tool/id) | 5% | `250,050` (`408` / `408`) | 0.0% | 0% | 0% | 0% | **100.0%** | 2.0% |
| **Total** | **100%** | **`5,009,426` (`2,340` / `2,069`)** | **26.5%** | **65.8%** | **24.8%** | **4.4%** | **5.0%** | **27.1%** |

> **Accounting note for future controlled training runs:** At equal packed `32,768` valid tokens (`4.98M` vs `4.99M`, `159` vs `158` blocks), `pilot` has `3.94M` supervised tokens (`79.21%`) vs `control`'s `4.47M` (`89.56%`) because `pilot` has shorter, cleaner CoTs (`2,141` avg tok/row vs `3,294` in `control`), increasing prompt-token share. Compare arms at matched `32K` steps/blocks and record both valid and supervised tokens.

---

## 3. Cryptographic Integrity & Original Corpus Immutability

- **Original Stage 2 clean (`dataset/instinctv3_sft_ssp_v6_32k_clean`, verified unchanged):**
  - `build.report.json`: `408ca854ad605e4ea604587138738e42b4158f108455c6b7c449978ef0db2ffe`
  - `native_packed_32k/manifest.json`: `71fdbab3e9cbe6d02f05553593359cbb51b0a343e0fd21585bbf46a5a800e219`
- **Stage 2 v7 Pilot (`dataset/instinctv3_sft_ssp_v7_32k_pilot/pilot`):**
  - `build.report.json`: `e3fa26c76c6843b3de9111c3d03816c703397363ee1046ef829e5530b7843671`
  - `native_packed_32k/manifest.json`: `77615fcaad59553652d152b7a91b83031495ce63595823bf49c18d1e1affc0fe`
- **Stage 2 v7 Control (`dataset/instinctv3_sft_ssp_v7_32k_pilot/control`):**
  - `build.report.json`: `94096720c801523ac2b3d54ddb3d953eb486e4c6c317402742ef0e2bf7bbfc45`
  - `native_packed_32k/manifest.json`: `4a6a9b2dc54dfcdff7eaac692240be2018c899d4a193394d6eb64bfa7b6e5cff`

---

## 4. Reproducible Commands (Run From Repository Root)

```powershell
# 1. Build & unit-test Rust builders
Push-Location scripts/data_builder/compcode_builder
cargo test --example sft_ssp_v7
cargo build --release --example sft_ssp_v6 --example sft_ssp_v7
Pop-Location

# 2. Screen source-attested candidate pool (rStar-Coder seed_sft verified+code-matched + SYNTHETIC-2)
.\scripts\data_builder\compcode_builder\target\release\examples\sft_ssp_v6.exe `
  --stage 32k --repair-pool --out-dir tmp/ssp_v7_0101/pool `
  --extra-val-files dataset/instinctv3_rlvr_v4/code_val_verified.jsonl,dataset/ssp_repair_sources/clean.jsonl

# 3. Index both immutable Stage 2 clean and the fresh pool with Stage 1 overlap + ValGuard
.\scripts\data_builder\compcode_builder\target\release\examples\sft_ssp_v7.exe --threads 20 `
  index --source dataset/instinctv3_sft_ssp_v6_32k_clean --out tmp/ssp_v7_0101/orig4
.\scripts\data_builder\compcode_builder\target\release\examples\sft_ssp_v7.exe --threads 20 `
  index --source tmp/ssp_v7_0101/pool --out tmp/ssp_v7_0101/fresh4

# 4. Run static AST/stdlib checks + isolated WASI verification on all exact-match candidates
python scripts/data_builder/verify_ssp_v7.py tmp/ssp_v7_0101/orig4 --workers 16 --limit 10000
python scripts/data_builder/verify_ssp_v7.py tmp/ssp_v7_0101/fresh4 --workers 16 --limit 10000

# 5. Select separate pilot and equal-token original-mixture control
.\scripts\data_builder\compcode_builder\target\release\examples\sft_ssp_v7.exe --threads 20 `
  build --original tmp/ssp_v7_0101/orig4 --fresh tmp/ssp_v7_0101/fresh4 `
  --output dataset/instinctv3_sft_ssp_v7_32k_pilot --budget 5000000 --seed 20270101

# 6. Compile Parquet via Rust dataset_compiler & pack native fixed-32K Arrow shards (both arms)
foreach ($arm in @("pilot", "control")) {
  python scripts/data_builder/pack_v3_sft_16k.py `
    --input-jsonl "dataset/instinctv3_sft_ssp_v7_32k_pilot/$arm/train_jsonl" `
    --parquet-dir "dataset/instinctv3_sft_ssp_v7_32k_pilot/$arm/parquet" `
    --out-dir "dataset/instinctv3_sft_ssp_v7_32k_pilot/$arm/native_packed_32k" `
    --tokenizer model_v3 --max-length 32768 --max-docs-per-block 48 `
    --num-export-shards 4 --compiler-threads 16 --num-proc 8
  python scripts/data_builder/certify_sft_lcbv6.py `
    --sft-dir "dataset/instinctv3_sft_ssp_v7_32k_pilot/$arm" `
    --packed-dir "dataset/instinctv3_sft_ssp_v7_32k_pilot/$arm/native_packed_32k" `
    --out-json "docs/reports/2026-12-27-v3-lcb60/audits/audit_sft_ssp_v7_32k_$arm.json" --workers 16
}
```
