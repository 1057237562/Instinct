# Instinct V3 1B CPT v5 · Code-Protected General English Rebalance

Use `dataset/cpt_v3_v5_rebalance_clean_xz` as the cuBLAS pretraining data path (`6` shards, `3.400 GB` compressed). The equivalent aligned Parquet archive is `dataset/pretrain_v3_cpt_v5_rebalance_clean.parquet` (`3,263.3 MiB`, `11` aligned row groups). Choose one representation.

## Why this mix

After Stage 1 + Stage 2 + CPT v3 + CPT v4 UltraCode, five-dimension evaluation on CPT v4 step `192,000` showed strong Python coding (`HumanEval 57.93%`, `MBPP 67.46%`, `MBPP+ 55.82%`) and math (`GSM8K 46.00%`), alongside a sharp general English fluency regression (`LM-WikiText-2` perplexity `14.75–15.64`, `MMLU 26.95%`, `ARC-C 29.18% / 32.51%`, `BoolQ 57.40% / 62.26%`). Because competitive coding benchmarks such as LiveCodeBench v6 depend on accurate long-context English problem comprehension without regressing Python/algorithmic synthesis, CPT v5 introduces a code-protected `60% / 20% / 20%` rebalance (`55%` Python / `5%` C++ / `20%` Math / `20%` General English, `0%` Chinese, `>= 20%` whole documents in `4K–16K`).

## Contents

The `1,865,995` documents contain exactly `3,000,000,000` tokens encoded with `model_v3/tokenizer.json` (SHA-256 `4fa70744...`, including BOS `1` and EOS `2` per document), selected whole and globally shuffled with seed `20261225` via 96-bucket out-of-core shuffle.

| Pillar | Lane | Rows | Tokens | Share | `4K–16K` Tokens | Primary Sources |
|---|---|---:|---:|---:|---:|---|
| **Code + CP (`60.00%`)** | `l3_py` | 606,234 | 1,050,000,516 | 35.00% | 116,055,433 | `openbmb/UltraData-Code:ultradata_l3` (Python, untouched shards + 16K pools) |
| (`55.00%` Py / `5.00%` C++) | `cp_py` | 145,747 | 239,999,784 | 8.00% | 6,047,449 | Nemotron-CP, X-Coder, OpenCodeInstruct (Python, solution-only, no CoT) |
| | `l2_py` | 152,823 | 239,999,800 | 8.00% | 47,685,585 | `openbmb/UltraData-Code:ultradata_l2` (Python) |
| | `codeio` | 74,733 | 119,999,876 | 4.00% | 264,874 | CodeIO-PyEdu-Reasoning (fresh tail) + `UltraData-Code:py_trace_and_unittest` |
| | `l3_cpp` | 54,977 | 149,999,893 | 5.00% | 74,929,506 | `openbmb/UltraData-Code:ultradata_l3` (C++) |
| **Math (`20.00%`)** | `ud_math_l3` | 301,892 | 389,999,966 | 13.00% | 32,699,499 | `openbmb/UltraData-Math:ultradata_math_l3` |
| | `finemath4` | 119,617 | 210,000,283 | 7.00% | 57,080,610 | `HuggingFaceTB/finemath:finemath_4plus` |
| **General English (`20.00%`)** | `ufw_l3_ms` | 210,739 | 149,999,822 | 5.00% | 0 | `openbmb/Ultra-FineWeb-L3:multi_style` |
| (`0%` ZH) | `ufw_l3_qa` | 109,860 | 119,999,980 | 4.00% | 0 | `openbmb/Ultra-FineWeb-L3:qa` (reading comprehension & MCQ) |
| | `en_prose` | 38,294 | 275,000,161 | 9.17% | 274,999,888 | `openbmb/Ultra-FineWeb:ultrafineweb_en` + untouched `FineWeb-Edu` |
| | `en_wiki_cosmo` | 51,079 | 54,999,919 | 1.83% | 0 | English Wikipedia + Cosmopedia v2 (`65M` shifted to `en_prose` for `4K–16K` coverage) |
| **Total** | **11 lanes** | **1,865,995** | **3,000,000,000** | **100.00%** | **609,762,844 (20.33%)** | |

Length distribution:
- `0k–4k`: `1,767,743` rows (`2,390,237,156` tokens, `79.67%`)
- `4k–8k`: `82,250` rows (`433,949,761` tokens, `14.46%`)
- `8k–12k`: `11,588` rows (`113,829,721` tokens, `3.79%`)
- `12k–16k`: `4,414` rows (`61,983,362` tokens, `2.07%`)

## 5-Layer Deduplication & Denoise Audits

1. **D1 Exact `fp128`**: Screened against `59,201,863` unique document fingerprints from Stage 1 + Stage 2 + CPT v3 + CPT v4 UltraCode plus in-corpus exact dedup (`0` prior hits, `1,865,995` unique `text_id`s in final audit).
2. **D2 Normalized text & code-body hashes**: Screened against `5,421,235` normalized-text hashes and `3,461,549` normalized code-body hashes from CPT v3 + CPT v4 plus in-corpus dedup.
3. **D3 Prompt-key `max_exposure=1`**: Screened against `5,275,537` CPT v3/v4 prompt keys and `818,156` SFT/RLVR prompts (`892,076` solution hashes) plus in-corpus cap.
4. **D4 Global 4-band bottom-32 5-gram MinHash LSH (`>= 26/32`)**: Screened against `5,390,518` prior CPT v3/v4 sketches plus global cross-lane in-corpus LSH.
5. **D5 Holdout decontamination**: Verified `18,814 / 18,814` controls (`lcb_v6`, `mmlu_test`, `gsm8k_test`, `mbpp_plus`, `humaneval_plus`, `ifeval`, `cruxeval`, `rlvr_val`) — `0` contaminated rows.
6. **Syntax, repetition, identity & integrity**:
   - Python AST compile verified across all `l3_py`, `l2_py`, and `cp_py` rows (`solution` column parsed directly for `UltraData-Code-L3` multi-orderings).
   - `cpt_v5_build audit`: `1,865,995` rows, `3,000,000,000` tokens, **`0` flags**, exact byte-for-byte `.u16` parity (`ef095361f33c83112671dc69128aa6084fa838aa792863a470779ab13d1357bd`) and `.jsonl` SHA-256 (`5707775cb83f8508c7987c2d289ca7a8bc31224cc948e76c9341a2a5e3050ca3`), plus `1,823` HF tokenizer oracle parity checks.
   - `cpt_v4_repetition`: `uniq5_below_70pct = 0`, `uniq5_below_50pct = 0`, `think_or_analysis_marker = 0`.
   - `filter_anomaly_candidates --profile identity`: `1,823` review rows scanned, `0` identity candidates.
   - `dataset_compiler verify --rows 1865995`: `source_rows=1865995`, `compiled_rows=1865995`, `compared=1865995`, `value_mismatches=0`.
   - `ShardedXZReader` smoke test passed cleanly (`(2, 4096)` batches, valid BOS/EOS segment IDs, cursor `(0, 16384)`).

Compact JSON report: `dataset/pretrain_v3_cpt_v5_rebalance_clean.report.json`.

## Reproduction

```powershell
$env:PYTHONUTF8 = "1"
$env:RAYON_NUM_THREADS = "24"
python -u scripts/data_builder/fetch_cpt_v5_ultradata.py --workers 48
cargo build --release --manifest-path scripts/data_builder/compcode_builder/Cargo.toml --example cpt_v5_build --example cpt_v4_repetition
$exe = "scripts/data_builder/compcode_builder/target/release/examples/cpt_v5_build.exe"
& $exe prior
& $exe ingest l3_py l3_cpp l2_py cp_py codeio ud_math_l3 finemath4 ufw_l3_ms ufw_l3_qa en_prose en_wiki_cosmo
python -u scripts/data_builder/cpt_v4_compile_check.py l3_py l2_py cp_py --work dataset/v3_wsd_50b/cpt_v5/lanes --workers 20
& $exe denoise
& $exe select 3000000000
& $exe assemble
& $exe audit
& scripts/data_builder/compcode_builder/target/release/examples/cpt_v4_repetition.exe `
  dataset/v3_wsd_50b/cpt_v5/pretrain_v3_cpt_v5_rebalance_clean.jsonl `
  dataset/v3_wsd_50b/cpt_v5/repetition.json
python -u scripts/pack_xz_shards.py -i dataset/v3_wsd_50b/cpt_v5/pretrain_v3_cpt_v5_rebalance_clean.u16 -o dataset/cpt_v3_v5_rebalance_clean_xz --threads 12 --xz-level 1 --shard-workers 2 --no-xz-cli
$dc = "dataset_compiler/target/release/dataset_compiler.exe"
& $dc compile -i dataset/v3_wsd_50b/cpt_v5/pretrain_v3_cpt_v5_rebalance_clean.jsonl -o dataset/pretrain_v3_cpt_v5_rebalance_clean.parquet --format pretrain --align-chunk-bytes 1GiB --threads 12 --compression-level 3
& $dc verify dataset/v3_wsd_50b/cpt_v5/pretrain_v3_cpt_v5_rebalance_clean.jsonl dataset/pretrain_v3_cpt_v5_rebalance_clean.parquet --rows 1865995
```
