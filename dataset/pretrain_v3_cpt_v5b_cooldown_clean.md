# Instinct V3 1B CPT v5b · Clean 1.5B Cooldown (`60/20/20`, Zero Fences / Zero Test-First)

Use `dataset/cpt_v3_v5b_cooldown_clean_xz` as the cuBLAS pretraining data path (`3` shards, `1.684 GB` compressed). The equivalent aligned Parquet archive is `dataset/pretrain_v3_cpt_v5b_cooldown_clean.parquet` (`1,615.8 MiB`, `6` aligned row groups).

## Why this cooldown refinement

Mid-run evaluation of CPT v5 (`2e-5` sqrt schedule) showed strong English and MBPP recovery by `m12` (`step 21,000`, `344M` tok: `MBPP 70.11%`, `MBPP+ 56.35%`, `MMLU 28.83%`, `BoolQ 65.60%`, `WikiText-2 11.95 / 11.63`), followed by degradation at `m20` (`step 36,000`) from two verified causes:
1. Excessively hot `2e-5` sqrt LR driving `13.45%` L2 drift in `embed`/`lm_head`.
2. `test-first` (`assert`-before-`def`) ordering in `l3_py` + fenced `### Problem/### Solution` `cp_py` causing `10` new MBPP `assert`-loop `NameError` failures.

CPT v5b starts from the mode-connected **`50/50 soup(v4_final, m12)`** (`HE 53.66%`, `MBPP 68.52%`, `MBPP+ 56.35%`, `GSM8K 46.33%`, `MMLU 28.09%`, `ARC-C 33.87%`, `BoolQ 61.28%`, `WikiText-2 12.68 / 12.41`) and runs a gentle **`6e-6 -> 3e-7` cosine cooldown** over `1.5B` strictly unseen, format-clean tokens.

## Contents (`1,500,000,000` Exact Tokens, `880,182` Rows, Seed `20261226`)

| Pillar | Share | Tokens | `4K–16K` Tokens | Lanes & Hygiene |
|---|---:|---:|---:|---|
| **Code Python** | `55.00%` | `825.00M` | `116.69M` | `l3_py` (`50%` = `750M`) + `l2_py` (`5%` = `75M`); `0%` triple-backtick fences, `0%` `assert`-before-`def` (`148,548` test-first rows dropped), `0%` `cp_py`/`codeio`, 100% AST-verified |
| **Code C++** | `5.00%` | `75.00M` | `40.00M` | `l3_cpp` (`5%` = `75M`); `0%` fences |
| **Math** | `20.00%` | `300.00M` | `70.00M` | `ud_math_l3` (`13%` = `195M`) + `finemath4` (`7%` = `105M`) |
| **General English** | `20.00%` | `300.00M` | `135.00M` | `ufw_l3_ms` (`5%`) + `ufw_l3_qa` (`4%`) + `en_prose` (`9%`, 100% `4K–16K`) + `en_wiki_cosmo` (`2%`); `0%` ZH |
| **Total** | **`100.00%`** | **`1,500,000,000`** | **`361.7M (24.11%)`** | Excludes `59.2M` S1+S2+v3+v4 `fp128`s **AND** `217,630` `m12` seen docs (`350M` tok) |

## Verification
- `cpt_v5_build cooldown 1500000000`: **`880,182` rows, `1,500,000,000` tokens, `0` flags** (`18,814/18,814` holdouts verified, `0` prior hits, `0` `m12` overlap, `0` code fences, `0` `assert`-before-`def`, byte-exact `.u16` parity).
- `cpt_v4_repetition`: `uniq5_below_70pct = 0`, `uniq5_below_50pct = 0`, `think_or_analysis_marker = 0`.
- `dataset_compiler verify --rows 880182`: `source_rows=880182`, `compiled_rows=880182`, `compared=880182`, `value_mismatches=0`.
