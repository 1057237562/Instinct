# `pretrain_v3_cpt_v6_fast_1500m_clean` Dataset Card (2026-12-26)

- **Purpose:** Instinct V3 1B Dense pure-algorithmic Python + Math + Clean English CPT (`1.50B` tokens, initialized directly from `CPT v4 Final` [`59.76% HE / 66.93% MBPP`]) targeting **`HumanEval >= 60.0%` + `MBPP Base >= 70.0%`** with healthy `WikiText-2 <= 12.5` and `GSM8K >= 46%`.
- **Exact Scale:** **`1,500,000,000` tokens** across **`1,860,715`** globally 96-bucket shuffled documents (`seed = 20261229`).
- **Parquet:** `dataset/pretrain_v3_cpt_v6_fast_1500m_clean.parquet` (`1,802.0 MiB`, Zstd, 6 chunk-aligned row groups, full-row verified `1,860,715 / 1,860,715`, `value_mismatches = 0`).
- **XZ Shards:** `dataset/cpt_v3_v6_fast_1500m_clean_xz/` (`3` shards × `500M` tok, `1.389 GB`, `0.926 B/tok`, `2.16×`).
- **JSONL SHA-256:** `b7c84e7e74e4153e131fb9cccff2c1fab22283310d00e505b23f2223be214055`
- **U16 SHA-256:** `d3c8cabb36747c593bc3fdb40d74b7f2de1c65f1d0a132c4105da57a453c36a7`

## Verified Composition (`0% l2_py`, `0% opc_qa`, `0% l3_cpp`)

| Pillar | Lane | Rows | Tokens | Share |
|---|---|---:|---:|---:|
| **Pure Algorithmic Python (`70.00%`)** | `codeio` (`CodeIO-PyEdu-Reasoning` + `unittest_trace`) | `251,868` | `383.16M` | `25.54%` |
| | `l3_py_clean` (`UltraData-Code L3/py`, 1-line docstrings) | `403,647` | `199.20M` | `13.28%` |
| | `cp_py` (`OpenCodeInstruct` + `X-Coder` + `Nemotron-CP`) | `169,675` | `158.97M` | `10.60%` |
| | `opc_snip` (`OpenCoder synthetic_code_snippet`, `96% #`) | `316,701` | `121.22M` | `8.08%` |
| | `rstar_py` (`microsoft/rStar-Coder` verified Python) | `149,187` | `91.22M` | `6.08%` |
| | `kodcode_v1` (`KodCode/KodCode-V1` verified Python) | `182,313` | `73.61M` | `4.91%` |
| | `opc_algo` (`OpenCoder algorithmic_corpus`) | `109,406` | `22.61M` | `1.51%` |
| **Clean Math (`15.00%`)** | `ud_math_l3` (`openbmb/UltraData-Math L3`) | `93,434` | `115.00M` | `7.67%` |
| | `finemath4` (`HuggingFaceTB/finemath 4+`) | `77,347` | `110.00M` | `7.33%` |
| **Clean English (`15.00%`)** | `en_prose` (`100%` `4K–16K` natural English prose) | `20,665` | `150.00M` | `10.00%` |
| | `ufw_l3_ms` (`Ultra-FineWeb-L3 multi_style`) | `45,018` | `30.00M` | `2.00%` |
| | `ufw_l3_qa` (`Ultra-FineWeb-L3 qa`) | `23,300` | `25.00M` | `1.67%` |
| | `en_wiki_cosmo` (`Wikipedia` + `Cosmopedia`) | `18,154` | `20.00M` | `1.33%` |
| **Long Context (`4K–16K`)** | `bucket:4k_16k` | `22,445` | `160.26M` | `10.68%` |

## Strict Row-by-Row Audit (`cpt_v6_build audit v6fast`)
- **`flags = 0`** across all `1,860,715` rows (`31.4s`):
  - `0` holdout overlaps (`18,814/18,814` controls verified across HE+, MBPP+, LCBv6, GSM8K, MMLU, CRUXEval, IFEval, RLVR-val)
  - `0` exact/near prior overlaps across `S1 + S2 + CPT v3 + CPT v4 + CPT v5 + CPT v5b (old & fixed)` (`61.08M` exact `fp128` + `7.77M` MinHash sketches) and SFT/RLVR history (`818k` prompts + `892k` code hashes)
  - `0` CJK rows (`43,925` stripped), `0` 3rd-party framework imports (`28,373` stripped), `0` defensive `raise ValueError/TypeError` (`12,389` stripped), `0` AST syntax failures (`28,166` stripped), `0` test-first `assert`-before-`def`, `0` markdown fences in Python
  - Inline `#` step comments preserved in **`977,216 / 1,330,929` (`73.4%`)** of Python rows; Google-style docstrings down to `2.46%` (`1,082,525` docstrings compressed to 1-line summaries).
