# `pretrain_v3_cpt_v5b_fixed_clean` (1.50B Tokens — Fixed CPT v5b Cooldown)

Zero-download fixed 1.50B cooldown corpus replacing raw un-compressed `UltraData-Code L3/py` with concise natural `UltraData-Code L2/py` (`35%`) + Google-docstring-compressed / 0%-defensive-`raise` `UltraData-Code L3/py` (`20%`), paired with `--adam_embed_lr_scale 0.25` (`6e-6 -> 3e-7` cosine on trunk, `1.5e-6 -> 7.5e-8` on tied `embed_tokens`/`lm_head`).

## Composition (Exact `1,500,000,000` Tokens, `1,089,415` Rows, Seed `202612262`)

| Pillar / Lane | Rows | Tokens | Share | `4K–16K` Tokens | Hygiene Notes |
|---|---:|---:|---:|---:|---|
| **`code_py`: `l2_py`** | `486,294` | `524,999,968` | `35.00%` | `33.74M` | `99.93%` AST-valid natural Python, `0` Google docstring walls, `0` short `<1400c` `raise`, `0` fences, `0` `test-first` |
| **`code_py`: `l3_py` (compressed)** | `184,495` | `299,999,967` | `20.00%` | `36.88M` | `385,944` bloated Google docstrings compressed to `<=120c` 1-line summaries; `90.4%` inline `#` step comments preserved; `0%` `raise ValueError/TypeError`, `0` fences, `0` `test-first` |
| **`code_cpp`: `l3_cpp`** | `27,284` | `75,000,311` | `5.00%` | `40.00M` | `0` fences |
| **`math`: `ud_math_l3` + `finemath4`** | `186,125` | `299,999,881` | `20.00%` | `70.00M` | `13%` UltraData-Math L3 + `7%` FineMath-4+ |
| **`english`: `ufw_l3_ms` + `ufw_l3_qa` + `en_prose` + `en_wiki_cosmo`** | `205,217` | `299,999,873` | `20.00%` | `135.00M` | `0%` ZH, clean English comprehension + world knowledge |
| **TOTAL** | **`1,089,415`** | **`1,500,000,000`** | **`100.00%`** | **`315.63M` (`21.04%`)** | **`0` audit flags across `18,814` holdouts & `S1+S2+v3+v4+m12`** |

## Verification
- **Rust Audit (`cpt_v5_build cooldown_fixed`):** `rows=1,089,415`, `tokens=1,500,000,000`, `flags=0`, `py_google_doc=0`, `py_test_first=0`, `py_fence=0`, `py_defensive_raise=35,791/670,789 (5.3%, 0% in l3_py)`.
- **Parquet (`dataset_compiler`):** [pretrain_v3_cpt_v5b_fixed_clean.parquet](file:///d:/AI/Instinct/dataset/pretrain_v3_cpt_v5b_fixed_clean.parquet) (`1,870.3 MiB`, `2.98x`, 6 × `1 GiB`-aligned chunks), full-row verified (`1,089,415 / 1,089,415`, `value_mismatches=0`).
