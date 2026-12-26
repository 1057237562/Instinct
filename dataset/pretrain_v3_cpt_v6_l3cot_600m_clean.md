# `pretrain_v3_cpt_v6_l3cot_600m_clean` Dataset Card (2026-12-26)

- **Purpose:** Instinct V3 1B Dense distribution-matched **Uncompressed-ArgsCoT** CPT (`600M` tokens, `4.6h` RTX 5090, initialized from `CPT v4 Final` [`59.76% HE / 66.93% MBPP`]) designed to preserve `CPT v4` & `CPT v5 m12`'s implicit `Args:/Returns:` Chain-of-Thought specification parser while removing `100%` of `l2_py`, CJK, 3rd-party imports, defensive `raise ValueError/TypeError`, and test-first `assert`-before-`def`.
- **Exact Scale:** **`600,000,000` tokens** across **`370,391`** globally shuffled documents (`seed = 20261230`).
- **Parquet:** `dataset/pretrain_v3_cpt_v6_l3cot_600m_clean.parquet` (`699.9 MiB`, Zstd, 3 aligned row groups, full-row verified `370,391 / 370,391`, `value_mismatches = 0`).
- **JSONL SHA-256:** `44bbc34eff7522eb794a57c69d63c8c88489811fdc62ec34d38af23379791042`
- **U16 SHA-256:** `e28a543e9e41fde92e696f02ea3a3dbbed65c343ed5529f3c208962992160057`

## Verified Composition (`70%` Long-CoT Code + `15%` Math + `15%` Clean English)
- **`l3_py` (`300.0M`, `50.0%`):** Uncompressed `UltraData-Code L3/py` (`Args:/Returns:` intact, `0%` defensive `raise`)
- **`cp_py` (`48.0M`, `8.0%`):** Algorithmic competitive Python
- **`l3_cpp` (`36.0M`, `6.0%`):** Long `UltraData-Code L3/cpp` (matches `v4` `lesson_cpp`)
- **`codeio` (`36.0M`, `6.0%`):** Execution-trace Python (`Args:/Returns:` intact)
- **`ud_math_l3` (`54.0M`, `9.0%`) + `finemath4` (`36.0M`, `6.0%`):** Clean Math (`15.0%`)
- **`en_prose` (`45.0M`, `7.5%`, `100%` `4K–16K`) + `ufw_l3_ms` (`21.0M`) + `ufw_l3_qa` (`15.0M`) + `en_wiki_cosmo` (`9.0M`):** Clean English (`15.0%`)
- **Long Context (`4K–16K`):** **`102.58M` tokens (`17.10%`)**
- **Style & Quality Audit (`flags = 0`):** `avg_py_tok = 1,624`, `py_args_cot = 79.4%`, `py_inline_comment = 98.0%`, `0` holdouts (`18,814/18,814`), `0` prior (`S1+S2+v3+v4`), `0` `l2_py`, `0` CJK, `0` 3rd-party imports, `0` defensive `raise ValueError/TypeError`, `0` test-first `assert`.
