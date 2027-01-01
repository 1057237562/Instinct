# Instinct V3 Fixed Stage 2 (`32K`) Remake & Remote Launch Report (`sft_ssp_v8_32k_fixed`)

**Date:** 2027-01-01  
**Dataset:** `dataset/instinctv3_sft_ssp_v8_32k_fixed` (local `dataset/instinctv3_sft_ssp_v6_32k_clean` preserved untouched)  
**Builder:** [`scripts/data_builder/compcode_builder/examples/sft_ssp_v8.rs`](../../../scripts/data_builder/compcode_builder/examples/sft_ssp_v8.rs) + [`scripts/data_builder/ast_check_batch.py`](../../../scripts/data_builder/ast_check_batch.py) (`--stdlib-only`)  
**Zero-Leakage Certificate:** [`audit_sft_ssp_v8_32k_fixed.json`](../2026-12-27-v3-lcb60/audits/audit_sft_ssp_v8_32k_fixed.json) (**`PASS_ZERO_LEAKAGE`**)

---

## 1. Executive Summary

Following the Stage 2 (`32K`) dataset audit ([`2027-01-01-ssp-stage2-dataset-audit/REPORT.md`](../2027-01-01-ssp-stage2-dataset-audit/REPORT.md)) and our independent verification + `v7` repair audit ([`2027-01-01-ssp-stage2-v7-repair/REPORT.md`](../2027-01-01-ssp-stage2-v7-repair/REPORT.md)), we remade the full-scale Stage 2 (`32K`) SFT corpus as **`instinctv3_sft_ssp_v8_32k_fixed`** from all local raw sources on `D:` plus `7,534` newly harvested SSP `16K`/`32K` WASI-verified RLVR traces and `16,177` `rlvr_v4` WASI-preverified reference solutions.

Key improvements over old Stage 2 (`instinctv3_sft_ssp_v6_32k_clean`):

| Metric | Old `v6_32k_clean` | **Fixed `v8_32k_fixed`** | Delta / Fix |
|---|---:|---:|---|
| **Rows / Unique problems** | `436,666` / `~289K` | **`433,680` / `384,690`** | **`+95K` more unique problems** |
| **Raw tokens (post-WASI prune)** | `1,464.2M` | **`931.35M`** | Sized strictly to clean unseen supply |
| **Brand-new unseen tokens** | `524.2M` (`35.8%`) | **`~748M` (`80.34%`)** | **`+224M` (`+43%`) more unseen tokens** |
| **Exact Stage 1 SHA-256 replay** | `64.2%` (`90.1%` outside `30K`) | **`19.66%`** | **3.3× lower replay** (incl. `7.0%` anchors) |
| **Packed `32K` blocks / valid / sup** | `45,963` / `1,459M` / `1,308M` | **`30,023` / `925.80M` / `782.51M`** | `84.52%` supervised, `0` discarded long |
| **Matched WASI pass rate** | `72.8%` (`41.4%` nothink, `71.0%` 30K) | **`98.32%` pre-prune -> `100.00%` post-prune** | **`19,482 / 19,482`** passed (`332` pruned) |
| **Cross-stage per-problem max** | `>6` on Stage 1 overlaps | **`6` (`0` over cap)** | Enforced pre-BPE across `S1 U S2` |
| **Leakage (LCBv6 / Val / Repair / Holdouts)** | `v6` val index bug on duplicate files | **`0 / 0 / 0 / 0` (`PASS_ZERO_LEAKAGE`)** | Deduplicated `RlvrValIndex` + `18,299` holdouts |
| **Code hygiene (stdlib-only / interactive)** | `90` non-stdlib, `289` interactive | **`0` non-stdlib / `0` interactive / `0` flush** | 24-worker `ast.parse+compile+stdlib` gate |
| **Difficulty & CoT defects** | `CF>=2500`, `Easy >4.5K`, `opc >4.5K`, `<0.70` loops | **`0` violations across all 433,680 rows** | All 6 external oracles joined (`exact full_match`) |

---

## 2. All Stage 2 Defects Fixed in `sft_ssp_v8`

1. **Executable verification & bad-source removal:**
   - Executed isolated WASI (`scripts/wasi_lcb_judge.py`, `16` workers, `timeout_s=3.0`) on **100% of all `19,814` exact-matched `rlvr_v4` rows** (`19,482/19,814 = 98.32%` pre-prune) and pruned all **`332`** failing/timing-out rows (`298` failed, `34` timeout, `3.48M` tok) before packing -> **`100.00%` (`19,482/19,482`)** post-prune WASI pass.
   - Banned unverified `ud_nothink:OpenCodeReasoning` and `ud_nothink:OpenCodeReasoning-2` (empirically only `38–39%` WASI pass in our `orig4` audit) and replaced them with `15,756` 100%-WASI-preverified `rlvr_v4` `ref_solution`s + clean `ud_nothink` sources (`rStar-Coder`, `KodCode`, `AM-Thinking`, `OpenCodeInstruct`) + WASI-verified on-policy `nothink`.
   - Banned unverified `r1_0528:OpenCodeReasoning` & `ud_think:OpenCodeReasoning` in `>14.5K` (the `61` retained `>14.5K` rows are `61/61` WASI-verified).
   - Enforced `is_passed==true && verified==true && code==last_block` on `rStar-Coder seed_sft` (`95.8%` WASI pass) and `code==last_block` + dual `question` & `seed_question` decontamination on `rStar-Coder synthetic_sft`.
2. **Difficulty & length calibration:**
   - Joined all 6 external difficulty oracles (`rlvr_v4` `16,177`, `TACO` `21,429`, `code_contests` `7,983`, `open_r1_codeforces` `7,584`, `APPS` `5,000`, `LeetCodeDataset` `2,641`): banned `CF >= 2500` / `very_hard`, banned `Easy` in `>4.5K`, banned `r1_0528:opc-sft-stage2` in `>4.5K`, banned unmatched `ud_think:rStar-Coder` / `OpenCodeInstruct-Reasoning` / `OCR-1` in `>8.5K`.
   - Hard reasoning cap `rc <= 26,000` (`total <= 32,300`; anchors `<= 2,500`), shrinking `extreme_30k` from `420M (28.7%)` to a crisp `137.9M (14.8%, 100% unseen, 76.7% Tier 0/1 verified)`.
3. **Empirically calibrated anti-loop & anti-spiral CoT gates:**
   - Digit-normalized `u5_tail >= 0.75` across all thinking lanes (strictly eliminates 100% of `<0.70` severe & `0.70–0.75` borderline tail loops while preserving healthy dry-running traces, whose eval median is `0.76–0.81`).
   - Expanded 28-phrase `restart_pivot_ac()` caps scaled by length (`<= 8/12/18/24/30` for `<=2.2K / 4.5K / 8.5K / 14.5K / 26K`, strictly `<2.5` per 1K tokens) + global cross-solution sibling bloat cap (`<= 1.5x` shortest verified sibling, no `>8.5K` when `<=4.5K` exists; `56,304` bloated siblings dropped).
4. **Hygiene, novelty & zero-leakage:**
   - 24-worker `ast_check_batch.py --stdlib-only` (`1,059,929` checked, `37,041` syntax/non-stdlib/relative/dynamic-import rows dropped).
   - Zero interactive / `flush=True` / `stdout.flush(` code.
   - Fixed duplicate-val-file 13-gram bug in `RlvrValIndex::from_files()` (`181` exact + `25,547` unique 13-grams across `rlvr_v4/code_val_verified.jsonl` + `ssp_repair_sources/clean.jsonl`) plus `18,299/18,299` `holdouts_v3_sft.jsonl` self-test.
   - Per-lane replay caps (`<=5–15%` on coding lanes, dedicated retention anchor budgets) eliminated anchor starvation and brought exact Stage 1 replay down to **`19.66%`**.

---

## 3. Final Mixture Breakdown (`sft_ssp_v8_32k_fixed`, Pre-Prune Selection -> Post-Prune Final)

| Lane | Pre-Prune Tok | Share | Unseen % | `fn` % | `q01` % | WASI Pruned |
|---|---:|---:|---:|---:|---:|---:|
| `onpolicy_verified_rlvr_sdpo` | `3.7M` | `0.4%` | `41.3%` | `28.9%` | `100.0%` | `1` |
| `compcode_think_extreme_30k` (`14.5K–26K`) | `137.9M` | `14.8%` | **`100.0%`** | `5.4%` | `76.7%` | `125` |
| `compcode_think_hard_14k` (`8.5K–14.5K`) | `198.2M` | `21.2%` | **`81.1%`** | `12.8%` | `10.1%` | `35` |
| `compcode_think_deep_8k` (`4.5K–8.5K`) | `216.0M` | `23.1%` | **`80.6%`** | `26.7%` | `1.8%` | `5` |
| `compcode_think_med_4k` (`2.2K–4.5K`) | `126.9M` | `13.6%` | **`78.7%`** | `37.9%` | `1.0%` | `12` |
| `compcode_think_crisp_2k` (`<=2.2K`) | `77.6M` | `8.3%` | **`76.8%`** | `51.6%` | `3.5%` | `57` |
| `compcode_nothink` (`fn` + `stdio`) | `109.1M` | `11.7%` | **`83.5%`** | `64.1%` | `12.0%` | `97` |
| Retention anchors (`debug/math/en/zh/tool/id`) | `65.3M` | `7.0%` | `38.0%` | `4.0%` | `100.0%` | `0` |
| **Total** | **`934.83M -> 931.35M`** | **`100%`** | **`80.34%`** | **`27.0%`** | **`23.1%` (`90.7%` Tier 0–2)** | **`332` (`3.48M`)** |

---

## 4. Packing, Certification & Remote RTX 5090 Launch Verification

- **Packed native Arrow IPC (`32,768` fixed width, `16` shards, `2.093 GB`):**
  - `total_blocks = 30,023`, `total_valid_tokens = 925,803,512`, `total_supervised_tokens = 782,507,729` (`84.52%`), `discarded_long_sample_count = 0`, `supervised_empty_thinking_blocks = 0`.
  - `manifest.json` SHA-256: `e07b792fb6c0cd3c7da7b8ac9dd0a4144fb208efdd6d39419ae12b13a64b8f7f`
  - `build.report.json` SHA-256: `5b0fad0f7f831e658098f39dcc4d8ebca19aad58961218fc31da91bc389fc95a`
  - LCBv6 zero-leakage certificate: `0` exact, `0` prefix-220, `0` non-degenerate prose 16-grams -> **`PASS_ZERO_LEAKAGE`**.
- **Remote RTX 5090 deployment (`root@connect.westc.seetacloud.com:11015`):**
  - Verified local `dataset/instinctv3_sft_ssp_v6_32k_clean` untouched (`build.report.json` SHA-256 `408ca854...`, `manifest.json` SHA-256 `71fdbab3...`), then deleted remote copy `/root/autodl-tmp/dataset/instinctv3_sft_ssp_v6_32k_clean_packed` (`+3.0 GiB` -> `8.8 GiB` free).
  - Uploaded all `18/18` files (`2.093 GB`) with per-shard remote SHA-256 verification to `/root/autodl-tmp/dataset/instinctv3_sft_ssp_v8_32k_fixed_packed` and verified remote `PackedSFT(..., 32768)` exact load match (`30,023` blocks, `925,803,512` valid tok, `782,507,729` sup tok, fingerprint `21997e22d24b3b64...`), leaving `6.9 GiB` free on `/root/autodl-tmp` (`32 GiB` on `/dev/shm`).
  - `P1 s08` native `32K b32 pass@5` completed cleanly at `2027-01-01 04:18:47` (`pass@1 = 23.20%` `203/875`, `pass@5 = 31.43%` `55/175`; `527/875` context-capped with `526/527` severe `<0.70` loops).
  - Skipped queued `P0 s08`/`P0 s16` `32K pass@5` per user approval and launched `/root/instinct-runtime/run_v3_sft_ssp_v8_32k.sh` (PID `315592`) at `2027-01-01 04:44:20` initialized from Stage 1 final (`instinctv3_sft_ssp_v6_16k_1536.npz`, SHA-256 `51ff8ad44af344d5dd52b0e84f43873caf8ed8b5e1037f56644fd2217b5e1115`) with exact Stage 2 `train_cublas.py` recipe (`--milestone_fracs 0.50`, `--seed 20270101`, `--save_dir /root/autodl-tmp/sft_ssp_v8_32k_out`, `--checkpoint_dir /dev/shm/sft_ssp_v8_32k_ckpt`, `--milestone_dir /root/autodl-tmp/sft_ssp_v8_32k_milestones`).
