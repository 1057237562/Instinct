# LiveCodeBench v6 `full1055` (`v8_final` vs `v9_final`) & All-Time SFT `def-fn` Audit

**Date:** 2027-01-02  
**Hardware:** Remote AutoDL RTX 5090 (`32 GiB`), BF16, paged MXFP8 KV (`model/mxfp8_cache.py`), WASI judge (`INSTINCT_JUDGE_BACKEND=wasi`), `seed=42`.  
**Source artifacts (remote):**
- `/root/autodl-tmp/eval/livecodebench/full1055_v8_vs_v9_def_fn_report.json`
- `/root/autodl-tmp/eval/livecodebench/sft_alltime_pass5_def_fn_compat.json`

---

## 1. Locked Greedy `full1055` (`v8_final` vs `v9_final`, Official & `def-fn` Compat)

Evaluated across all `1,055` LiveCodeBench `release_v6` problems (`322` Easy / `383` Medium / `350` Hard; `602` AtCoder / `9` Codeforces / `444` LeetCode), deterministic greedy (`T=0, seed=42`, `nothink@4K` batch 64, `think@16K` batch 48):

| Run (`full1055`, greedy `T=0, seed=42`) | Official | `def-fn` Compat | Delta | Easy (`322`) | Medium (`383`) | Hard (`350`) | AtCoder (`602`) | CF (`9`) | LeetCode (`444`) | Missing `class Solution:` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`v8_final` `nothink@4K`** | **`247/1055` (`23.41%`)** | **`247/1055` (`23.41%`)** | `+0` | **`185`** | **`55`** | **`7`** | **`138`** | **`4`** | **`105`** | `14 / 427` (`3.3%`) |
| `v9_final` `nothink@4K` | `212/1055` (`20.09%`) | `212/1055` (`20.09%`) | `+0` | `157` | `51` | `4` | `119` | `3` | `90` | `4 / 441` (`0.9%`) |
| `v8_final` `think@16K` | `239/1055` (`22.65%`) | `239/1055` (`22.65%`) | `+0` | **`188`** | `50` | `1` | `126` | `3` | `110` | `1 / 133` (`0.8%`) |
| **`v9_final` `think@16K`** | **`249/1055` (`23.60%`)** | **`250/1055` (`23.70%`)** | **`+1`** (`3705`) | `185 → 186` | **`61`** | **`3`** | **`133`** | `3` | **`113 → 114`** | `28 / 157` (`17.8%`) |

### Key Conclusions
1. **Thinking reasoning (`think@16K`):** `v9_final` beats `v8_final` by **`+10` official / `+11` `def-fn` compat** (`250` vs `239 / 1,055`), driven by **`+11` Medium (`61` vs `50`)** and **`+2` Hard (`3` vs `1`)** — confirming `v9`'s clean non-looping CoT data genuinely improved Medium/Hard algorithmic reasoning.
2. **Direct mode (`nothink@4K`):** `v8_final` beats `v9_final` by **`+35`** (`247` vs `212`, `+28` Easy), showing that `v9`'s lack of Stage 1 replay eroded crisp direct-mode Easy coding.
3. **Why `v8v9_soup50` → `v10` Stage 2.5 (`SOP §3.5`):** Combining `v8` and `v9` (`v8v9_soup50`, SHA-256 `cab4c999b4d7de00aa75e7634db6987352b3590d5d205e3d097f00d29cf788bd`) immediately recovers `class Solution:` compliance (`1/99` missing on `16K pass@5`) and beats both parents on `latest175` `16K pass@5` (`54/175` vs `v8` `50` and `v9` `46`).

---

## 2. All-Time RTX 5090 SFT `latest175 pass@5` (`Official` vs `def-fn` Compat)

| Mode | SFT Checkpoint | Official `pass@5` | `def-fn` Compat `pass@5` | Delta | E / M / H (Compat) | Missing `class Solution:` |
|---|---|---:|---:|---:|---|---:|
| `16K pass@5` | **Stage 1 `v6_16k` final** | `56/175` (`32.00%`) | **`56/175` (`32.00%`)** | `+0` | `40 / 15 / 1` | `1 / 115` (`0.9%`) |
| `16K pass@5` | **`v8v9_soup50`** | `54/175` (`30.86%`) | **`54/175` (`30.86%`)** | `+0` | `39 / 14 / 1` | `1 / 99` (`1.0%`) |
| `16K pass@5` | `v8_p0500` | `51/175` (`29.14%`) | `51/175` (`29.14%`) | `+0` | `38 / 12 / 1` | `1 / 101` (`1.0%`) |
| `16K pass@5` | `v8_final` | `50/175` (`28.57%`) | `50/175` (`28.57%`) | `+0` | `38 / 11 / 1` | `0 / 105` (`0.0%`) |
| `16K pass@5` | `v6_32k` final | `47/175` (`26.86%`) | `47/175` (`26.86%`) | `+0` | `37 / 10 / 0` | `2 / 101` (`2.0%`) |
| `16K pass@5` | `v9_final` | `46/175` (`26.29%`) | `46/175` (`26.29%`) | `+0` | `35 / 10 / 1` | `20 / 114` (`17.5%`) |
| `32K pass@5` | **`v9_final`** (`pass@1 22.51%`) | `55/175` (`31.43%`) | **`57/175` (`32.57%`)** | **`+2`** | `39 / 17 / 1` | `74 / 178` (`41.6%`) |
| `32K pass@5` | **`v8_final`** (`pass@1 22.29%`) | `57/175` (`32.57%`) | **`57/175` (`32.57%`)** | `+0` | `40 / 16 / 1` | `22 / 165` (`13.3%`) |
| `32K pass@5` | Stage 1 `v6_16k` (zero-shot 32K) | `54/175` (`30.86%`) | `54/175` (`30.86%`) | `+0` | `39 / 14 / 1` | `49 / 184` (`26.6%`) |
| `32K pass@5` | `v6_32k` final | `50/175` (`28.57%`) | `50/175` (`28.57%`) | `+0` | `38 / 11 / 1` | `16 / 149` (`10.7%`) |
