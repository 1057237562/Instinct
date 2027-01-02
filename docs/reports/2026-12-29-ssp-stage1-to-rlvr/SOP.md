# Instinct V3 SSP campaign SOP | Stage 2 and controlled RLVR trials

Updated 2 January 2027 · Fixed 1.038B dense model · One-week RTX 5090 budget · Remote RTX 5090 evaluation

**Use the remote RTX 5090 for this campaign. Hold P2, extensions, OPD and promotion.** All four pilot checkpoints have complete 4K and 16K results on that GPU. Keep both steps of both arms, Stage 1 final and 16K RLVR s32. Leave the local RTX 5070 Ti free and retain its partial results separately.

1. Let the existing 32K queue finish. The remote script `/root/instinct-runtime/run_remote_eval_32k_p0p1.sh` runs greedy in order P1 s08 → P0 s08 → P0 s16 → P1 s16, then pass@5 for P1 s08 → P0 s08 → P0 s16. Check completed metrics before running anything else. Do not duplicate the queue.
2. Compare steps within each arm and arms at the same step on the 5090. Verify missing same-device controls before making claims against the parent or s32. Keep the local P0 step 16 sampled file out of scoring and remote resume.
3. Apply §4B and §4C before spending more training time. Step 16 meets the P2 deferral rule. Revisit after the matched remote review and §3.3 confirmation. Recheck free space before a new arm. The data disk had 5.9 GiB free at handoff.

**Campaign goal** — 633/1,055 (60%) on greedy LCBv6 full1055 with thinking at 16K, while retaining at least 250/1,055 direct at 4K. Report native 32K separately. The intermediate ambitions are 70–79/175 sampled pass@5 and 30–35% sampled pass@1 on latest175. Neither a checkpoint union nor a latest175 result establishes the full1055 goal.

## 0. Evidence used for the next decision

### Remote RTX 5090 · current selection results

All counts use latest175 and seed 42. Direct and greedy use batches 64 and 48. The sampled columns use five 16K attempts per task at batch 48. The 32K queue uses batch 32. See the [campaign log](../2026-12-27-v3-lcb60/CAMPAIGN_LOG.md).

| Checkpoint | Direct 4K | Greedy 16K | Sampled hits / 875 | Pass@5 / 175 | Medium + Hard / 132 | No code / 875 |
|---|---:|---:|---:|---:|---:|---:|
| Stage 1 final | — | — | 194 (22.17%) | 56 | 16 | 585 |
| Stage 2 final | — | — | 171 (19.54%) | 47 | 10 | 618 |
| P0 v2 step 8 | 35 | 36 | 178 (20.34%) | 50 | 12 | 634 |
| P0 v2 step 16 | 34 | 31 | 177 (20.23%) | 51 | 15 | 611 |
| P1 v2 step 8 | 34 | 36 | 181 (20.69%) | 51 | 13 | 625 |
| P1 v2 step 16 | 37 | 26 | 171 (19.54%) | 48 | 11 | 627 |

P1 step 8 leads on correct attempts and ties for best greedy thinking among the pilots. Its lead over P0 step 8 is one pass@5 task. Keep both for paired confirmation. At step 16, P1 trails P0 on greedy thinking, sampled hits and coverage. The 5090 Stage 2 final sampled 32K result was 50 versus 54 for the extended Stage 1 parent. The native promotion gate remains open for review and has not passed.

### RTX 5070 Ti · historical only

These results use batches 64, 32 and 14. Dashes and incomplete runs carry no score. Never fill a remote control with a local result.

| Checkpoint | Direct 4K | Greedy 16K | Greedy 32K | Sampled hits / 875 | Pass@5 / 175 | Medium + Hard / 132 | No code / 875 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stage 1 final | 36 | 35 | 29 | 179 (20.46%) | 50 | 13 | 582 (66.51%) |
| Stage 2 p0330 | 33 | 32 | 28 | 180 (20.57%) | 49 | 14 | 639 (73.03%) |
| Stage 2 p0670 | 36 | 29 | 32 | 175 (20.00%) | 51 | 13 | 628 (71.77%) |
| Stage 2 final | 37 | 31 | 25 | 192 (21.94%) | 58 | 18 | 607 (69.37%) |
| P0 v2 step 8 | 36 | 30 | 35 | 191 (21.83%) | 51 | 14 | 618 (70.63%) |
| P0 v2 step 16 | 35 | 34 | — | — | — | — | — |
| 16K RLVR s32 | 36 | 39 | — | 195 (22.29%) | 59 | 19 | 360 (41.14%) |

The Stage 1 controls now match batches 64, 32 and 14. Its 32K result uses a zero-shot extension. Stage 2 final qualified for the earlier local native review. Sampled 32K pass@5 rose from 52 to 55 locally. Only one draw on `arc195_a` meets the new long-solve test relative to Stage 2 at 16K. The extended parent also solves it. On the RTX 5090 the Stage 1 → Stage 2 comparison reverses at both 16K (56 → 47) and 32K (54 → 50). Keep the runs separate. **Seed-43 confirmation remains open.** See the [paired results](../2026-12-31-ssp32-p0-s08/paired.json).

**Local native 32K interpretation.** P0 step 8 retained all 25 Stage 2 final greedy solves and added ten. None of its correct answers exceeded 16,384 total tokens. Treat this as improved performance under the 32K settings. The evidence for a useful long answer still requires §3.3 verification.

The [p0330 audit](../2026-12-30-ssp-stage2-p0330/REPORT.md) and [paired evidence](../2026-12-30-ssp-stage2-p0330/paired.json) show why the decision is amber. The two models produced 177 correct attempts each on the 60 tasks where both emitted code. The number of tasks with no program in five attempts rose from 85 to 108. The 76.27% figure is 180/236 emitted programs. It is 180/240 (75%) among closed responses. The 70 diverse capped attempts are diagnostic only. All 137 native greedy outputs that crossed 16,384 total tokens produced no code. **Native p0330 pass@5 is unmeasured.**

The p0670 sample gained two tasks versus p0330 but lost five correct attempts. Treat the one-task lead over the matched parent as provisional. Review [direct versus thinking](#34-diagnose-direct-versus-thinking-on-every-checkpoint) and [paired outcomes](../2026-12-31-ssp-stage2-p0670/paired.json) before interpreting a completion or accuracy change.

## SOP 1 — Stage 1 selection is complete

Stage 1 trained from m30 for 190,975 steps. [p0800 replay](../2026-12-29-ssp-stage1-p0800/REPORT.md) showed a timeout-sensitive pass. [Final](../2026-12-29-ssp-stage1-final/REPORT.md) won the original selection and entered Branch B. Preserve 64/48 for historical Stage 1 reproductions. The remote comparisons in §3.3 have their own prefixes and baselines.

## SOP 2 — Record the pivot to Stage 2

The 16K RLVR branch peaked at s32 (59/175), fell to 55 at s48 and reached 53 on the separate Medium/Hard s16 branch. The team switched to exploratory 32K SFT before the original 80-step review. This was a change of plan. The earlier forecast and branch triggers no longer authorize subsequent training. Retain s32 and Stage 1 final until the native tests and full release comparison are complete.

Stage 2 initialized directly from Stage 1 final NPZ `51ff8ad44af344d5dd52b0e84f43873caf8ed8b5e1037f56644fd2217b5e1115`. See the [campaign log](../2026-12-27-v3-lcb60/CAMPAIGN_LOG.md) for earlier runs and the [data audit](../2026-12-28-ssp-plan-audit/REPORT.md) for validation exclusions.

## SOP 3 — Completed 32K SFT and evaluation criteria

### 3.1 Data and checkpoint retention

The clean packed corpus is already installed. Verify the manifest against the linked audit when recovering the run. Retain the active data, current resume state, initialization weights and milestone backups. Keep volatile resume files backed up on persistent storage before a machine switch.

- **Stage 2 `32K` Clean Corpus (`dataset/instinctv3_sft_ssp_v6_32k_clean/native_packed_32k`):** `45,963 × 32,768` blocks (`96.85%` fill), `1,458.74M` valid / `1,307.75M` supervised (`89.65%`), `0` supervised empty-think, **`max_combined_per_prob = 6` (`0` violations across Stage 1 + Stage 2)**, `2,566+` Cyrillic CoTs filtered, excluded `18,299/18,299` holdouts + `5` val sets, certified **`PASS_ZERO_LEAKAGE`** ([audit_sft_ssp_v6_32k_clean.json](../2026-12-27-v3-lcb60/audits/audit_sft_ssp_v6_32k_clean.json)).
- **RLVR v4 Preverified Pool (`code_train_preverified.jsonl`):** `16,177` 100% WASI-preverified rows (`5,355` `fn`-call + `10,822` `stdio`; `5,514E / 3,400M / 2,425H / 4,838U`, `sha256: 2f448eab6cd74714078d8478826d6f26df4aa4bb843b760d7ce41c42b0686d40`), already uploaded & SHA-256 verified on remote at `/root/autodl-tmp/dataset/instinctv3_rlvr_v4/code_train_preverified.jsonl` ([audit_rlvr_v4.json](../2026-12-27-v3-lcb60/audits/audit_rlvr_v4.json)).
- **Validation Hygiene Locked:** Exposed `code_val_v4_hard.jsonl` retired locally & remotely as `code_val_v4_hard_DIAGNOSTIC_EXPOSED_RETIRED.jsonl`; `trainer/train_code_rlvr.py` and `trainer/train_opd.py` removed `[:100]` truncation and enforce `validate_eval_pool()`.

### 3.2 Native 32K SFT settings for reference
- **Init:** Stage 1 final NPZ from §2. This is the existing run. Recover from the latest verified full resume state if interrupted.
- **Interpreter:** `/root/instinct-runtime/venv/bin/python -u trainer/train_cublas.py` (`AGENTS.md` Badcase #3).
- **Stage 2 recipe**
  - `--config_path /root/instinct-runtime/config_instinct_v3_32k.json --tokenizer_path ./model_v3 --train_type full_sft`
  - `--data_path /root/autodl-tmp/dataset/instinctv3_sft_ssp_v6_32k_clean_packed/manifest.json`
  - `--dtype bfloat16 --param_dtype bf16 --fp8 1 --fp8_filter auto --compute_profile v3_mxfp8_sft_32k --fused_ops`
  - `--attention_backend cudnn --attention_cudnn_min_seq 4096 --optimizer muon --muon_mantissa 1 --muon_momentum_dtype bf16 --muon_batch_size 16 --muon_workspace_mb 512 --muon_gemm_backend cublas`
  - `--allocator_backend async --allocator_cache_mib 128 --allocator_release_mib 30720 --use_grad_checkpoint 4 --selective_cache_mib 6144`
  - `--batch_size 1 --max_seq_len 32768 --sequence_buckets 32768 --loss_chunk_size 2048 --accumulation_steps 4 --epochs 1 --seed 20261229`
  - `--learning_rate 1.0e-5 --lr_schedule cosine --lr_warmup_ratio 0.05 --lr_init_ratio 0.10 --lr_min_ratio 0.05 --weight_decay 0.01 --z_loss_coef 1e-4 --grad_clip 1.0`
  - `--packing --packed_attention --copy_prefetch --async_checkpoint --tune --num_workers 4`
  - `--save_dir /root/autodl-tmp/sft_ssp_v6_32k_out --checkpoint_dir /dev/shm/sft_ssp_v6_32k_ckpt --milestone_dir /root/autodl-tmp/sft_ssp_v6_32k_milestones --milestone_fracs 0.33,0.67 --save_interval 2500`

### 3.3 Stage 2 Evaluation & Promotion Gate

#### Run the retention checks first

1. **Prepare the checkpoint.** Wait for the completed milestone in `sft_ssp_v6_32k_milestones/` or the completed final save in `sft_ssp_v6_32k_out/`. Transfer via a partial file, verify local and remote SHA-256 and read the saved step and cursor. The milestone fractions are 0.33 and 0.67. Use the observed filename and metadata. The epoch ends at step 45,963.
2. **Convert on CPU.** Use `python scripts/convert_cublas_checkpoint.py --input <snapshot.npz> --output <snapshot.pth>`. NPZ export reads the embedded config. Confirm the generated JSON sidecar has `max_position_embeddings=32768`, verify tensor parity and pass that sidecar to the evaluator. For the Stage 1 parent, use its original sidecar at 4K and 16K. Only for the zero-shot 32K control use `trainer/config_instinct_v3_32k.json` with the same parent weights. Label it as an extension.
3. **Use matched 5090 controls.** Verify the Stage 1 and Stage 2 sampled run IDs and hashes in the [audit evidence](../2026-12-31-ssp32-p0-s08/paired.json) before reuse. Keys S1R and S2R identify the remote series. Obtain missing greedy controls on the same device before measuring a greedy lift.
4. **Run on the remote RTX 5090.** From `/root/autodl-tmp` use `/root/miniconda3/bin/python -u scripts/eval_lcbv6.py` with explicit weights and config, `--tokenizer ./model_v3 --split latest175 --seed 42 --wasi_workers 12 --no_pipeline_wasi`, BF16 and paged MXFP8. Follow §5.2. Use a distinct `remote5090_` prefix containing checkpoint, context, batch, sampling mode and seed. Changing batch can silently reuse cached responses under an old prefix.

| Order | Evaluation | Additional CLI arguments |
|---|---|---|
| 1 | Greedy direct and 16K | `--modes nothink,think16k --batch_nothink 64 --batch_think16k 48 --temperature 0 --num_samples 1` |
| 2 | Sampled 16K | `--modes think16k --batch_think16k 48 --temperature 0.6 --top_p 0.95 --num_samples 5 --k 1,5` |
| 3 | Greedy 32K | `--modes think32k --batch_think32k 32 --temperature 0 --num_samples 1` |
| 4 | Sampled 32K, shortlisted checkpoints | `--modes think32k --batch_think32k 32 --temperature 0.6 --top_p 0.95 --num_samples 5 --k 1,5` |

For a single missing greedy baseline, select only the missing mode in row 1. Reuse completed matching results. Never run two probes on one GPU.

#### Decide at p0670 and again at final

Use the unrounded values from rows 1–2. Greedy and pass@5 are task counts. Sampled pass@1 and no-code use all 875 attempts. Count Medium + Hard as distinct problems solved at least once.

| Metric | Red | Amber | Green |
|---|---:|---:|---:|
| Direct greedy 4K | <33 | 33–35 | ≥36 |
| Thinking greedy 16K | <30 | 30–35 | ≥36 |
| Sampled pass@5 at 16K | ≤48 | 49–54 | ≥55 |
| Sampled pass@1 at 16K | <19.5% | 19.5–22% | >22% |
| Sampled no-code rate | >75% | 65–75% | <65% |
| Sampled Medium + Hard solves | ≤12 | 13–16 | ≥17 |

- **Review for regression** if direct is below 33 **and** sampled 16K pass@5 is below the matched Stage 1 parent (56 on the 5090). Review the paired changes and replay any decisive timeouts before spending more. If a pause is warranted, follow §5.1. A direct score below 33 always blocks promotion. If direct alone falls below 33, verify it and inspect lost tasks before deciding whether to finish cooldown. A lone adverse reading calls for investigation, never an automatic stop or rollback.
- **Strong candidate** if direct holds at ≥33, 16K pass@5 is green and no other row is red. Finish cooldown and prioritize this checkpoint for native verification.
- **Amber** covers other combinations, including p0330. Continue the current epoch while the retention floor holds. Investigate any red metric before advancing. When results are incomplete, leave the decision pending. Do not launch another epoch or RLVR on the strength of completion or precision alone.

#### Spend native sampling compute only on the best eligible pair

After cooldown, shortlist the best retained Stage 2 checkpoint with direct ≥33 and no unresolved regression. Rank by verified pass@5, then sampled pass@1, then Medium + Hard solves. Check the 32K greedy results for useful long answers and report cost. A missing greedy long win does not settle sampled performance. Run row 4 on the shortlisted candidate and zero-shot parent under identical settings. If no candidate qualifies, retain Stage 1 final and RLVR s32 and hold the next training phase.

**Advance to §4B only when all of the following hold.**

1. The candidate retains direct ≥33 and improves sampled coverage. Require 32K pass@5 above both the matched extended parent and the matched Stage 1 16K reference (56/175 on the 5090). Report the fixed 16K comparison separately. Track the 70–74/175 native ambition separately. Treat s32’s local 59/175 as historical until remeasured on the 5090.
2. Demonstrate at least one newly solved Medium or Hard problem with a verified passing answer beyond 16,384 total tokens. Require that the candidate missed the task at 16K and no shorter passing draw explains the 32K win. Inspect the trace for repetition, record task ID, prompt and generated token counts, WASI test counts and the parent result. Longer outputs alone do not qualify.
3. For a lead of one or two tasks, a decision resting on one passing draw, or opposing results across devices, repeat the decisive sampled comparisons for both models with seed 43. For Stage 2 final use Stage 1 and Stage 2 on the same 5090 at 16K batch 48 and 32K batch 32 before promotion. Keep seed 42 and seed 43 separate. If the advantage disappears, hold promotion. Keep greedy decoding at seed 42.

For each comparison record gains, losses, retained solves, correct attempts by difficulty, emitted programs, closed tags, no-code attempts, tasks with no code across five draws, timeout changes, tokens per solve and time. Separate matched scores from cross-batch diagnostics. Recheck the task and sample IDs, hashes and extraction. Rescore saved programs in a separate directory with the same WASI limits when a verdict affects selection. Treat incomplete or conflicting evidence as pending.

### 3.4 Diagnose direct versus thinking on every checkpoint

Run this comparison after §3.3 rows 1–2 for Stage 2 and at RLVR steps 8 and 16. It explains the score gap and does not change the thresholds in §3.3.

1. Match the same weights, tokenizer, dataset and seed. Join by question ID. Verify one direct, one greedy thinking and five sampled thinking answers per ID. Keep the three scores separate. Do not interpret five attempts as single-answer accuracy.
2. Count both correct, direct only, thinking only and neither. Confirm that the four counts sum to 175. For every direct-only win classify the thinking failure as unclosed cap, closed without extracted code, wrong program, timeout or trap. Report wins on the subset where both emitted code with its denominator. That subset favors problems where thinking finishes.
3. On the direct-only set, record how many tasks sampled thinking recovers and how often. Report tasks with zero programs in five draws, correct Medium/Hard attempts above 4,096 reasoning tokens and the fraction of generated tokens spent without code. Separate reasoning tokens before the first closing tag from total output length.
4. **If direct leads**, inspect the missing answers before changing training. Frequent sampled recovery of capped greedy misses points to termination or decoding trouble. If both modes usually emit code and fail the same tasks, inspect algorithms, test failures and data coverage. If closure rises while hard solves fall, apply the overcompression review in §4C. Never use a mode union to select a checkpoint.

**p0670 reference.** Of the 175 problems, 26 passed in both modes, ten only in direct, three only in thinking and 136 in neither. All ten direct-only wins hit the thinking limit without code. Sampled thinking recovered all ten, with 29/50 correct attempts. On the 39 tasks with code in both modes, thinking passed 29 and direct passed 26. Keep useful long reasoning while reducing non-completion.

#### Optional fallback experiment, separate from the official gate

Compare direct alone and greedy thinking alone with two distinct policies. Use a fresh output prefix per policy. Choose the answer using only the generated prefix and code extraction before any judging. Never select using hidden tests, pass status or benchmark difficulty.

- **Retry after no code.** If thinking finishes or reaches its limit without extractable code, retry the original problem once in direct 4K mode. Keep any emitted thinking answer even if it later fails tests.
- **Early switch only.** At generated token 4,096, if thinking remains open and the [digit-normalized unique five-gram ratio](../../../scripts/eval_lcbv6.py#L100) on the last 1,024 generated tokens is below 0.50, switch once to direct 4K. Otherwise continue thinking to its original limit without a second fallback. Do not cut off every long solution.

Freeze the trigger before evaluating on a fresh, screened development split. Record retries, recovered and lost passes, false triggers on eventually successful answers, Medium/Hard coverage, total decode tokens, retry prefill and end-to-end time. Require a benefit over direct alone at an acceptable measured cost before deployment. On saved p0670 answers the policies replayed at 39 and 34 respectively. They are unvalidated estimates. Neither can replace greedy, pass@5 or full1055 evidence.

### 3.5 Stage 2.5 Consolidation (`sft_ssp_v10` from `v8v9_soup50`)

> **Operator Decision (2027-01-02):** Before advancing to 32K RLVR (§4B), run a **Stage 2.5 (`0.5B–1.0B` upscaled) consolidation SFT** initialized from the verified 50/50 weight soup **`v8v9_soup50`** (`instinctv3_sft_ssp_v8v9_soup50_32k_1536.npz`, SHA-256 `cab4c999b4d7de00aa75e7634db6987352b3590d5d205e3d097f00d29cf788bd`) using the upgraded Rust builder [`scripts/data_builder/compcode_builder/examples/sft_ssp_v10.rs`](../../../scripts/data_builder/compcode_builder/examples/sft_ssp_v10.rs).

#### Evidence driving the `v8v9_soup50` → `v10` Stage 2.5 pivot
1. **`v8_final` vs `v9_final` failure diagnosis (`latest175`, RTX 5090, `seed=42`):**
   - `v9_final` cut severe `cap_loop` degeneration by **−19.0 pp on Hard** (`65.8% → 46.8%`) and **−16.1 pp on Medium** (`46.9% → 30.8%`), shortened Medium passing CoT by **40%** (`p50 6,861 → 4,103`), and beat `v8_final` under read-only `def-fn` compatible WASI re-scoring (`think@32K pass@5`: `pass@1 22.51% [197/875]` vs `v8` `22.29% [195/875]`, tying `57/175`, Med `17/52` vs `16/52`).
   - However, `v9_final` suffered a `class Solution:` format drop on **`41.6%`** of LeetCode `32K pass@5` outputs (`25.0%` Easy, `54.2%` Med, `53.3%` Hard vs `v8` `13.3%`) because `188.3M` (`34.0%`) bare-`def` `OpenCodeInstruct` rows starved `class Solution:` alignment, and both `v8` & `v9` solved `0/9` multi-state/digit/interval DP Mediums and `0/6` segtree/0-1-BFS/sweepline Mediums.
   - `v8_final` itself is **disqualified as a direct Stage 2.5 base** due to its deep CoT degeneration loop basin (`65.8%` Hard `cap_loop`, `5/5` catastrophic loops on `abc400_c`).
2. **`v8v9_soup50` beats both parents on `think@16K pass@5` (`latest175`, official LCBv6):**
   - **`v8v9_soup50`**: `pass@1 = 21.60% (189/875)`, **`pass@5 = 54/175 (30.86%)`**, Easy `39/43`, Medium **`14/52`**, Hard `1/80`, AtCoder **`37/112`**, LeetCode `17/63`, `0/15` missing `class Solution:` on greedy `16K`.
   - vs `v8_final`: `pass@1 = 21.26% (186/875)`, `pass@5 = 50/175 (28.57%)` (`38E / 11M / 1H`, `AC 31`, `LC 19`).
   - vs `v9_final`: `pass@1 = 20.34% (178/875)`, `pass@5 = 46/175 (26.29%)` (`35E / 10M / 1H`, `AC 31`, `LC 15`).
   - **Action:** Copy `v8v9_soup50` `.npz` from `/dev/shm` to durable storage (`/root/autodl-tmp/sft_ssp_v8v9_soup50_out/instinctv3_sft_ssp_v8v9_soup50_32k_1536.npz`) and verify SHA-256 `cab4c999b4d7de00aa75e7634db6987352b3590d5d205e3d097f00d29cf788bd` before launching Stage 2.5.

#### `sft_ssp_v10` Corpus Design (`0.5B–1.0B` scaled, `--allow-clean-rest-fill`)
- **Prompt-conditioned `50/50` `class Solution:` / bare-`def` adherence:** Verified across all `1,055` LCBv6 tasks (`test.jsonl`–`test6.jsonl`), LCBv6 always signals `class Solution:` via `starter_code` on LeetCode (`444/444`) and empty `starter_code` (`stdio`) on AtCoder/Codeforces (`602/602` AtCoder + `9/9` Codeforces = `611/611`, `0` bare `def`). `sft_ssp_v10` enforces `100%` LCB starter-code contract on native `class Solution:`, wraps `50%` (`problem_hash % 2 != 0`) of clean bare-`def` rows into canonical `class Solution:` **only when the prompt does not already explicitly ask for `def <fname>(`** (protecting HumanEval/MBPP/CodeWars), never wraps `stdio`, and splits `target_fn_share` **`50%` `class Solution:` / `50%` bare `def`**.
- **5-family rarest-first algorithmic topic balancer + dry-run verification:** Tags 5 core families (`Graph` = 0-1 BFS/Dijkstra/SCC/LCA, `DS` = segtree/Fenwick/DSU/monotonic stack, `Sweep/BSearch/Geom`, `DP` = multi-state/digit/interval/bitmask/tree, `Math/Comb + Constructive/Invariants`) and reserves `20%` per family rarest-first inside `target_algo_share` (`85%` `extreme_30k`/`hard_14k`, `75%` `deep_8k`, `65%` `med_4k`) while prioritizing dry-run self-verification traces (`has_dry_run`) and applying length-scaled Wait abs caps (`18/28` in `>8.5K`, `26/40` in `>14.5K`) with strict density (`<=1.5/1K`, `<=2.5/1K`) and sliding-512w loop guards.
- **Full Stage 1 Replay (`~15%` non-coding/debug + Stage 1 coding):**
  - `154M` non-coding & debug Stage 1 replay across all original Stage 1 domains: `math_reasoning_combo` (`45M`, 70% think), `en_stem_and_if` (`40M`, 40% think — `UltraData-SFT-2605` `IF` + `Knowledge` + `AM-Thinking` `if.jsonl`), `zh_bilingual` (`35M`, 40% think — `UltraData Chinese-general` + `r1_zh_110k`), `tool_calling` (`18M`, 50% think — Hermes reasoning + direct), `compcode_debug_and_trace` (`12M` — `CommitPackFT` Python bug-fixes), `identity_instinct` (`4M` — authored `identity_anchors_v3.jsonl`).
  - Stage 1 crisp coding replay from `40` stratified `UltraData-SFT-2605` `think/Code` shards + `100` `no_think/Code` shards.

#### Mandatory Pre-Launch Audit Gate (ALL must pass before 5090 submission)
1. **Wait for active `full1055` (`v9_final` vs `v8_final` + `def-fn` compat) to finish cleanly**; confirm GPU idle via `nvidia-smi` (§5.2) and archive/commit the `full1055` comparison report.
2. **Pre-prune `build.report.json` audit (`dataset/instinctv3_sft_ssp_v10_32k_scaled/`):**
   - `selected_tokens_m` in `[500, 1100]` (`0.5B–1.0B` target), `rstar_synth_tokens == 0`, `over_restart_rate_rows == 0`, `low_u5_tail_rows == 0`, `over_wait_rows == 0`, `ast_check.failed` excluded (`0` invalid AST in emitted shards).
   - Balanced 5-family `algo_family_breakdown_tokens` (verify non-trivial supply in all 5 families: `dp`, `ds`, `graph`, `sweep_bsearch_geom`, `math_comb`), `class_solution_token_share` ~`40–60%` of `fn_token_share`, and Stage 1 non-coding replay (`math + en_stem_and_if + zh_bilingual + tool_calling + debug + identity`) `>= 10%` of total tokens.
3. **Full hygiene & loop audit + surgical scrub** (same dual-check criteria as `v9` `BUILD_AUDIT.md §6.2`: `0` `<image`/`[Image]`/statement-less/April Fools/Cyrillic CoT/truncated `reasoning_content`/duplicate blocks/`\ufffd`/non-assistant-ending tool turns).
4. **Isolated WASI full-suite verification (`scripts/data_builder/verify_ssp_v9_wasi.py --skip-preverified`)** producing `"report_phase": "post_wasi_prune"`.
5. **Fixed-`32,768` Arrow IPC packing (`scripts/data_builder/pack_v3_sft_16k.py --max-length 32768`)** with `discarded_long_sample_count == 0` and `supervised_empty_thinking_blocks == 0`, verified remotely via `PackedSFT(..., 32768)`.
6. **LCBv6 `1,055`-task Zero-Leakage Certificate (`scripts/data_builder/certify_sft_lcbv6.py`)** returning **`PASS_ZERO_LEAKAGE` (`0 / 0 / 0 / 0`)**.
7. **Remote RTX 5090 Stage 2.5 launch settings & disk audit (`/root/instinct-runtime/run_v3_sft_ssp_v10_s25_32k.sh`):**
   - **Disk safety audit (`2027-01-02`):** `/root/autodl-tmp` (`50G`) has `2.9G` free (`48G` used). Preserve **all** retained model weights (`v6_16k`, `v6_32k`, `v8_final`, `v8_p0500`, `v9_final`, `v9_p0500`, `v8v9_soup50`, `cpt_v6_m30_init`, `ssp32_rlvr_out`). Free only completed `sft_ssp_v6_32k_1536_resume.npz` (`6.2G`, final `.npz` intact) + superseded `instinctv3_sft_ssp_v9_32k_scaled_packed` (`1.3G`) → `~10.4G` free on `/root/autodl-tmp`, sufficient for durable `v8v9_soup50` (`2.2G`) + `p0500` milestone (`2.2G`) + final (`2.2G`) = `6.6G` with `~3.8G` headroom. Clear completed `v8`/`v9` `_ckpt` (`12.4G`) + post-eval `lcb_full1055_shards` (`4.1G`) + re-convertible `.pth` files (`8.8G`) in `/dev/shm` → `>25G` free in `/dev/shm` to hold packed `v10` shards (`~2.2G`) + active Stage 2.5 resume state (`6.2G`).
   - Same `train_cublas.py` MXFP8 + Muon + packed-32K profile as `v9`, initialized from durable `/root/autodl-tmp/sft_ssp_v8v9_soup50_out/instinctv3_sft_ssp_v8v9_soup50_32k_1536.npz` (SHA-256 `cab4c999b4d7de00aa75e7634db6987352b3590d5d205e3d097f00d29cf788bd` verified at launch), with consolidation LR **`--learning_rate 5e-06 --lr_schedule cosine --lr_warmup_ratio 0.05 --lr_init_ratio 0.10 --lr_min_ratio 0.05`**, `--seed 20270102`, `--milestone_fracs 0.50`, `--save_weight instinctv3_sft_ssp_v10_s25_32k`, and `INSTINCT_THINK_STATS=1`.
   - Evaluate `p0500` and `final` under §3.3 rows 1–4 + `eval_base_suite.py` (verifying HumanEval, MBPP+, GSM8K, MMLU/IF retention alongside LCBv6 Medium/Hard lift!) before advancing to §4B 32K RLVR.

---

## SOP 4 — Conditional RLVR and OPD

### 4A. Completed 16K probe

Keep the [Stage 1 handoff and actual 16K settings](../2026-12-29-ssp-stage1-final/REPORT.md) for reference. Do not rerun the old 16K plan as a prerequisite. The new pilot must use a verified §3.3 winner.

### 4B. Conditional 32K RLVR experiments

**Pilot exception.** The [campaign log](../2026-12-27-v3-lcb60/CAMPAIGN_LOG.md) records the exploratory Stage 2 final trial before §3.3 confirmation. Use only `s2final_v2` for this comparison. Exclude the paused static-cache `s2final/P0` run. P0 and P1 completed 16 steps. P1 tests the sampler change. Require §3.3 confirmation and §4C review before P2 or further training.

Keep Stage 1 final and s32. Begin each arm from the same verified Stage 2 PTH with its native 32K sidecar, fresh optimizer state, and a unique save name, output directory and resume directory. The [length audit](../2026-12-30-ssp-rlvr-length/REPORT.md) found useful early shortening followed by declining coverage. Preserve difficult solves while improving completion. Never reward longer text for its own sake.

#### Compare one change at a time

| Arm | Trainer options to add to the common settings | Question |
|---|---|---|
| P0 | `--curriculum_mode mgpo --budget_mix 1,0,0` | What does the corrected trainer achieve with neutral budget weighting and no length shaping? |
| P1 | `--curriculum_mode frontier --budget_mix 1,0,0` | Does the new sampler increase useful groups per GPU-hour and maintain correctness? |
| P2 | `--curriculum_mode frontier --budget_mix 0.65,0.25,0.10 --replay_groups <P1_output>/rlvr_metrics.jsonl` | Does emphasizing rarer wins improve coverage on exactly P1's ordered problems and thinking modes? |

1. Run P0 first. Keep P1's pool, seed, rollout limits, group size, optimizer, schedule and evaluation identical. Problem order changes by design. Both use the same eligible-only reward centering and a unit multiplier. Omitting the budget option retains legacy centering.
2. Compare P1 step 8 with P0 step 8 and P1 step 16 with P0 step 16 on external latest175. Check each against Stage 2 final. The internal 103-task validation is diagnostic only. Require a complete review before P2. Prioritize greedy thinking and sampled pass@1, then coverage and cost. Defer P2 if P1 loses coverage without a compensating single-answer improvement or fails the direct floor. Label historical comparisons as observational.
3. P2 requires P1's complete, frozen 16-step metrics file. Keep a separate copy and record its SHA-256. Replay reads IDs and thinking flags only, resolved from the filtered training pool. It draws fresh answers and computes new rewards. It does not replay code or outcomes. The entropy controller can still change temperature and LR. Record the realized schedules. Never load benchmark tasks, validation records or the retired split into the curriculum.
4. Compare measured generated tokens, wall time and GPU-hours as well as steps. Four groups of 12 per step gives 48 attempts per step and 768 scheduled per arm. A step can yield zero updates. No automatic progression or simultaneous training jobs.

#### Launch from AutoDL only after the decision

Use the [remote launcher](../../../scripts/run_ssp_32k_rlvr.py) from `/root/autodl-tmp` with `/root/miniconda3/bin/python`. The launcher sets the Triton paths and WASI judge. `check` is CPU-only and does not select a champion or queue a job. The benchmark decision in §3.3 remains an operator check. The launcher enforces checkpoint identity and safe startup, not benchmark approval.

**Reference preflight for Stage 2 final.** Use a fresh check series. The temporary PTH is removed after checking. Verify free space first.

```bash
cd /root/autodl-tmp
/root/miniconda3/bin/python scripts/run_ssp_32k_rlvr.py check --series readiness_final --arm P0 --source final --sha256 d56cae833b31db9e06e5c7520959c337b70f5107f7337cfcc9e571c20dc8dd0f
```

**New series only, after approval** — set `SOURCE` to the selected `p0330`, `p0670` or `final`, `SHA` to the independently verified native NPZ SHA-256 and `SERIES` to a fresh ID. Use the same values for all three arms. Run the following commands individually. Review the check and confirm the GPU is idle before start.

```bash
/root/miniconda3/bin/python scripts/run_ssp_32k_rlvr.py check --series "${SERIES:?}" --arm P0 --source "${SOURCE:?}" --sha256 "${SHA:?}"
/root/miniconda3/bin/python scripts/run_ssp_32k_rlvr.py start --series "${SERIES:?}" --arm P0 --source "${SOURCE:?}" --sha256 "${SHA:?}"
```

- The monitor stays attached to the trainer after SSH disconnects. For P0 use `/root/miniconda3/bin/python scripts/run_ssp_32k_rlvr.py status --series "${SERIES:?}" --arm P0`. The same command accepts `pause` or `resume` in place of `status`. Pause waits for the current update, a fresh save, exit 42 and matching weights, full state and logged step. Resume requires the same manifest and a verified pause. Never use `start` to resume.
- Inspect `/root/autodl-tmp/ssp32_rlvr_out/<series>/<arm>/` for `train.log`, `command.json`, `run.json`, metrics, exit code and weights. Store full state in `/dev/shm/ssp32_<series>_<arm>_ckpt/` and follow §5.1 for durable backup. New runs require 30 GiB free in shared memory, resumes 16 GiB, plus 8–10 GiB on the data disk. Confirm free space again before changing arms. No automatic cleanup.
- After reviewing each completed arm, repeat the check and start pair for P1, then P2 if warranted. P2 freezes P1 metrics automatically. Keep prior manifests, exit records and metrics in place. P2 reuses the same initialization as P1.
- The 12 rollout slots fit a complete G=12 group in a 10 GiB paged KV budget (9.28 GiB at full length). The pilot still draws 48 attempts per step. This replaces the untested 32-slot start, which could need 24.75 GiB of KV alone. Policy updates use checkpointing level 2, eager trunk execution and 512-token LM-head chunks. A sequence above the 16K packing target occupies its own block. Inspect VRAM headroom, page pressure, successful long updates and step time before scaling. CPU checks cannot certify GPU memory or speed.

#### Common settings on the remote RTX 5090

Use `/root/miniconda3/bin/python -u trainer/train_code_rlvr.py` from `/root/autodl-tmp` with `PYTHONPATH=/root/miniconda3/lib/python3.12/site-packages:/root/instinct-runtime/venv/lib/python3.12/site-packages:/root/autodl-tmp`. Set `--init_weights`, `--config_path`, `--save_name`, `--save_dir` and `--ckpt_dir` explicitly for each arm. Verify hashes and confirm no other trainer or evaluator is active on the GPU. The launcher supplies these arguments automatically. The block documents the fresh-run recipe for review.

```text
--tokenizer_path ./model_v3 --steps 16 --seed 20261230 --from_resume 0
--train_data /root/autodl-tmp/dataset/instinctv3_rlvr_v4/code_train_preverified.jsonl
--val_data /root/autodl-tmp/dataset/instinctv3_rlvr_v4/code_val_verified.jsonl
--difficulties easy,medium,hard --val_difficulties all --platform_balance 1
--advantage_mode dapo_centered --strict_pass_gate 1 --skip_all_pass 1 --per_problem_norm 1
--pass_len_bonus 0 --length_norm_pos 0 --length_norm_neg 1 --overlong_penalty 0
--mask_truncated_nonloop 1 --neg_ratio 0.40
--fp32_master_weights 1 --optimizer adamw --lr 8e-7 --min_lr 3e-7 --weight_decay 0.01
--epsilon_low 0.20 --epsilon_high 0.28 --ppo_epochs 1 --ppo_minibatches 4
--problems_per_step 4 --num_generations 12 --min_informative_probs 0 --max_oversample_waves 0
--think_ratio 0.85 --temperature 0.90 --top_p 0.95 --top_k 0
--entropy_floor 0.22 --entropy_coef 0.005 --target_entropy 0.25
--max_new_tokens 28672 --max_total_len 32768 --rollout_batch_size 12 --pack_update_tokens 16384
--keep_kv_cache 1 --continuous_rollouts 1 --wasi_workers 12 --save_interval 8 --eval_interval 8
--kv_budget_gb 10 --check_interval 32 --grad_checkpoint 2 --compile_update 0 --lm_head_chunk_size 512
--skip_init_val 1 --val_temperature 0
```

The 16,177-row preverified file yields 11,339 labeled training problems after excluding unknown difficulty. The 103 validation problems are for smoke checks only. Verify long-trajectory memory headroom, KV preemptions and update lengths on the first step. On resume restore the same settings and plan with `--from_resume 1` and the matching full resume state. Avoid reusing metrics with duplicate steps. Review lower negative caps (0.20–0.30) separately after this comparison.

#### Interpret the optional policies

- **Frontier** draws a platform lane first (35% function/LeetCode, 30% AtCoder, 35% other). Within each lane it targets 10% retention (>70% observed pass rate), 25% consolidation (>30–70%), 40% frontier (>5–30%), 15% rare (>0–5%) and 10% unseen. Empty buckets favor unseen problems. Zero-hit problems are a fallback after unseen IDs in that lane are exhausted. The first wave is cold. With 12 attempts, one pass initially means 8.33%, so the rare bucket needs repeated observations. Log realized shares. Keep IDs distinct within each step.
- **Mixed budgets** use relative weights for k=1, 2, 5. For each mixed group, hold out one success and one failure and estimate the probability of k−1 failures without replacement from the remaining eligible draws. Combine the estimates with the budget probabilities and k, normalize to mean one across contributing groups, and apply the same factor to both signs before the negative cap. Fewer than six eligible draws in P2 give a neutral raw factor. A single contributing group always has normalized weight one. This is a weighting experiment on the existing shaped loss. It does not directly optimize greedy accuracy or guarantee a lift.
- **Resume and reproducibility** depend on the sampled problem history, RNG, entropy state, training-file hash, settings and any replay plan. Save the complete launch command and source hashes as well. See [policy code](../../../trainer/rlvr_policy.py) and [CPU tests](../../../tests/test_rlvr_policy.py).

### 4C. Review steps 8 and 16 before extending

Use §3.3 rows 1–3 and the §3.4 paired review at both checkpoints, with fresh tags, identical decoding geometry and the same starting-weight baseline. Use the three shortlisted checkpoints in the active queue for native 32K pass@5. Never compare the historical 5090 pass@5 draw directly against a new 5070 Ti result. Keep the winner by measured correctness and cost. Only extend a verified improvement.

- **Learning signal.** Compare raw mixed groups (`informative_probs`) and post-filter groups (`update_groups`) to `sampled_probs`. Report sums per GPU-hour, `selection_counts`, `budget_fallback_groups`, factor range and positive/negative token mass. The target of ≥60% raw mixed groups is exploratory. More mixed groups alone do not qualify a run.
- **Sampler coverage.** Count distinct problem IDs and the share taken by the two most frequent IDs in `group_plan`. Compare difficulty mix and long Medium/Hard successes at equal steps. Report training step time separately from end-to-end hours. Repeated groups can improve updates per hour without improving held-out correctness.
- **Reasoning.** Track `median_pass_think_tokens`, `median_mh_pass_think_tokens`, `mh_measured_passes`, `mh_thinking_passes_gt4096`, `unmeasured_thinking_passes`, `unclosed_or_no_code`, `timeouts` and entropy. Missing medians mean no measured success. Use held-out response text before the closing tag to compare median successful reasoning per shared Medium/Hard problem. Then take the median of candidate/reference ratios and report the number of shared tasks. Do not substitute training lengths for matched evaluation.
- **Overcompression warning.** Investigate a paired ratio below 0.70 together with falling Medium/Hard coverage or pass@5. Also inspect doubled timeouts, declining correct hits despite more code, or sustained entropy below 0.22. Shortening with preserved or better accuracy is acceptable. Inspect lost IDs and rerun borderline sampled comparisons with paired seed 43. If there are no shared M/H wins, record insufficient evidence and review coverage. At P0 step 8 the ratio is 0.615 on only two shared Medium/Hard wins, versus 0.981 on 25 shared wins overall. In the completed 16K sample the ratio was 1.163 over 13 shared Medium/Hard solves. The sampled results do not corroborate broad shortening. Inspect lost coverage and completion at step 16 before changing the loss.
- **Check for an early peak.** Compare step 16 with step 8 within each arm as well as comparing arms at each step. When greedy thinking falls, report gains, losses, missing programs and sampled recovery on the lost IDs. Keep the earlier checkpoint eligible. A direct gain or more updates per hour cannot by itself establish a thinking improvement.
- **Existing safeguards.** Review entropy below 0.14 for five consecutive steps, a pass@5 loss of four tasks, a LeetCode pass@5 loss of three, or a direct loss of four versus the best comparable earlier checkpoint. These are operator checks. Use §5.1 before any pause or rollback. Retain the latest full resume state and earlier peak. Keep s32’s 59/175 as a historical reference until remeasured on the 5090. The aspirational next result is ≥64/175 pass@5 and ≥44/175 greedy thinking with direct ≥36. Reserve promotion for §5.3.

### 4D. Phase 5 — Gate-Controlled Length-Balanced OPD vs High-`G` (`G=16`) RLVR Polish
Only consider this phase after a verified 32K RLVR improvement under §4C. If the pilot is held, defer both options.

- **OPD Gate:** Run `train_opd.py` (`--length_norm_pos 1 --length_norm_neg 1 --neg_ratio 0.85 --align_eos 0 --opd_weight 0.20 --rlvr_weight 1.0 --curriculum_mode mgpo`) **ONLY IF** `MiniCPM5-2B` (`75/175` greedy) still holds `>= +15` unique wins over our RLVR champion **AND** student `think` closure `>= 70%`; follow with a 20-step RLVR harvest.
- If the OPD criteria fail after that improvement, consider `G=16` `32K` FP32 RLVR polish (`~40–60` steps) from our peak RLVR checkpoint.

---

## SOP 5 — Safety, Save-and-Pause, Eval Integrity & Final Promotion

### 5.1 Verified save and pause

Never discard an unfinished optimizer update. Use the trainer's own `.pause_request` in the active checkpoint directory. For this native run the marker is `/dev/shm/sft_ssp_v6_32k_ckpt/.pause_request`. For RLVR or OPD use the active `--ckpt_dir`. Wait for the trainer's successful save message and exit 42. Verify the new matching step in weights and full resume metadata, including optimizer, scaler where applicable, RNG and cursor or sampler state. Native files use `.npz` and `_resume.npz`. RLVR uses `_stepXXXXX.pth` and `_resume.pth`. A milestone alone is insufficient. Copy volatile state to durable storage and verify SHA-256 before a job or machine switch. If saving fails, keep the process alive where possible and diagnose.

### 5.2 Infrastructure and verification

1. Before a new queue, check the remote GPU with `nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader`. If the check fails or a process is present, abort the new launch with exit 2. Confirm the previous queue has exited, since the GPU can briefly appear idle between jobs. Never benchmark on a GPU running training. Do not start a local fallback.
2. Follow [AGENTS.md](../../../AGENTS.md) Badcases 1 and 3 for SSH and remote runtimes. Use the checked Python/base64 route for multi-step commands. Match the runtime in `/root/instinct-runtime/run_remote_eval_p0p1.sh` with `PYTHONPATH=/root/miniconda3/lib/python3.12/site-packages:/root/instinct-runtime/venv/lib/python3.12/site-packages:/root/autodl-tmp` and `INSTINCT_JUDGE_BACKEND=wasi`. Preserve the §3.3 batches and keep local artifacts separate.
3. Check the active run signature, checkpoint and config SHA-256, tokenizer, GPU, BF16, paged MXFP8, mode, batch, seed, sampling settings, test6 hash, generation and response digests. On latest175 require 175 unique IDs, one slot per greedy task or exactly five slots 0–4 per sampled task with 875 total. Verify per-task hits against sample results and totals. The historical `Read-SspPassFive` helper assumes batch 48. Use the actual §3.3 batch when checking these runs.
4. Use distinct output prefixes for direct/greedy, sampled, seed, context and batch changes. Never use one T=0.6 draw to reject a checkpoint. Keep native and extrapolated context results separate. The [p0200 SOP](../2026-12-29-ssp-stage1-p0200/SOP.md) is historical.

### 5.3 Final Promotion Verification (Phase 6, Final `10h` Reserve)
Run the following release checks with the verified champion. Use `--split full` for full1055. Report greedy and sampled scores separately and include the 633/1,055 goal and direct floor.
1. **Locked Greedy (`T=0, seed=42`) `full1055`:** `nothink@4K` (floor **`>= 250/1,055`**), native `think@16K` (vs `s19` `293/1,055`), native `think@32K` (if `32K`-trained), and extrapolated `think@64K` YaRN (explicitly labeled as YaRN!).
2. **Separate sampled `T=0.6 full1055` comparison** (`think@16K` and `think@32K`, vs `s19` `322/1,055`) + **`latest175 pass@5`** (`16K` and `32K`, vs `s4c_v2 s08` `59/175`).
3. **Complete `eval_base_suite.py`:** `HumanEval`, `MBPP/+`, `GSM8K`, `MMLU`, `ARC-C`, `BoolQ`, `WikiText-2` (`2K–32K`), verifying `0` NaN/Inf and zero catastrophic forgetting.
4. **Deliverables:** Archive all `0/0/0/0` SHA-256 certificates (`audit_sft_ssp_v6_16k.json`, `audit_sft_ssp_v6_32k_clean.json`, `audit_rlvr_v4.json`), write `FINAL_REPORT.md`, update `CAMPAIGN_LOG.md` & `AGENTS.md`, and write `walkthrough.md`. Keep a clean release ready for `origin/feat/jax-optimized`. Publish only when authorized.
