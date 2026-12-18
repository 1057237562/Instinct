# Instinct V3 | A 3B-token CPT redesign for LiveCodeBench v6

**Decision.** Start the comparison from the completed Stage 2 step 732,376. The strongest use of new data would be **675M tokens of verified contest solutions and 375M of execution and repair**. These 1.05B tokens still need sourcing or creation and verification. An exact, fully local 3B-token selection is available as a control. Neither recipe has a measured LCB score.

## What the target requires

I use greedy thinking pass@1 on all 1,055 release_v6 tasks after an identical SFT probe, with 8,192 context tokens, seed 42 and the same extraction and WASI limits across checkpoints. Report no-think at 4,096 separately. The [step 690k probe](../2026-12-18-v3-stage2-decay-and-probe-eval/REPORT.md) is the closest historical comparison. The final Stage 2 and CPT step 147,000 pair have no matched LCB probe in this workspace.

| Historical result | Easy | Medium | Hard | Overall |
|---|---:|---:|---:|---:|
| Tasks | 322 | 383 | 350 | 1,055 |
| Thinking, solved | 167 | 50 | 4 | 221 (20.95%) |
| Thinking, no code | 49 | 186 | 235 | 470 |
| No-think, solved | 139 | 35 | 2 | 176 (16.68%) |
| Either mode solved | 196 | 69 | 5 | 270 (25.59%) |
| One illustrative path to 60% | 290 | 250 | 93 | 633 |

The gap is **412 additional passes**. Even perfect solutions on the 585 responses with code would reach only 55.45%. No-think produced code 1,036 times and still failed most tests. The design addresses both short, complete solutions and algorithm correctness. The two-mode union uses two attempts. The latest-175 score is a different slice, where 60% means 105 passes.

## How much is actually unused

I scanned 618 local cleaned shards and compared their records with the **actual assembled** 45,976,231 Stage 1 and 7,802,803 Stage 2 rows. I indexed all 2,608,361 records in the original CPT corpus separately. That excludes even its unconsumed tail from the strict selection. I processed six previously unprocessed local rStar shards with the existing Rust builder. This covers the eligible V3 Python, math and language caches and all 35 local rStar source shards. Older non-V3 corpora, raw downloads, non-Python code and catalog-only shards do not contribute to supply.

| Cumulative filter | Remaining rows | Remaining tokens |
|---|---:|---:|
| Candidate records before deduplication | 50,969,218 | 53,587,567,885 |
| After Stage 1 + Stage 2, family exclusions and internal deduplication | 9,826,263 | 10,884,266,016 |
| Also excluding the entire old CPT corpus | 7,999,774 | 8,864,800,469 |
| Also excluding matched SFT, RLVR and OCR question-bank prompts | 7,947,918 | 8,839,364,418 |
| Local recipe categories and length filters, after the known overlap exclusion | — | 6,131,106,812 |
| Selected and rechecked | 2,615,614 | 3,000,000,000 |

These are whole-record token volumes, using stored model_v3 counts with boundaries. Among the 10.884B, **4.301B** have a question key or prompt proxy. Among the 8.839B strict candidates, **2.851B** have such a key and **5.988B** are document-level deduplicated. The local selection contains **1.353B** keyed or proxy-keyed tokens. No estimate here counts distinct vocabulary entries or establishes semantic novelty.

| Source, millions of tokens | After Stage 1 + 2 | Strict remainder |
|---|---:|---:|
| UltraData L3 Python, including the old trace and long pools | 2,270.39 | 1,261.53 |
| UltraData L2 Python | 1,106.11 | 1,106.11 |
| rStar, seed and synthetic | 1.682 | 0.474 |
| OpenCodeReasoning 1 + 2 | 3.345 | 0 |
| Codeforces editorial / CoT | 0.018 | 0.016 |
| KodCode | 111.55 | 51.31 |
| CommitPackFT | 22.90 | 0 |
| Math | 5,083.62 | 4,615.27 |
| English | 958.66 | 598.66 |
| Chinese | 1,326.00 | 1,206.00 |

**The contest bottleneck is real.** Matching the original rStar parents removed 145,739 synthetic rows (758.14M tokens) before internal deduplication. Only 101 rStar records remained after all reserves. Synthetic files lack pass flags. The surviving KodCode format is excluded. In a separate prompt comparison, 16,123 of 16,188 distinct TACO prompts and 10,329 of 12,559 CodeContests descriptions matched the OCR bank. I kept these raw pools out of the counts. The remaining descriptions still need cross-stage checks, verified solutions and split controls.

## Partitions

All amounts are **millions of V3 tokens**. The two columns are separate 3B options. [Editable quotas](../../../scripts/data_builder/v3_cpt_v2_mix.json) include the per-source subdivisions.

| Training content | Local control | LCB target | Target share |
|---|---:|---:|---:|
| New verified standard-input/output problems | 0 | 405 | 13.5% |
| New verified function and class problems | 0 | 270 | 9% |
| Executed state or output prediction | 0 | 225 | 7.5% |
| Verified bug repair with a failing example | 0 | 150 | 5% |
| Algorithm-marked Python | 280 | 240 | 8% |
| Python with test or doctest signals | 190 | 90 | 3% |
| Python function examples | 540 | 390 | 13% |
| Python source files | 660 | 300 | 10% |
| Longer Python records | 30 | 30 | 1% |
| Discrete math candidates | 510 | 390 | 13% |
| Other NuminaMath and math exercises | 340 | 150 | 5% |
| English education, Wikipedia and Cosmopedia | 360 | 270 | 9% |
| Chinese retention | 90 | 90 | 3% |
| **Total** | **3,000** | **3,000** | **100%** |

The target spends 70% on code. It reallocates 650M from general Python, 310M from math and 90M from English to the new verified partitions. The 60/40 contest interface split approximates the mix of standard-input and function tasks. I would start the 675M contest allocation with 20% easy, 55% medium and 25% hard by token count, then adjust on a held-out development set. The historical medium pass rate was 13.1%. Difficulty labels and quality need independent checks.

### Acceptance rules for the 1.05B gap

- Require a normalized problem key and parent ID wherever available. Start with a single selected record per family across the four new partitions. Keep a disjoint private development set by parent. Do not count variants as additional fresh problems. At 2,000 tokens per record this allocation needs about 525,000 fresh families. Reduce the quota or replenish the sources if supply falls short.
- Verify solutions against independent tests, including edge cases and large cases, in an isolated judge. For direct completion, put implementation immediately after the signature or docstring. Keep test harnesses separate. For reasoning, use concise explanations covering the invariant, complexity and boundary cases, then a complete solution. Prefer 1–4K total tokens and reject incomplete or looping answers.
- Derive trace targets from actual executions. Require concrete input and expected state/output pairs. For repairs, require a reproducible failing case and a patch that passes it and the regression suite. Ordinary assertions and upstream metadata do not establish execution.
- Keep the primary LCB test split for locked evaluations. Compare the original data, the local control and the verified mix on the same 300M-token budget, optimizer schedule and 33.1M-token Python SFT probe. Pick the mixture on independent problems using execution pass rate, code completion rate, and medium/hard accuracy. Monitor both HumanEval extractors, both GSM8K prompts, MMLU and long-context perplexity. A 60% result requires a measured end-to-end run.

## Audit boundaries and reproduction

The [Rust audit](../../../scripts/data_builder/v3_wsd_builder/examples/cpt_pool.rs) uses full-document IDs, source-scoped IDs where available, and lowercased, whitespace-insensitive question text before starter, analysis, editorial or solution sections. Digits and operators are retained. rStar synthetic records link to their seed question by source row. Free-form L3 uses a first substantive line of at least 48 bytes as a prompt proxy. Unstructured material falls back to document identity. These checks can miss paraphrases or merge distinct questions with identical introductions. Source attribution follows the first surviving record in manifest order.

Stage 1 contains 693,010 OpenCodeReasoning rows with missing question text. The conservative reserve excludes matches to the local OCR bank and the recipe assigns zero to both OCR components. This cannot reconstruct missing provenance. Algorithm, test and discrete-math labels are lexical filters. Tests were not executed for the local control. The six newly processed shards retained 69,735 records and 145,368,975 tokens before cross-stage filtering.

The [selector](../../../scripts/data_builder/v3_cpt_v2_plan.py) takes whole records in stable text-ID order and fills each quota exactly. Ordinary rows are 256–4,096 tokens. Longer Python rows are 4,097–16,384. The [source audit](../../../scripts/data_builder/v3_wsd_builder/examples/cpt_review.rs) read the selected rows back from 50 compressed shards and recomputed text fingerprints. It verified 98,971 retained pre-sanitization IDs against original backups. One initial 13-word match with LCB 3224 was excluded, then the complete reservation was checked again. The final set has zero matches under the V3 filter, which exempts 1,628 common 13-grams. All 2,916 holdouts, including all 1,055 LCB tasks, passed its self-test. The separate expanded SFT holdout file missed four MMLU and 23 CRUXEval cases in its self-test. That extended suite is outside the final clearance.

The selection is a **source-row manifest** in file order. Global shuffling, identity review, final V3 retokenization and packing are still required for a training release. No training or upload was performed.

Local results under `dataset/v3_wsd_50b/cpt_v2_inventory/final/` include `pool.json`, `capacity.json`, `source_capacity.csv`, and `local_v2/{selection.tsv,reservation.json,by_shard.csv,review.json}`. The TSV fields `file` and `line` are zero-based. The selection SHA-256 is `d9316b4850004ed9581c344e9ad3b037e8115475605ce172070e7afba74de7fe`.

To reproduce with the same local data, run from the repository root with Rust, Python and Polars 1.42.0. Use a fresh work directory and copy only the audited pool manifest into it. If needed, the extra rStar jobs are described in `dataset/v3_wsd_50b/cpt_v2_inventory/jobs.json`. The assembler and trainers do not read the selection TSV directly.

```powershell
$env:RAYON_NUM_THREADS = '12'
$env:POLARS_MAX_THREADS = '10'
$project = 'scripts/data_builder/v3_wsd_builder'
$bin = "$project/target/release/examples"
$root = 'dataset/v3_wsd_50b/cpt_v2_inventory'
$work = "$root/recheck"
New-Item -ItemType Directory -Path $work -ErrorAction Stop
Copy-Item -LiteralPath "$root/final/pool.json" -Destination $work
cargo build --locked --release --manifest-path "$project/Cargo.toml" --examples
& "$bin/cpt_pool.exe" index dataset/pretrain_v3_wsd_stable_40b.parquet "$work/s1.idx"
& "$bin/cpt_pool.exe" index dataset/pretrain_v3_wsd_decay_16k_v2.parquet "$work/decay.idx"
& "$bin/cpt_pool.exe" index dataset/pretrain_v3_cpt_algo_3b.parquet "$work/old.idx"
& "$bin/cpt_pool.exe" audit $work capacity
python scripts/data_builder/v3_cpt_v2_plan.py $work "$work/local_v2"
& "$bin/cpt_review.exe" "$work/pool.json" "$work/local_v2/selection.tsv" dataset/v3_wsd_50b/holdouts_v3.jsonl "$work/local_v2/review.json"
```
