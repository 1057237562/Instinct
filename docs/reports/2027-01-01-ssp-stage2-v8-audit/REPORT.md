# Stage 2 v8 independent audit

1 January 2027 · Instinct V3 1.038B · [Evidence](evidence.json) · [v8 sample and row locators](v8_sample.csv) · [v6 comparison sample](v6_sample.csv)

**Decision — keep the current training run. Prepare a targeted replacement before another Stage 2 run.** The packed corpus is intact. The builder reduced identical replay and concentrated less training on long traces. It still admits contradictory examples and incorrect solutions, especially in synthetic rStar problems. Retain Stage 1 final, v8 p0500 and v8 final for evaluation. Neither checkpoint quality nor the cause of the old model’s loops can be established from a dataset audit alone.

## What changed after pruning

Computed from final JSONL and provenance, with the earlier clean Stage 2 as the comparison. Percentages use the builder’s per-record token estimates. “Long” means competitive programming with over 8,500 reasoning tokens, regardless of algorithmic difficulty.

| Measure | v6 clean | v8 final |
|---|---:|---:|
| Rows | 436,666 | 433,680 |
| Distinct problem hashes including general anchors | 346,143 | 384,465 |
| Distinct competitive thinking problem hashes | 148,489 | 128,637 |
| Estimated tokens | 1,464.20M | 931.35M |
| Exact Stage 1 record replay, by token weight | 64.38% | 19.70% |
| Long reasoning records, by token weight | 57.37% | 35.75% |
| Competitive thinking rows below 0.75 tail diversity | 15,499 | 0 |
| Competitive thinking rows with ≥10 restart markers | 26,264 / 183,160 (14.3%) | 32,516 / 140,670 (23.1%) |

The [launch report](../2027-01-01-ssp-stage2-v8-fixed/REPORT.md) mixes pre-prune and post-prune values. The final count increased by 38,322 problem hashes over v6, while the number of distinct competitive thinking problems fell by 19,852. The build report lists 434,012 rows before 332 removals. It reports 76,492 sibling-filter drops versus 56,304 in the narrative.

### Novelty and difficulty

- **80.30%** of token weight comes from records whose full JSONL bytes differ from Stage 1. Only **42.63%** comes from previously absent problem hashes. A second check using the final user question, stripping common wrappers and folding whitespace, gives **41.69%** new prompt tokens. Neither measure establishes semantic novelty.
- Of 753.36M competitive thinking tokens, 282.14M are on new problem hashes. Only 14.89M are both new by that measure and labeled Medium through Hard. Difficulty is missing on 608.47M tokens, so this is a lower bound on known coverage.
- Of 332.93M long tokens, 206.18M (61.9%) lack an external difficulty label. Function-call examples account for 9.85% of long tokens, including 5.49% in the extreme lane. The code targets 28% and 25% respectively in the long and extreme lanes, with fallback when supply runs out.
- The rate claim of fewer than 2.5 restart markers per 1,000 reasoning tokens does not hold. 22,294 competitive thinking rows exceed it. The [builder](../../../scripts/data_builder/compcode_builder/examples/sft_ssp_v8.rs#L923) uses absolute limits of 8, 12, 18, 24 and 30. Phrases such as “counterexample” are proxies and can reflect legitimate reasoning. The zero low-diversity count uses the builder’s last-1,024-word metric. It cannot establish loop-free generation.

## What execution checks establish

The retained pass records in the v8 log alone cover 18,357 payloads. Combining the two prior caches loaded by the builder and deduplicating by SHA-256 yields **20,434** retained payloads against 15,587 test IDs. I matched the code hashes, allowing the extractor’s single final newline, and the test suite hash. No cached failed or timed-out payload survived. The original 19,482 count describes a different accounting scope. It is not a corpus-wide execution guarantee.

| Scope | Rows with saved passing verdicts | Token coverage |
|---|---:|---:|
| All records | 20,434 / 433,680 (4.71%) | 36.48M / 931.35M (3.92%) |
| Competitive thinking | 2,314 / 140,670 (1.64%) | 20.00M / 753.36M (2.65%) |
| Extreme lane | 600 / 6,592 (9.10%) | 12.60M / 135.15M (9.32%) |
| Synthetic rStar above 8,500 reasoning tokens | 0 / 9,824 | 0 / 118.00M |

These are retrievable local receipts. Some sources supply their own quality evidence. The [source ranking](../../../scripts/data_builder/compcode_builder/examples/sft_ssp_v8.rs#L964) grants tier 1 to UltraData OCR-2 by source name. It does not check a per-row perfect pass rate there. The 61 extreme OCR-1 exceptions do have passing receipts. The 9,824 long synthetic rStar rows are all unrated, and carry 12.67% of the total token budget.

## Independent execution audit

I extracted numeric standard-input examples with single integer outputs from prompts, excluding rows in the three verdict files. For each corpus I selected 120 per reasoning lane by SHA-256 of the seed 20270101 and payload digest. I ran each final Python solution in the repository’s WASI judge with a three-second timeout. No generated code ran on the host. The CSVs identify the source shard and one-based line without copying training text. A pass requires all extracted examples to agree.

| Reasoning lane | v6 passes / 120 | v8 passes / 120 |
|---|---:|---:|
| ≤2.2K | 116 | 112 |
| 2.2–4.5K | 103 | 101 |
| 4.5–8.5K | 91 | 82 |
| 8.5–14.5K | 76 | 75 |
| 14.5–26K in v8, original extreme lane in v6 | 80 | 86 |
| **Total** | **466/600** | **456/600** |

V8 had 141 failures and three timeouts. A second run with alternate whitespace handling reproduced all 141 failures. One timeout passed. This is an **example-consistency screen**, with equal counts per lane, different source mixes and 13 overlapping payloads between samples. It excludes function tasks and most prompts. The ten-pass gap cannot establish a corpus-wide regression. Agreement with a few examples cannot prove general correctness.

The clearest risk is concentrated in the long synthetic rStar subset. Of 95 sampled problems, **25 passed, 69 failed, one timed out**. Among the other 145 long examples, 136 passed. Differences in task type, selection and example quality prevent a causal comparison. Do not extrapolate the sample percentage to all 118M tokens.

Three checks illustrate why failed rows need review.

- **Incorrect program** — `part-00.jsonl`, line 2548. The box-nesting code can reuse a box in two pairs. For three boxes sized 1, 3 and 9, at most one pair is legal. A separate WASI counterexample confirmed it prints 1 visible box when 2 are required.
- **Incorrect expected output** — `part-58.jsonl`, line 1233. The heights 4, 5, 6, 5, 4 already mirror perfectly. The prompt expects one edit. The supplied solution correctly returns zero.
- **Inconsistent arithmetic** — `part-66.jsonl`, line 3118. Adjacent XORs for 1, 2, 4, 8, 16 sum to 45. The example expects 20. Discarding the program solely because of this mismatch would remove correct code.

## Integrity checks

- The [Rust scan](../../../scripts/data_builder/compcode_builder/examples/audit_ssp_transfer.rs) read all Stage 1, v6 and v8 JSONL shards. All 433,680 v8 SHA-256 values and replay flags agreed. The 26,873 duplicate rows beyond first occurrences were confined to identity anchors. The six-row cap held for coding problems touched by v8. It does not apply to repeated identity anchors.
- Recomputed the 16 local packed shard hashes against the launch certificate. The remote manifest still matched. Checked all 30,023 blocks, 433,680 segments, 925,803,512 valid tokens and 782,507,729 supervised tokens. No supervised padding, empty thinking markers or segments without supervision. All segment boundaries passed. 5,726 segments exceeded 16,384 tokens. Matching counts and boundaries are not a full re-tokenization comparison.
- Rechecked 323,326 extracted coding programs with Python parsing, compilation and static import checks. All passed. These checks cannot prove runtime correctness.
- Re-ran the [LCB certificate](../../../scripts/data_builder/certify_sft_lcbv6.py) on all documents with zero exact, prefix or filtered prose matches. The supplementary packed decode sample covered 228 documents. A separate normalized exact and 200-character prefix check on the coding prompts found no hits among 103 active validation tasks or 78 repair holdouts. The retired 200-task split still has 54 exact and 104 prefix IDs overlapping. Keep it retired.
- Training log closure measures the supplied target format. Measure inference closure separately. No trainer, checkpoint, remote file, source corpus or staged change was modified during the audit.

## Decision and next experiment

1. Finish the current run while preserving the halfway checkpoint. Once the remote GPU is idle, compare Stage 1 final, v8 p0500 and v8 final at 4K direct, 16K greedy and 16K sampled on the same 5090. Use batch 64/48, seed 42, and seed 43 to confirm close sampled decisions. Track Medium/Hard retention, wrong programs and missing code separately. Require the [SOP](../2026-12-29-ssp-stage1-to-rlvr/SOP.md) checks before promotion.
2. For the next build, quarantine the long synthetic rStar pool pending tests. Screen every available example, independently validate the expected output when possible and require stronger tests before restoring a disputed row. Expand coverage of function-call tasks. Preserve legitimate long solutions with verified correctness. Track new problem hashes and changed solutions separately.
3. Compare a replacement slice with a matched-token v8 control from the same Stage 1 initialization. Use identical schedules and do not train on benchmark answers. If v8 wins on held-out results, retain that checkpoint and avoid a full rerun. If it loses, test this isolated repair before committing to another full Stage 2.
