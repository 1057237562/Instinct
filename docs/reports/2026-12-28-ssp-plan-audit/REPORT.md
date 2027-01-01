# Instinct V3 SSP implementation audit

28 December 2026 · checkout `6c668af` · [plan under review](../../../implementation_plan.md) · [per-problem evidence](validation_overlap.json)

**Decision — keep Stage 1 running, replace the validation split, and hold Stage 2 promotion.** The 16K run is useful as an experiment. The current artifacts do not support reporting the planned independent validation result, the advertised data mixture or a seven-day forecast at the planned volume. This audit made no changes to the live run, weights or corpora.

## P0 — The proposed independent evaluation is already exposed

[Plan lines 95–99](../../../implementation_plan.md#L95) promise 200 held-out problems. [The v4 builder](../../../scripts/data_builder/compcode_builder/examples/build_rlvr_v4_pool.rs#L705) selects those problems from the assembled RLVR pool. All 200 IDs were in v3 training, and none remains by ID in v4 training. [The SFT builder](../../../scripts/data_builder/compcode_builder/examples/sft_ssp_v6.rs#L98) excludes the old 103-task validation file. The new split was never isolated from the two SSP stages.

| Distinct validation problems | Stage 1 | Stage 2 | Either |
|---|---:|---:|---:|
| Verbatim user message, confirmed in packed tokens | 47 | 42 | 47 |
| Same normalized body, including verbatim | 136 | 123 | 137 |
| Including additional prefix-only candidates | 147 | 137 | 148 |

The step-30,000 saved cursor included **51 verbatim occurrences across 31 validation problems**. The same 47 verbatim problems occur 311 times in Stage 1 and 202 times in Stage 2. Removing examples from the future 32K corpus alone cannot restore independence. This finding concerns the internal validation set. It does not demonstrate LCBv6 leakage.

**Action.** Retire this split from selection and label any results as diagnostics. Freeze fresh source families outside the union of both SFT corpora, historical RLVR/OPD training and replay, validation files and benchmark holdouts. Recheck normalized bodies, IDs, function signatures, test fingerprints and near matches across all of them. Use a separate unseen confirmation set. The 52 remaining cases are unscreened for other forms of exposure.

## P0 — The trainer scores only half of the proposed gate

[train_code_rlvr.py line 1203](../../../trainer/train_code_rlvr.py#L1203) slices validation to the first 100 after difficulty filtering. The [builder sorts by ID](../../../scripts/data_builder/compcode_builder/examples/build_rlvr_v4_pool.rs#L782). With the specified v4 file and no validation filter, those 100 are 42 LeetCode, 14 AtCoder, 44 Codeforces and 20 Easy, 34 Medium, 46 Hard. Of those, 59 match Stage 1 by body. The full intended counts are 70/60/70 and 40/80/80.

**Action.** If preserving trainer code, run a separate all-row scorer over the new set and require every unique ID and denominator before promotion. Two disjoint 100-task shards with aggregated per-ID outcomes also work. Treat the built-in value as a smoke test only.

## P1 — The shipped experiment differs from the design

| Measure | Planned | Observed |
|---|---:|---:|
| 16K valid tokens | 4.500B | 3,108,355,996 |
| 32K valid tokens | 1.500B | 1,479,711,116 |
| Total valid / supervised | 6.000B valid | 4,588,067,112 / 3,955,966,728 |
| Per-problem solution cap | 3 | 10 per stage, up to 20 combined |
| Function-call share of competitive/replay tokens | 35% | 32.51% / 26.89% |
| RLVR training pool | 35,000+ verified | 24,316 total, 16,177 marked WASI-preverified |

- **Supply.** [16K](../../../dataset/instinctv3_sft_ssp_v6_16k/native_packed_16k/packing.report.json) and [32K](../../../dataset/instinctv3_sft_ssp_v6_32k/native_packed_32k/packing.report.json) report 190,975 and 46,577 blocks, zero discarded overlength rows and zero supervised empty-think blocks. Accept the smaller volume explicitly. Do not repeat the corpus to fill the nominal budget.
- **Diversity.** [The selector passes a cap of 10](../../../scripts/data_builder/compcode_builder/examples/sft_ssp_v6.rs#L3135). The provenance scan found 47,668 and 25,922 competitive/replay hashes with more than three rows, 58,528 across stages. Rows sharing a problem hash can use the same algorithm. Apply any future cap across both stages. The reported function share includes non-LeetCode function tasks. [Platform balancing](../../../trainer/train_code_rlvr.py#L1303) likewise groups all function tasks with LeetCode and all other standard-input tasks except AtCoder together. It does not implement the proposed exact platform or 45/45/10 difficulty quotas.
- **Verification.** [The v4 report](../../../dataset/instinctv3_rlvr_v4/build.report.json) records 133 additions before the final purge. 8,139 retained training rows have a false preverification flag. This means unverified, not failed. Verify references or segregate these rows. Python AST checks on SFT code establish syntax only. The [rStar seed path](../../../scripts/data_builder/compcode_builder/examples/sft_ssp_v6.rs#L1137) checks the pass flag, while [the synthetic branch](../../../scripts/data_builder/compcode_builder/examples/sft_ssp_v6.rs#L1199) has different admission rules. Separate execution receipts from source claims and syntax checks.
- **Repetition.** Under the [evaluator's digit-normalized five-gram definition](../../../scripts/eval_lcbv6.py#L100), 41,118 of 620,375 and 14,068 of 172,511 nonempty competitive/replay reasoning turns fall below 0.75. This contradicts the literal threshold in line 87. It does not mean each such solution loops. The [builder](../../../scripts/data_builder/compcode_builder/examples/sft_ssp_v6.rs#L1032) uses a different metric for long traces. Predeclare one measure and review false positives before filtering.
- **Provenance.** The public-only rule in line 10 conflicts with line 83. The two stages contain 13.87M and 4.91M source-estimated tokens from archived on-policy traces. Explicitly allow audited replay or treat this run as a mixed-source experiment. The [16K certificate](../2026-12-27-v3-lcb60/audits/audit_sft_ssp_v6_16k.json) and [32K certificate](../2026-12-27-v3-lcb60/audits/audit_sft_ssp_v6_32k.json) pass their LCB checks. [Their verdict](../../../scripts/data_builder/certify_sft_lcbv6.py#L348) uses exact, prefix, filtered prose and sampled format checks. It does not certify v4 independence, solution correctness or full-row formatting. The 18,299 holdouts already include the 1,055 LCBv6 tasks.

## P1 — Rebase execution and evaluation on the running job

The remote log showed Stage 1 running from native m30 at 30,432 / 190,975 microbatches on 28 December at about 18:54 host time. The launcher verifies the NPZ starting with `af140a6ac36c`; the [CPT audit](../2026-12-28-v3-cpt-pass5-audit/REPORT.md) identifies the evaluated checkpoint by a different artifact hash. I verified both file hashes locally and compared the converted NPZ against the PTH on CPU. All 355 tensors matched in name, dtype and value. The m30 handoff checks out.

- The launcher uses batch 1, accumulation 8, BF16/MXFP8, Muon mantissa, FP32 momentum, one epoch and fractions 20/40/60/80%. [Milestones](../../../trainer/train_cublas.py#L728) fall at update boundaries, expected microsteps **38,200 / 76,392 / 114,592 / 152,784**, followed by the final model. The first corresponds to roughly 0.62B valid tokens. Use actual counters. Budget the evaluation delay after each exported milestone.
- Use the live launcher as the template. [Native profile validation](../../../model/dense_cublas/training_profile.py#L26) requires explicit packing, precision, buckets, optimizer and attention settings. [The packing CLI](../../../scripts/data_builder/pack_v3_sft_16k.py#L453) already supports `--max-length`. For RLVR, [the parser](../../../trainer/train_code_rlvr.py#L1042) defaults to a legacy dataset, Easy/Medium, G=8, 2,048 new tokens, 3,584 total and `rft_balanced`. Explicitly set both v4 paths, difficulties, G, lengths, shaping, `--advantage_mode dapo_centered` if intended, and distinct output directories. Convert native NPZ to PTH with [the converter](../../../scripts/convert_cublas_checkpoint.py) for [RLVR initialization](../../../trainer/train_code_rlvr.py#L1131).
- [The evaluator](../../../scripts/eval_lcbv6.py#L644) requires a config supporting the requested context. A 16K sidecar will fail a 32K request. Use 16K as the fixed comparison, separate 32K native from extrapolated 32K and 64K YaRN. Pin and record config, tokenizer, batch, hardware and hashes. Use fresh output directories. [The reuse signature](../../../scripts/eval_lcbv6.py#L1204) lacks the config digest and batch size.
- The 168-hour sum has no contingency. A historical s08 run on the 5070 Ti used about 69 minutes for 16K pass@5 generation alone (BF16, batch 48, T=0.6, 875 draws). The 5090 s08 16K full single draw took about 30 minutes (BF16, batch 64). These are archived end-to-end generation fields with no separate warmup window. They do not measure 32K/64K throughput. Budget transfers, grading and the final decision window independently. Before deleting any remote artifacts, verify durable full-state backups. The current 8.1 GiB resume NPZ is on volatile shared memory.

## Selection recommendation

Use the first milestone to check the pipeline and assess trends against a clean development set. For every candidate gate, use latest175 greedy 4K no-think and 16K think with seed 42 plus five samples at T=0.6 with k=1,5. Keep the proposed 68/175 pass@5 as an **engineering threshold** only. Require paired greedy and Medium/Hard non-regression and track platform losses. Report the full 1,055 before promotion, including the 250/1,055 no-think floor. Keep the original 60% objective at 633/1,055 greedy. A 38% minimum needs 401/1,055.

The [campaign log](../2026-12-27-v3-lcb60/CAMPAIGN_LOG.md) and local metrics show s19 at **293/1,055 greedy**, 322/1,055 for one sampled draw and 58/175 pass@5. The newer s4c_v2 s08 reached 59/175 pass@5 but 41/175 greedy versus 43 for s19. These runs have different hardware or batching in some comparisons. A one-task sampled lead cannot establish a new greedy champion.

The base-model audit measures HumanEval/MBPP+, so m30 is a hypothesis for LCB transfer. The prior [budget16k_v5 build](../../../dataset/instinctv3_sft_budget16k_v5/build.report.json) already contains 85.03M tokens tagged rStar-Coder via UltraData. The new direct ingestion is a source change. The [rStar-Coder paper, Table 2 and surrounding text](https://arxiv.org/pdf/2505.21297#page=8) compares Qwen2.5-Coder-1.5B at 6.5% with rStar at 40.1% on v5. The 16.9% score belongs to another model. [VibeThinker §3.4](https://arxiv.org/pdf/2511.06221#page=6) weights the optimization objective. [This repo's MGPO option](../../../trainer/train_code_rlvr.py#L621) weights sampling. Neither paper establishes a score forecast for this run.

## Scope and reproducibility

The CPU scan joined all 1,685,099 JSONL rows with their provenance, using 16 active Rust workers. It compared user messages verbatim and after removing the standard question and format wrappers, lowercasing and collapsing whitespace. A 220-character prefix alone counts as a review candidate. The per-problem file records one example per match type and stage. Competitive/replay statistics use `compcode_*` lanes and teacher ID 0, excluding unrelated anchors. The packed check verified all 48 local shard hashes and searched the Arrow input token buffers for the complete framed user messages with model_v3. All 32 remote Stage 1 shards matched the certificate. The reconstructed permutation hash matched the saved remote order before applying the 30,000-block cursor. No GPU benchmark, data rewrite, publication or trainer state change was performed.
