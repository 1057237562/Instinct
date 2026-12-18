# CPT v2 investigation | 19 December 2026

**The active checkpoint is reading the correct data.** The main risk for LiveCodeBench is the shortage of verified problem-solving practice. The main risk for 16K retention is how little training reaches late positions with uninterrupted context.

## Which version is active

The remote watcher recorded a fresh start from the completed Stage 2 checkpoint at step 732,376, with the expected SHA-256. The previous CPT and first v2 run both reported verified full-state pauses (steps 168,024 and 15,180, exit 42). The live run uses `pretrain_v3_cpt_v2_16k_3b_xz`. The latest local balanced selection is a separate candidate. I used the completed assembly report for the live mix because the current recipe file now describes the balanced candidate.

At 01:57 CST the active trainer had reached 12,168 of 183,116 microsteps. I verified the step 12,000 resume metadata, optimizer entries and cursor [0, 196596000]. Its data fingerprint matched the local manifest. All six remote compressed SHA-256 checks passed. Local decoding verified all six raw hashes, token IDs within the 24,576-item vocabulary, and all 2,320,103 BOS and EOS locations against the Parquet record boundaries. The 3B-token build reports zero Stage 1 and Stage 2 matches under the recorded document, problem and alias audit. This cannot guarantee semantic uniqueness.

The first 971 reported losses were finite. Their mean was 0.970. Windows at least half Python averaged 0.887 (642 observations) and windows at least half long math averaged 1.108 (45 observations). Each report samples a microbatch. The values reflect the content mix and cannot establish held-out performance.

## How much long context the model sees

The 16,384-token XZ reader advances by 16,383 tokens. Packed attention isolates records and starts positions over at record and physical window boundaries. The counts below measure positions with at least the indicated number of preceding tokens in the same continuous document segment. A long document's early tokens contribute to the document budget, but do not yet have long context.

| Metric | First v2 | Live 16K v2 | Balanced candidate, iteration 2 |
|---|---:|---:|---:|
| Tokens in records over 4,096 | 30M | 430M | 540M |
| Python within those records | 30M | 60M | 290M |
| Positions at 8,192+ | 0.526M | 20.011M | ~20.884M |
| Python positions at 8,192+ | 0.526M | 3.749M | ~10.220M |
| Positions at 12,288+ | 0.046M | 1.644M | ~1.692M |
| Positions at 15,360+ | 336 | 17,183 | ~20,579 |

The live 8K share is **0.667%**. The Stage 2 reference on the same basis was **4.17%**. Of 64,834 live records longer than 4K, 26,189 straddle windows. Math supplies 300M of the 430M long-record tokens, including 200.74M from FineMath. Before window cuts, even perfectly preserving all live documents could yield at most 39.46M positions at 8K, or 1.32%. That limits training coverage. A long-context evaluation would determine whether capability has regressed.

The candidate estimates assume uniform random starting offsets with the same loader. For each document of length L at threshold T, the expectation is max(0, L − T) × (16,384 − T) / 16,383. Exclude any unconsumed final tail when checking a completed shuffle. The proposed balance improves Python exposure materially while barely changing total exposure above 8K. Prioritize self-contained 12–16K Python and problem-solving documents and reduce splitting. Check late-position counts on the final order.

## Task fit and formatting

- The live selection spends 1.70B on Python, 850M on math and 450M on general language. Python comes from UltraData L2/L3. Algorithm tags are lexical. There is no dedicated independently judged contest, state-trace or bug-repair partition. Test-containing code can help, but there is no evidence of executed traces for this allocation.
- The live selection has 280M algorithm-marked tokens and 190M test-related tokens. Only 634 of 157,343 Python algorithm records contain the simple stdin/input/stdout markers used in this diagnostic. This does not measure algorithm correctness or rule out function-style tasks.
- No original KodCode-style unit-test heading or solution import was found in the live scan. Numeric `####` line starts occurred 35,413 times, including 35,092 in math. Only 16 records contained a bare numeric answer line of the same style. These are mostly numbered headings. The earlier CPT generation sensitivity makes this worth retesting, but a causal link to this model has not been established. Preserve headings inside code and math syntax if normalizing prose.
- The [dedup audit](../../dataset/pretrain_v3_cpt_v2_16k_clean.pretrain_dedup_audit.json) lists 2,454 old CPT records reused by the live 16K selection (26.36M Python tokens). The exception is deliberate in the selector. The trainer loaded Stage 2 with a fresh optimizer. Iteration 2 also allows this exception, accounting for 26.33M tokens. Its overlap with the live dataset is 2.064B tokens. If comparing both datasets, use the same Stage 2 starting point.
- The v2 16K [identity audit](../../dataset/pretrain_v3_cpt_v2_16k_clean.identity_audit.json) reports 527 exclusions and zero remaining hits under its contamination rules. A separate broad scan found 52 rows with assistant-style language and 24 with refusal-like wording. Many occur inside code or quoted examples. A few English documents contain generic AI boilerplate. There is no basis for treating all of these as false self-identification.

## Balanced build in progress

The newer local selection has 2,242,429 rows. Its [review](../../dataset/v3_wsd_50b/cpt_v2_inventory/final_bal16k/local_v2_bal16k_clean/review.json) passed the four holdout screens before sanitation. I counted 33,718 numeric Markdown H4 starts in the [unmodified selected parts](balanced_markers_clean_presanitize.json). A separate build is rewriting headings to H3. This changes token counts in some records. In a sample, one document fell from 1,527 to 1,524 tokens. Its updated count and hash agreed with the new text. Validate the final whole-corpus token count, content hashes, exclusions and position distribution after all replacements and the final shuffle. The figures above describe the reservation. I found no completed balanced XZ release or live balanced training process during this audit.

A local v2 selection originally assumed fresh-only data. The current long Python selection deliberately permits older CPT records. If strict exclusion of all old CPT is a goal, the new inventory has 136.04M fresh long Python L3 tokens and 144.62M fresh L2 tokens before final filtering. Their combined 280.67M tokens fall short of the proposed 290M even if their proportions change.

## Decision

The full-1,055 results for CPT step 147,000 concern **v1** (223 thinking passes, 208 no-think, 278 union). The Stage 2 step 690,000 probe had 221 thinking passes, 176 no-think and 270 union. Neither result evaluates the live v2 checkpoint. The goal of 60% single-mode pass@1 requires 633 solves. Use identical SFT probes, report each mode independently, and compare medium/hard passes, missing code, both GSM8K delimiters, direct HumanEval completion and late-position validation loss. I would keep the current run intact while gathering that evidence.

[Active build](../../dataset/pretrain_v3_cpt_v2_16k_clean.report.json) · [Balanced iteration 2](../../dataset/v3_wsd_50b/cpt_v2_inventory/final_bal16k/local_v2_bal16k_clean/reservation.json) · [Decoded shard checks](xz_verification.json) · [Position counts](position_counts.json) · [Balanced projection](balanced_iter2.json) · [Loss samples](loss_groups.json) · [Active marker counts](16k_markers.json) · [Reader](../../model/dense_cublas/xz_data.py) · [Position resets](../../model/dense_cublas/packing.py)
