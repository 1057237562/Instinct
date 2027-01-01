# Stage 1 SSP final probe audit

29 December 2026 · Instinct V3 1.038B dense · LCBv6 latest175 · [Task comparisons and verification](paired.json)

**Select final for the 16K RLVR probe under [SOP Branch B](../2026-12-29-ssp-stage1-to-rlvr/SOP.md). Hold 32K SFT and release promotion.** Final leads this Stage 1 series on pass@5, sampled pass@1 and greedy thinking. Its clearest improvement over p0600 is in greedy thinking. The sampled lead is small and sensitive to individual answers. No final full1055 score was available.

## Selection evidence

Greedy scores and pass@5 count tasks out of 175. Sampled pass@1 uses 875 attempts. The last two columns refer to sampled thinking.

| Checkpoint | Direct 4K | Think 16K | Sampled pass@1 | Pass@5 | Easy / Medium / Hard | No code |
|---|---:|---:|---:|---:|---:|---:|
| p0200 | 33 | 29 | 162 (18.51%) | 44 | 33 / 10 / 1 | 602 |
| p0400 | 33 | 27 | 176 (20.11%) | 52 | 39 / 13 / 0 | 575 |
| p0600 | 35 | 21 | 190 (21.71%) | 52 | 38 / 13 / 1 | 570 |
| p0800, original | 37 | 29 | 174 (19.89%) | 53 | 37 / 15 / 1 | 571 |
| p0800, [replay](../2026-12-29-ssp-stage1-p0800/REPORT.md) | 37 | 29 | 173 (19.77%) | 52 | 37 / 14 / 1 | 571 |
| **Final** | **36** | **35** | **194 (22.17%)** | **56 (32.00%)** | **40 / 15 / 1** | **585** |
| Previous RLVR s4c_v2 s08 | 33 | 41 | 217 (24.80%) | 59 | 37 / 18 / 4 | 429 |

- **Greedy thinking improved.** Against p0600, final retained 18 wins, gained 17 and lost three. Thirteen gains were previously no-code. Medium/Hard wins went from zero to eight. The net gain was 8.0 percentage points (paired task bootstrap 95% interval +3.43 to +13.14). Against p0800 it gained 11 and lost five. Direct retained 32 p0800 wins, gained four and lost five.
- **Sampled improvement is less certain.** Final retained 51 p0600 wins, gained five and lost one. All five gains passed just once in five tries. The 51 shared tasks had equal total correct attempts. The sampled pass@1 gain was 0.46 points (paired 95% interval −1.14 to +2.06). The exact paired pass@5 test gives p=0.219. These estimates reflect task variation only. They omit seed variation, hardware changes and selection across milestones.
- **The limitation is concentrated on harder tasks.** Final matched s08 on LeetCode coverage (22/63) and trailed on AtCoder (34 vs 37/112). It solved three more Easy and six fewer Medium/Hard tasks than s08. Its only Hard win was `abc393_d` in both thinking modes. The union of direct and thinking wins (43) and the union of all five milestones' sampled wins (62) require hindsight and are excluded from selection.

## Why 32K should wait

All 585 no-code samples reached the limit. Of these, 582 never closed thinking and 519 had a normalized unique five-gram ratio below 0.70. No-code samples consumed 9,171,088 of 10,475,676 generated tokens (87.55%). All five attempts produced no code on 24/52 Medium and 63/80 Hard tasks. In greedy thinking all 129 no-code responses showed severe repetition.

The model passed 194 of 290 emitted programs (66.9%). There were 293 closed think tags, giving 66.2% if closures are the denominator. Accuracy among emitted programs was 80% Easy, 50% Medium and 10% Hard. Completion alone will leave a correctness gap. Preserve space for useful reasoning too. Of 42 correct Medium/Hard samples, 28 used more than 4,096 generated tokens.

Final clears the direct and LeetCode criteria for Branch A. It misses four others, with 56 vs 58 pass@5, 22.17% vs 24% sampled pass@1, 585 vs at most 481 no-code samples and 16 vs 18 Medium/Hard wins.

## Verification and limits

The trainer logged the completed save at step 190,975. The final NPZ records epoch 1, cursor 0, 3,108,355,996 processed tokens and 2,664,602,642 supervised tokens. Local and remote NPZ SHA-256 matched. The two PTH files and JSON sidecars have different file hashes. The 355 tensor names, shapes, dtypes and contents matched by canonical digest across machines. The parsed configs and both tokenizer JSON files also matched. Local conversion from NPZ reproduced every tensor exactly.

[Direct](../../../eval/livecodebench/sft_ssp_v6_16k_final_greedy_nothink_ctx4096_latest175/latest.metrics.json) and [greedy thinking](../../../eval/livecodebench/sft_ssp_v6_16k_final_greedy_think_ctx16384_latest175/latest.metrics.json) ran on the RTX 5070 Ti with batches 64/48, T=0. [Sampled thinking](../../../eval/livecodebench/sft_ssp_v6_16k_final_pass5_5090_think_ctx16384_latest175/latest.metrics.json) ran on the RTX 5090 at batch 48, T=0.6, top-p 0.95, n=5. All used BF16, paged MXFP8 KV, seed 42 and the same verified test6 shard. Earlier Stage 1 samples used the 5070 Ti. Different cache capacity and scheduling can change draw assignment even with the same seed. Treat the final sampled comparison as cross-device.

I checked hashes, sample slots, task IDs, extraction and scoring totals. Local CPU WASI replay with 10 workers and a six-second per-test deadline reproduced all 1,225 statuses and test counts. This verifies the saved responses. No new generations were made.

## Active RLVR handoff

At 21:49 CST I verified the existing 80-step process loaded the sampled final PTH with strict parity, FP32 CPU master weights and the verified 16,177-row training pool. The 103-row validation set is a smoke check. The live command differs from SOP 4A.

| Setting | SOP 4A | Live |
|---|---:|---:|
| Problems per step × generations | 4 × 12 | 12 × 12 |
| Peak learning rate | 1.2e−6 | 1.5e−6 |
| New tokens / total context | 14,336 / 16,384 | 12,288 / 14,336 |
| Entropy coefficient / target | 0.005 / 0.25 | 0.006 / 0.34 |
| Difficulty pool | Easy, Medium, Hard | Also unknown |
| Save and evaluation interval | 20 | 16 |

**Inspect step 16 first.** Check greedy scores, completion and entropy. Five passing final samples exceeded the live generation budget, including the only wins for `3788` and `abc398_a`. This is a length diagnostic on benchmark outputs, not a predicted training loss. Keep the external evaluation at native 16K. For new local batch-32 comparisons, measure final and the candidate on the same 5070 Ti with fresh prefixes, greedy both modes and sampled thinking. Repeat pass@5 by step 32 or sooner on a greedy high. Track the SOP breakthrough criteria of ≥64/175 pass@5, ≥46/175 greedy thinking and <45% sampled no-code. Use full1055 for final promotion.
