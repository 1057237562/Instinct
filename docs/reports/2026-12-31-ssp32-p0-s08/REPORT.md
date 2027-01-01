# LCBv6 checkpoint audit | Stage 2 final and 32K RLVR pilots

31 December 2026 · 22:40 CST snapshot · [Campaign SOP](../2026-12-29-ssp-stage1-to-rlvr/SOP.md) · [Paired results, hashes and training counts](paired.json)

**Hold P2, extended training, OPD and promotion.** The complete 5090 step 16 comparison favors P0 in greedy thinking, sampled hits and coverage. P1 leads direct. P1 step 8 remains a candidate for local review. Its sampled 5090 result and the local P0 step 16 sampled result were incomplete at this snapshot.

## Benchmark sync at 22:40 CST

| RTX 5070 Ti, 16K sampled batch 32 | Correct / 875 | Pass@5 / 175 | Medium + Hard | No code / 875 |
|---|---:|---:|---:|---:|
| Stage 2 final | 192 (21.94%) | 58 | 18 | 607 |
| P0 step 8 | 191 (21.83%) | 51 | 14 | 618 |

P0 retained 48 tasks, gained three and lost ten (paired exact p = 0.092). The seven-task decline triggers the SOP coverage review. Correct attempts fell by only one, so success became more concentrated. Sampling recovered seven of nine direct-only greedy wins (28/45 correct draws). The median paired successful reasoning ratio was 1.163 over 13 shared Medium/Hard tasks. Four shortened. This weakens the greedy overcompression hypothesis. Check the ten losses listed in [paired.json](paired.json) before changing the loss.

On the 5070 Ti at greedy 32K, P0 step 8 scored **35/175** versus 25 for Stage 2 final, with ten gains and zero losses. Of 134 responses exceeding 16,384 total tokens, one emitted code and none passed. The longer budget and smaller batch changed together relative to 16K. The result does not establish that a longer successful trace was necessary.

P0 step 16 scored **35 direct and 34 greedy thinking** locally. Versus Stage 2 final it gained eight thinking solves, including Hard task `abc393_d`, and lost five. Five gains came from previously missing programs. The 16K greedy score remains below the historical s32 score of 39.

| RTX 5090 diagnostics | Direct 4K B64 | Greedy 16K B48 | Greedy E / M / H | Sampled hits / 875 | Pass@5 / 175 |
|---|---:|---:|---:|---:|---:|
| Stage 2 final | — | — | — | 171 | 47 |
| P0 step 16 | 34 | 31 | 27 / 4 / 0 | 177 | 51 |
| P1 step 8 | 34 | 36 | 30 / 6 / 0 | pending | pending |
| P1 step 16 | 37 | 26 | 22 / 4 / 0 | 171 | 48 |

**At step 16**, P1 retained all 34 P0 direct solves. In greedy thinking it retained 23, gained three and lost eight, seven without code. For sampled pass@5 it retained 45, gained three and lost six (exact paired p = 0.508). P1 had fewer Medium/Hard solves (11 vs 15), fewer correct draws (19.54% vs 20.23%) and more no-code draws (627 vs 611). This meets the SOP rule to defer P2. The sampled difference alone is inconclusive.

**Within P1**, greedy thinking retained 23 solves, gained three and lost 13 from step 8 to 16 (exact paired p = 0.021, exploratory). Twelve losses produced no code. Missing programs increased from 124 to 140. Median paired reasoning length on the 23 retained solves was 1.044 times the earlier length. Inspect completion and sampled recovery before changing the loss. Confirm the earlier checkpoint locally before selecting it.

## What changed at P0 step 8

Local RTX 5070 Ti, BF16, paged MXFP8 KV, seed 42, greedy decoding. Each column counts tasks out of 175 except the difficulty breakdown and the last column. The historical s32 branch provides a competitive reference.

| Checkpoint | Direct 4K, batch 64 | Thinking 16K, batch 32 | Thinking E / M / H | Thinking without code | Correct among emitted |
|---|---:|---:|---:|---:|---:|
| Stage 1 final | 36 | 35 | 27 / 7 / 1 | 129 | 35/46 |
| Stage 2 final | 37 | 31 | 27 / 4 / 0 | 135 | 31/40 |
| P0 step 8 | 36 | 30 | 28 / 2 / 0 | 135 | 30/40 |
| 16K RLVR s32 | 36 | 39 | 30 / 7 / 2 | 86 | 39/89 |

- **Direct** retained 36 solves and lost only `abc399_b` to a wrong program. No-code responses increased from 18 to 24. The direct floor of 33 holds.
- **Thinking** retained 25, gained five and lost six. Three losses produced no code. Neither paired comparison establishes a regression (two-sided exact McNemar p = 1 for each). Against s32, 11 of 12 lost thinking solves produced no code.
- **Completion** explains much of the six-solve gap between modes. Both passed 27, direct alone passed nine, thinking alone passed three and neither passed 136. Eight direct-only wins had no thinking program. On the 40 tasks where both emitted code, thinking won 30 and direct won 28. That subset favors tasks where thinking finishes. No-code responses consumed 2,118,085 of 2,219,792 generated thinking-mode tokens (95.42%). A retrospective retry in direct mode only after no code yields 38/175. The oracle union is 39/175. Neither is a checkpoint score.
- **Length** warrants review. Successful reasoning fell from a median 931 to 864.5 tokens. The median paired ratio was 0.981 across 25 shared solves, with 13 shorter. Both shared Medium/Hard solves (`3809`, `abc399_c`) shortened, with a median ratio of 0.615. Medium/Hard wins fell from four to two, and those above 4,096 reasoning tokens fell from three to zero. This crosses the SOP warning threshold. Two shared tasks are too few for a diagnosis. Recheck the same IDs, long successes and sampled recovery at steps 8 and 16.

## Stage 2 final and the native-context decision

Stage 2 completed step 45,963. Matched local greedy scores moved from 36 / 35 / 29 to 37 / 31 / 25 at 4K / 16K / 32K. Stage 1 uses a zero-shot context extension at 32K. For sampled thinking, temperature was 0.6 with five attempts per task and seed 42. Count pass@5 per task and pass@1 across 875 attempts. Each row compares Stage 1 final with Stage 2 final.

| GPU and context | Batch | Pass@5 / 175 | Gains / losses | Correct attempts / 875 | No code / 875 |
|---|---:|---:|---:|---:|---:|
| 5070 Ti 16K | 32 | 50 → 58 | 10 / 2 | 179 → 192 | 582 → 607 |
| 5070 Ti 32K | 14 | 52 → 55 | 7 / 4 | 188 → 192 | 459 → 535 |
| 5090 16K | 48 | 56 → 47 | 2 / 11 | 194 → 171 | 585 → 618 |
| 5090 32K | 32 | 54 → 50 | 3 / 7 | 191 → 185 | 438 → 530 |

The local 16K result meets the SOP shortlist rule with 18 Medium/Hard solves and 21.94% sampled pass@1. Yet 98 tasks never produced code across five draws. At 32K the same checkpoint retained 50 of its 58 local 16K solves, gained five and lost eight, with identical total correct attempts. The 5090 comparisons reverse the apparent Stage 2 advantage. Device and batch changed together. Keep these comparisons separate and avoid attributing the reversal to either factor.

Of 12 local native passing draws beyond 16,384 total tokens, only **`arc195_a`** meets the new Medium/Hard test relative to Stage 2 at 16K. It went from 0/5 to 1/5, with 514 prompt and 29,999 generated tokens and 43/43 tests passed. The extended Stage 1 parent also passed once at 23,441 total tokens. The long pass on `3750` already had two successes at 16K. None of four long passes on the 5090 qualified. Repeat the decisive Stage 1 and Stage 2 sampled comparisons with seed 43 on the same local batches before advancing. Keep each seed separate.

## What the training logs establish

The [campaign log](../2026-12-27-v3-lcb60/CAMPAIGN_LOG.md) records the exploratory trial. Exclude the earlier paused static-cache run. P0 and P1 v2 both completed 16 steps with exit 0. Internal validation moved from 26 to 20 for P0 and 25 to 22 for P1 out of 103 tasks. Use these scores for diagnosis only.

| Matched steps 1–16 | P0 | P1 |
|---|---:|---:|
| Mixed groups | 33/64 | 41/64 |
| Groups contributing updates | 32/64 | 40/64 |
| Distinct problem IDs | 63 | 39 |
| Draws on the two most frequent IDs | 3/64 | 16/64 |
| Generated tokens | 10,360,819 | 8,914,907 |
| Update groups per hour of summed step time | 15.28 | 20.98 |
| Measured Medium/Hard passes above 4,096 reasoning tokens | 28/79 | 27/78 |

P1 delivered about 37% more update groups per training hour, excluding validation and other overhead. Two IDs accounted for a quarter of its groups. The data disk had 6.0 GiB free at this update, below the launcher minimum of 8 GiB with cached initialization. Preserve verified durable backups and recheck free space before any new arm.

## Evidence checks

- Checked the 31 completed result sets listed in [paired.json](paired.json) for test6 identity, matching task and sample slots, checkpoint signatures, generation and response hashes, extraction and score totals. Keys ending in `.d`, `.g16` and `.g32` denote greedy runs. `.s16` and `.s32` denote sampled runs. R denotes the 5090.
- Synced eight complete 5090 result folders and three union summaries. Verified all 61 files against remote SHA-256 values and both step 16 checkpoints against remote weights and configs. The six results added at this update were checked against the recorded outcomes without another WASI replay.
- Verified P0 step 8 against the remote checkpoint. Stage 2 local and remote PTH containers had different file hashes but identical tensor content across 355 tensors. Both pilot manifests point to the same Stage 2 final NPZ. The evidence file records the digests.
- Replayed saved programs with the CPU WASI judge using ten workers. The two greedy modes for Stage 2 and P0 step 8 contributed 700 attempts. Local Stage 2 sampled 16K and 32K plus Stage 1 extended sampled 32K contributed 2,625. All **3,325 pass/fail decisions** agreed. Stage 2 32K task `3714`, sample index 2, changed from 38/43 failed to timeout. Neither outcome passed.
