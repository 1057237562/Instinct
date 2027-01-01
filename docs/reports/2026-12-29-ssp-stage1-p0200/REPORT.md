# Stage 1 SSP SFT · 20% milestone audit

29 December 2026 · step 38,200 / 190,975 · [paired results and offline analysis](paired.json)

**Continue to the 40% checkpoint. Hold promotion.** The first probe demonstrates a serious failure to finish reasoning. It cannot establish the trajectory of the run from a single milestone. This model started from m30. The s19 and s08 reference models had already received reinforcement learning, so their scores measure the gap to deployment, not a loss from the starting checkpoint.

## What was verified

- Both greedy runs cover exactly the same 175 IDs on the SHA-256-checked release-v6 test6 shard. The recorded answer and generation hashes match, and the extracted code lists match the stored responses. Replaying the saved programs through the repo's WASI scorer with 10 CPU workers and 6 seconds per test reproduced **all 350 statuses**, including the timeout and trap classifications.
- The 355 NPZ tensors loaded through the native converter and the evaluated PTH match in keys, dtype and values. The converted config has no differing fields. NPZ SHA-256 `22f0496976769434f8780d8d7f8a5e54dd66a8fa881c92e8204c436863737255`, PTH SHA-256 `02279c264f933c12ec54e0338c8cffe8c2b322fe364fe6555978521fbdea209d`.
- [Direct 4K](../../../eval/livecodebench/sft_ssp_v6_16k_p0200_greedy_nothink_ctx4096_latest175/latest.metrics.json) used batch 64. [Think 16K](../../../eval/livecodebench/sft_ssp_v6_16k_p0200_greedy_think_ctx16384_latest175/latest.metrics.json) used batch 48. Both used RTX 5070 Ti, BF16, MXFP8 KV, seed 42, T=0 and one greedy answer per task. These are saved generations, not a new GPU run. No completed five-sample or full1055 probe was available.

| Checkpoint | Direct 4K | Think 16K | Think E / M / H | Think no code | Either mode, oracle |
|---|---:|---:|---:|---:|---:|
| SSP Stage 1 p0200 | 33 | 29 | 26 / 3 / 0 | 134 | 40 |
| Previous budget16k v5 p0200 | 38 | 27 | 25 / 2 / 0 | 137 | 41 |
| FP32 RLVR s19 | 33 | 43 | 34 / 8 / 1 | 108 | 45 |
| FP32 RLVR s4c_v2 s08 | 33 | 41 | 31 / 9 / 1 | 94 | 46 |

The older v5 milestone is a different training budget and used batches 32/12. The s19 run used 5090 batches 105/48. The s08 run used 5070 Ti batches 96/48 and is the closest hardware match in thinking mode. Avoid treating small changes as isolated effects of data or training.

## Where the gap comes from

1. **Completion dominates the deficit.** Against s19, thinking gained two solves and lost 16. Thirteen losses produced no code and three failed tests. On the 38 tasks where both emitted code, p0200 solved 29 and s19 solved 30. This comparison is conditioned on completion and favors easier tasks. Against s08, p0200 gained one and lost 13, with 11 losses producing no code.
2. **Repetition is measurable.** All 134 capped outputs lacked a closing think tag and had digit-normalized unique-five-gram ratio below 0.50. Of 2,225,409 generated tokens, 2,102,612 (94.48%) went to those outputs. Only one of the 134 included a Python fence inside the unfinished reasoning. Extraction alone is unlikely to recover many. Of 132 Medium/Hard problems, 125 ended without code. The 27 shared thinking wins took a median 918 generated tokens on p0200 versus 321 on s19.
3. **Direct coding has a useful signal.** Compared with s19, direct coding gained six solves and lost six. Medium rose from four to eight, Easy fell from 29 to 25, Hard remained zero. Within p0200, direct coding recovered 11 problems missed by thinking, including six Medium. Thinking recovered seven direct misses. The 40-task union relies on hindsight.
4. **Interpret the loss and closure logs cautiously.** Training closure counts describe target labels. They do not measure autonomous termination. Data concentration, reasoning-heavy supervision and early-stage optimization are plausible contributors. This comparison cannot isolate them.

## Next decision

Keep the current weights and score the 40% snapshot around microstep 76,392. Compare both checkpoints at the same batch sizes for greedy direct 4K, greedy think 16K, and sampled think 16K with T=0.6, top-p 0.95, n=5, seed 42, k=1,5. Track no-code, retained and new Medium/Hard wins, and token cost per correct answer. Use the independently screened development split as a secondary check. The retired v4 validation split is exposed. Reserve full1055 for promotion.

If the cap rate falls and both correct answers and sampled coverage increase, keep training. If completion and coverage both stagnate across consecutive milestones, test a shorter verified reasoning and direct replay mix from the best retained snapshot before extending to 32K. A higher closure rate alone is insufficient.

### Exploratory replay only

After inspecting the failures, I tested a rule on saved outputs. At generated token 4,096, if thinking is still open and the latest 1,024 tokens have a normalized five-gram ratio below 0.50, substitute that problem's saved direct answer. Retokenization approximates the generated token positions. It flagged 80 p0200 runs, all ultimately capped, and recovered six correct answers with no lost passes. This gives **35/175 in retrospective replay** and about 38% fewer decode tokens, excluding the second prompt and prefill. It is neither a benchmark score nor a measured speedup. On s19 the same rule gained one and lost one. Test it on fresh tasks only as a separate decoding experiment. A fixed cutoff would also discard a p0200 success at 13,140 tokens on `abc397_c`.
