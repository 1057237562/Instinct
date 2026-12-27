# Instinct V3 | A compute-conscious plan for 60% on LiveCodeBench v6

**Start with the existing Stage 4B step 100 student. Measure MiniCPM5-2B on the same problems and budget, then use it selectively as a teacher. Test the requested shared, zero-initialized MoE against a dense adapter before scaling.** Keep the 1.04B student as the product target. If using an external model directly is acceptable, benchmarking the local teacher is the quickest way to check whether any training is necessary.

The 60% goal is a research target. No local result demonstrates that the proposed architecture or training budget can reach it. The costs and decision thresholds below are proposed limits for deciding what to try, not predicted accuracy.

## 1. Score contract

Use the [six-shard release_v6](https://github.com/LiveCodeBench/LiveCodeBench) from May 2023 through April 2025. Require **633 of 1,055** on one greedy Python generation per problem, thinking enabled, total context 16,384. Track **105 of 175** separately for test6, which has a much harder mix. Report thinking off at 4,096 on both. This updates the [December 19 plan](../2026-12-19-v3-lcbv6-plan/REPORT.md) from 8K to the current repository protocol.

Freeze seed 42, chat template, BF16, MXFP8 E4M3 KV, final fenced answer after the first closing thinking tag, WASI judge, six seconds per test and identical task order. Count missing code, caps without answers, traps and timeouts as misses. Keep temperature 0.6 with top-p 0.95 as a separate historical comparison. Never use the two-mode union, a retry, pass@5 or a teacher-selected answer as pass@1. Record raw prompts, response and checkpoint checksums, task counts, resolution by difficulty and platform, closed thinking, final code, cap, timeout, loop rate, generated tokens, GPU time and memory. Keep traces in ignored evaluation paths.

## 2. What the older experiments establish

I matched 24 complete local 4K or 16K single-sample runs by platform and question ID, checking the six recorded shard hashes, distinct keys, row counts and pass totals. See [paired evidence](outcomes.json), the [December 22 archive](../2026-12-22-v3-cpt-sft-rlvr-eval-summary/REPORT.md) and the [Muse experiment log](../2026-12-24-muse-glimmer-15-distillation-plan.md).

| Full 1,055 run | Thinking temperature | 16K passes | Easy / Medium / Hard passes | No code |
|---|---:|---:|---:|---:|
| m10 fast SFT probe | 0 | 226 (21.42%) | 167 / 56 / 3 | 473 |
| v4 RLVR m10 step 25 | 0.6 | 240 (22.75%) | 187 / 52 / 1 | 247 |
| Hard SFT v3 final | 0.6 | 272 (25.78%) | 195 / 73 / 4 | 628 |
| RLVR Stage 3A step 50 | 0.6 | 287 (27.20%) | 201 / 77 / 9 | 145 |
| RLVR Stage 4A step 25 | 0.6 | 292 (27.68%) | 195 / 90 / 7 | 221 |
| RLVR Stage 4A step 50 | 0.6 | 285 (27.01%) | 203 / 75 / 7 | 153 |
| **MiniCPM hybrid OPD Stage 4B step 100** | **0.6** | **313 (29.67%)** | **222 / 79 / 12** | **644** |
| Illustrative allocation for 60% | 0 | 633 | 290 / 255 / 88 | — |

The best historical full thinking score used sampling. Its no-thinking score was 226/1,055 greedy and its two-mode oracle union was 356/1,055. Standalone latest-175 thinking scored 50/175, but only 39 of those 175 were solved in the full run. A five-sample latest run estimated 23.66% pass@1 and 31.43% pass@5. A fixed seed does not make different sampled batches interchangeable. Establish a new greedy Stage 4B baseline before claiming any lift.

**Where the budget is going.** Stage 4B spent 10,102,794 of 12,038,867 generated tokens (83.9%) on answers scored no-code. Of 644 capped generations, 643 had unique-five-gram ratio below 0.70. The 411 final programs included 313 passes. The 76.2% conditional success rate is biased toward easier problems. Stage 3A emitted 910 programs but passed only 287. Earlier closure alone can turn loops into wrong submissions.

**Where new ability is needed.** Stage 4A step 25 solved 76 tasks missed by Stage 4B, including 44 Medium and two Hard, while losing 97 others. Only 54 of Stage 4B's no-code tasks were rescued by that other run. Even selecting the correct answer after seeing all outcomes from nine 16K runs would solve 475/1,055. Across all 24 runs the corresponding count was 510 (297 Easy, 183 Medium, 30 Hard), leaving **123 necessary solves outside the entire observed union**. This describes these samples, not a capacity ceiling. The proposed allocation needs +68 Easy, +176 Medium and +76 Hard versus Stage 4B. On test6 even perfect Easy and Medium would still require ten Hard passes.

**Why change direction.** The [m10 pilot](../2026-12-27-v3-cpt-m10-pilot-eval/REPORT.md) measured function completion, not competitive coding. Its weight-only Muon restart also produced asymmetric BF16 changes. The older Muse experiment repeated 3,107 traces for three epochs without replay and fell to 26/175 in thinking mode. That result confounds teacher, style, optimizer and data mix. Avoid another large generic CPT run or a high-LR rewrite of the student before obtaining a matched LCB improvement.

## 3. MiniCPM5-2B as reference and teacher

[OpenBMB's model card](https://huggingface.co/openbmb/MiniCPM5-2B) reports 69.1 on LiveCodeBench v6. It describes a dense model with 400B tokens of thinking SFT, specialist RL training and on-policy distillation from 16 specialist models. Those teachers are separate models. The card does not establish equivalence to this repository's greedy, Python-only, 16K WASI scoring. Use 69.1 only as external context.

- Local teacher lives at `models/teachers/openbmb/MiniCPM5-2B`, revision `42433e90dad95123ab87729fd7011e7110629556`. Its config has 42 layers, width 2,048, 131,072 maximum positions and 130,560 vocabulary entries, versus Instinct's 24,576. The local 32-attempt Hard smoke log recorded 10 passes and 17 unclosed attempts. It is too small and differently selected to substitute for an LCB score.
- Check the existing [MiniCPM generator](../../../scripts/data_builder/generate_minicpm5_wasi_sft.py) against the original Hugging Face implementation on 16 independent prompts. Verify BOS/EOS, thinking template, token IDs, greedy first-token agreement, final-code extraction and sandbox grading. Add a teacher adapter to the evaluation harness if needed. The stock Instinct loader cannot be assumed to consume the teacher directory as a student checkpoint.
- Compare native teacher and student prompts with the same task text, output rules, token limits and judge. Report tokenizer-dependent lengths. Test the teacher's recommended sampling separately on development data. If the teacher meets the locked full 60% gate and an external model is allowed, that is the lowest-training-cost deployment option. It earns no credit as an Instinct result.
- For Instinct, preferentially query tasks on which the student times out, loops or fails, and the teacher can supply a verified solution. Generate once, allow one retry for a failed Medium/Hard training problem, then move on. Verify every answer in WASI with hidden tests. Reject missing code, degenerate traces, hardcoded outputs, leakage, identity contamination and tokenizations that truncate final code. Rank shorter correct alternatives by test coverage and readability. Keep at most one per family per cycle.
- Use [train_opd.py](../../../trainer/train_opd.py) for student-generated trajectories and cross-vocabulary byte-span alignment. Stage 4B's local sidecar recorded 99.95% alignment coverage at step 100. Retest it. Require ≥99% valid coverage, zero unexplained UTF-8 mismatches and finite losses. Do not compare logits by token ID or claim that byte-span scoring reproduces the teacher's full-vocabulary objective. Keep execution reward primary. Use verified SFT alone if alignment fails.

## 4. Smallest experiments that change the decision

All thresholds are predeclared engineering gates. Use train-only material, then select on independent development tasks. The LCB sets have already been inspected repeatedly. Reserve a fresh, later contest set for confirmation of generalization.

| Order | Action and limit | Decision |
|---|---|---|
| 0 | Verify the Stage 4B hash, run the student in both greedy modes and calibrate the teacher. Use a 128-task independent smoke set before expensive generations. | Establish the true baseline. Measure the teacher's complementary correct answers per GPU-hour, including token costs. |
| 1 | On smoke only, compare unchanged decoding with a single-trajectory budget reminder or forced final-answer boundary after a detected loop, reserving 2K of 16K for code. No restarts or test feedback. | Use as a diagnostic and source of training examples only. A changed decoder is a separate track. Lower no-code without better pass rate is a failure. |
| 2 | Build a **shared 8M-token pilot** and train a cheap always-on residual adapter. Compare against unmodified Stage 4B. | If it cannot improve independently tested Medium correctness, inspect teacher coverage and prompt fit before larger training. |
| 3 | Train one shared + zero-init MoE arm on exactly the same tokens, order, LR schedule and targets. Cap each training arm at two 5090 GPU-hours. | Advance only if it beats the dense adapter on correct answers per fixed time and clears the gates below. |
| 4 | Run 25 grouped updates on the winner, then at most 75 more if improving. Compare execution-only with a small OPD term on identical saved rollouts first. | Scale the winning recipe to 32M, then 100M **fresh** tokens only after another positive gate. No automatic escalation to billions of tokens. |

### Data and validation

The local v3 RLVR build report lists 25,321 rows, 17,156 previously WASI-preverified, 13,088 with unknown difficulty, 1,376 AtCoder and 1,852 LeetCode. The 103-row old validation file contains just nine Hard. Recheck provenance and exposure across previous SFT, OPD and RLVR. A preverified row is not necessarily unused. Exclude all six LCB shards, prior holdouts, near-duplicates and training siblings before any teacher call. Reuse the Rust builder, V3 decontamination index, source-family hashes, identity triage, full audit and compiler checks. Keep tests and grading feedback out of model inputs.

Freeze disjoint sets of 128 smoke, 512 development and 512 blind tasks. Use roughly 30/36/34% Easy/Medium/Hard, matching the full set, alongside a separate harder view. Source genuinely unseen problems where history is uncertain. Assign unknown difficulty by independent calibration or exclude from stratified metrics. For training aim for 20/50/30% Easy/Medium/Hard by problem family, with both stdin/stdout and function signatures. Do not silently fill shortages by repeating Easy tasks.

| Pilot component | Tokens | Selection criterion |
|---|---:|---|
| Verified MiniCPM solutions | 3.2M | 40%. Medium/Hard failures with complete algorithms and explanations within the student budget |
| Verified student successes | 2.4M | 30%. Earlier passing reasoning or fresh self-rollouts, preserve existing wins and style |
| Independent verified competitive replay | 1.6M | 20%. Include no-thinking solutions, parsing, complexity and edge cases |
| Verified failure corrections | 0.8M | 10%. Re-solve a failed training task, retain the corrected answer without the bad prefix |

Pilot examples must fit 16K including prompt and final answer. Track family counts, length buckets, loop scores and answer boundary positions by source. Keep long correct reasoning where necessary. Select a mix of short and long successful traces. Never substitute bare closure for correctness.

### RL and compute controls

Start with eight problems × four student rollouts per update. Route all-zero groups to verified teacher repair or future curriculum. Do not reward a shorter wrong answer just for closing. For mixed groups use execution-based advantages, mask genuinely informative non-loop truncations and penalize only verified repetitive tails. Check zero-pass skip logic against the actual trainer flags. Delay any teacher term until the reward-only control is stable. Compare proposed OPD weights 0 and 0.1 with RLVR weight 1 after monitoring relative gradient norms. Verify offloading, backward, checkpoint and resume paths before using a single GPU for both models.

Stage 4B step 100 recorded 70.13 seconds for 32 trajectories and a 28.04 GB reported peak. At that one-step rate, 25 updates would take about 29 minutes and 100 about 1.95 hours. This is a planning estimate. At 2K–4K tokens/s, one million decode tokens takes 4.2–8.3 minutes before scoring. At 25% accepted-token yield, 3.2M teacher tokens would require 12.8M generated tokens or roughly 0.9–1.8 GPU-hours at those example rates. Measure the actual teacher rate and accepted **student** tokens per generated teacher token on the first 128 tasks. Historical full Stage 4B thinking alone consumed 6,082 seconds on the 5070 Ti. Prefer one full evaluation per promoted candidate. Run gates sequentially per GPU.

Cap initial teacher generation at two 5090 GPU-hours, pilot training at four combined, and the first RL comparison at one. These **seven hours exclude evaluation, profiling and engineering**. If acquisition underfills, shrink both arms equally. Require room for full resume state and a temporary save, preserve checkpoints, and use save-and-pause at an optimizer boundary whenever stopping training.

## 5. Shared + zero-initialized fine-grained MoE upcycling

**Keep the entire trained dense SwiGLU as the always-on shared path.** Add narrow routed residuals in eight layers. This increases active computation slightly and preserves the original function at initialization. It is a proposed hybrid inspired by [DeepSeekMoE's shared and fine-grained experts](https://arxiv.org/abs/2401.06066) and [NVIDIA's granular upcycling experiments](https://arxiv.org/abs/2410.07524). Neither paper establishes this exact design or predicts its LCB gain. Splitting a dense FFN into eight slices and choosing two would discard the contributions of the rest. Keeping the full path avoids this failure mode.

| Design | Initial choice |
|---|---|
| Anchor | `out/opd_v1_stage4b/instinctv3_opd_v1_stage4b_step00100.pth`, local SHA-256 verified against full metrics, `952ad8361ae3e469f8303f5a83582371085cbc80c346073c8ab5a5d1bf7c739a` |
| Shared | Existing 32 blocks, hidden 1,536, dense FFN 5,504, attention, norms, tied embedding and LM head unchanged and frozen |
| Converted layer indices | 8, 11, 14, 17, 20, 23, 26, 29 (zero-based, spaced to test several depths) |
| Sparse branch | 8 experts per converted block, width 512, top-2 per token, 64 new experts total |
| Initialization | Per layer, take a seeded permutation of 5,504 channels. Select eight disjoint groups of 512. Copy the same row indices for gate and up. Set only each new down matrix to zero. The remaining 1,408 channels still participate in the shared path. |
| Routing | Small nonzero bias-free linear router, FP32 logits, softmax then top-2, normalize the selected pair, no token drops. Start with a residual multiplier of 1. |
| Pilot training | Freeze copied gate/up. Train expert down matrices and routers. During the first 10 updates fix routers to their initial random assignment rule, then enable router training. Check at 10, 50 and end. |
| Dense control | Same eight layers and frozen base, one always-on 1,024-wide residual using the first two channel groups, zero down projection. Same active FFN width and target tokens. Train down only. |
| Optional routing control | If MoE wins, rerun with the same expert parameters and frozen random router to separate extra capacity from learned routing. |

For a normalized token vector x at layer l, use

```text
E_i(x) = D_i [SiLU(G_i x) * (U_i x)]
p = softmax(R x)
S = top2(p)
F_new(x) = F_dense(x) + sum(i in S) p_i / sum(j in S) p_j * E_i(x)
```

At initialization all added outputs vanish. The task gradient reaches the selected down projections first. The task gradient to the router and input projections is initially zero. Auxiliary balancing loss can separately update the router. Zeroing every matrix or also using a zero branch multiplier can prevent useful learning. Normalizing a top-1 choice to one removes the differentiable weight signal to its router.

### Parameter and memory arithmetic

Each expert adds 3 × 1,536 × 512 = 2,359,296 weights. Count all routing parameters as active and tied weights once. Active counts are per token and exclude attention-cache and dispatch costs.

| Configuration | Total parameters | Active parameters | Trainable at start of router phase |
|---|---:|---:|---:|
| Stage 4B anchor | 1,038,196,224 | 1,038,196,224 | 0 |
| Dense residual control | 1,075,944,960 | 1,075,944,960 | 12,582,912 |
| **8-layer sparse pilot** | **1,189,289,472** | **1,076,043,264** | **50,429,952** |
| 16-layer expansion, same experts/layer | 1,340,382,720 | 1,113,890,304 | 100,859,904 |

The pilot adds 14.55% stored parameters and 3.65% active parameters. BF16 expert and router storage is about 288 MiB before gradients, activation buffers, duplicate dispatch stacks or teacher weights. FP32 masters plus Adam first and second moments for 50.43M trainables add about 577 MiB on CPU. The chosen dense control has similar active compute but fewer trainable parameters. Benchmark tokens/s, peak memory, CPU transfers and wall time separately. Sparse dispatch can cost more than active parameter counts suggest.

### Evidence from the local CPU test

I loaded the actual Stage 4B tensors using memory-mapped PyTorch, converted the eight selected FFNs to FP32, and exercised the existing [routing function](../../../model/moe_dispatch.py) with 64 synthetic token vectors per layer, seed 42. All eight shared-plus-residual outputs had zero maximum absolute error relative to the original FFN. All 64 down projections received nonzero task gradients. Router task gradients were zero at initialization and nonzero in all eight layers after one synthetic down-only update. [Per-layer measurements](initialization.json)

This tests isolated blocks and gradient flow. It does not validate end-to-end generation, CUDA kernels, learned expert specialization or task performance. No model was saved or trained on user data during this test.

### Engineering sequence and gates

1. Add a per-layer residual expert configuration to [InstinctBlock](../../../model/model_instinct.py). The current global `use_moe` switch replaces the dense FFN. Preserve every existing dense state key. Conversion may add only declared expert and router keys. Reload converted checkpoints strictly. Audit routing auxiliary loss collection for the new module, dispatch stack refresh and graph eligibility.
2. Use the PyTorch training path first. Preserve the training compiler barrier and the separate inference path in [moe_dispatch.py](../../../model/moe_dispatch.py). The [native cuBLAS model](../../../model/dense_cublas/model.py) currently selects dense or routed FFN. Port the residual path there only after a positive trial. Check that frozen parameter lists, FP32 optimizer masters, expert gradients and checkpoint serialization all agree.
3. Test identical dense output in FP32, BF16 logits under matched kernels, first-token and full greedy response parity on 32 independent prompts, grouped versus reference gradients, finite gradients after update two, zero dropped tokens and exact optimizer/data-cursor continuation after saving. Reject unexplained drift before quality training. On a 32 GB 5090 use one model at a time until profiling establishes headroom.
4. Proposed calibration settings are BF16 forward, AdamW with FP32 masters, zero decay on newly zeroed down projections, 5% warmup, gradient clipping at 1.0. Try down LR 1e-4 and router LR 1e-5 on a 1M-token subset first. Check residual RMS relative to the shared path, entropy and expert share on non-padding tokens. If any layer has a dead expert or sustained load above 2× uniform over 50 updates, inspect routing and use a small balance term starting at 1e-3. Do not force perfectly equal load. Freeze the seed and recipe for both 8M arms.
5. Compare the three candidates on identical prompts. Require at least +3 percentage points over the dense adapter on the 512-task development set (≥16 net solves), positive Medium+Hard net, ≤2-point Easy loss, no material no-think regression, at least 85% of dense end-to-end throughput, and a gain in correct answers per GPU-hour. Check paired discordances and uncertainty. Repeat a promising result with another seed on development and confirm on the blind split before claiming improvement. If the result is ambiguous, keep the cheaper dense adapter. Expand to 16 layers only after the eight-layer version earns the extra cost.
6. For a release candidate, run the locked LCB suite below and the repo's sampled HumanEval+/MBPP+ pass@1 and pass@10, tool-use and domain-health checks. If a student stalls while the teacher solves the same development families, prioritize transfer and capacity. If both fail, improve the teacher or verified curriculum before another MoE expansion.

## 6. First commands for a future authorized evaluation

The following commands are a plan. They were not launched. Use a fresh output prefix for each checkpoint, ensure the local GPU is idle and record both mode results. The existing [LCB evaluator](../../../scripts/eval_lcbv6.py) takes the native Instinct student files. The teacher requires the template and loader checks above.

```powershell
$env:PYTHONUTF8 = '1'
$weights = 'out/opd_v1_stage4b/instinctv3_opd_v1_stage4b_step00100.pth'
$cfg = 'out/opd_v1_stage4b/instinctv3_opd_v1_stage4b_step00100.json'
foreach ($split in 'latest175','full') {
    python scripts/eval_lcbv6.py --weights $weights --config_path $cfg --tokenizer model_v3 --out_prefix "eval/livecodebench/stage4b100_locked_$split" --split $split --modes nothink,think16k --ctx_nothink 4096 --ctx_think16k 16384 --temperature 0 --num_samples 1 --seed 42 --batch_nothink 32 --batch_think16k 16 --wasi_workers 12
    if ($LASTEXITCODE) { throw "Incomplete LCB evaluation for $split" }
}
```

**First decision:** get a same-protocol student and teacher pair, then inspect teacher-only wins on independent Medium/Hard tasks. If the teacher cannot supply these within budget, neither expanding experts nor imitating more of the same answers addresses the measured gap.

