# LCBv6 60% plan | Code audit, 27 December 2026

**Decision: proceed with a clean dense Stage 4B baseline. Hold the teacher comparison, matched adapter experiment and MoE policy training.** The zero-initialized residual works on a tiny model, but the implemented topology and optimizer do not run the proposed experiment. Cached policy weights can also disagree with the trained model.

Scope: current local files, including untracked converter, packed SFT trainer and upcycling tests, compared with [the plan](REPORT.md) and HEAD `c66615f`. Windows returned a sharing violation when listing the repository root. Git status and work-tree diff were unavailable. I inspected indexed paths, the staged diff, individual HEAD blobs and current files directly. No production code, training data or checkpoints were changed. All probes ran on CPU. GPU throughput, VRAM, graph replay and native kernel parity remain unverified.

## 1. Blocking findings

### P0. FP32 master updates leave the rollout expert cache stale

**Reproduced.** [train_opd.py:235–264](../../../trainer/train_opd.py#L235) copies master values with `p.data.copy_(mp.data)`. This bypasses the live parameter version counter. [moe_dispatch.py:84–118](../../../model/moe_dispatch.py#L84) returns the cached stack on an identity/version hit before inspecting the in-place refresh request. [inference_runtime.py:285–287](../../../model/inference_runtime.py#L285) therefore leaves old data in the buffer. Both [OPD](../../../trainer/train_opd.py#L909) and [RLVR](../../../trainer/train_code_rlvr.py#L1145) use this path.

A real CPU AdamW master step on a tiny BF16 converted model changed the first down weight from 0 to −0.010009765625. Its version stayed 3, the cached value remained 0 and the buffer pointer stayed fixed. A direct no-grad fill incremented the version to 4 and refreshed correctly. The existing [GPU test](../../../tests/test_moe_upcycling.py#L173) uses the latter mutation and misses the former. The probe manually enables the same cache helpers on CPU. It establishes the stale values, without claiming to have replayed a CUDA graph.

**Consequence.** Grouped generation may keep seeing the original zero residual while gradient-enabled training reads the updated experts. The collected actions and update policy can diverge silently.

**Required fix.** Use versioned writes under no-grad, explicitly refresh the contents of all changed stacks on optimizer synchronization and preserve their addresses. Give the cache one owner. Allocate detached, ordinary non-inference buffers even when first requested by an inference-mode rollout. A separate probe that created the cache under inference mode and then used a versioned update reproduced a forbidden in-place write outside inference mode. Fix both issues together. Confirm cached values, logits, old log-probabilities and graph pointers across two real master steps and a checkpoint reload.

### P0. The converter cannot create the planned experiment

[upcycle_dense_to_moe.py:119–188](../../../scripts/upcycle_dense_to_moe.py#L119) sets one global MoE flag and converts every layer. [InstinctBlock](../../../model/model_instinct.py#L463) selects its FFN globally. The [CLI](../../../scripts/upcycle_dense_to_moe.py#L276) defaults to width 1,408, 32K positions and an auxiliary coefficient of 0.01. Slices are cyclic with noise. With 5,504 channels and eight experts the stride is 688, so the default 1,408-wide slices overlap. Setting width 512 alone still converts 32 layers.

| Stage 4B layout | Total parameters | Active per token | Trainable with indicated policy |
|---|---:|---:|---:|
| Planned 8 × 512, down and router | 1,189,289,472 | 1,076,043,264 | 50,429,952 |
| Current 32 × 512, freeze_non_routed | 1,642,569,216 | 1,189,584,384 | 604,372,992 |
| Current 32 × 1,408 default, freeze_non_routed | 2,699,533,824 | 1,453,825,536 | 1,661,337,600 |

Counts use eight routed experts per converted layer and top-2. Each expert adds three matrices of shape 1,536 × width. The current default would need about 18.57 GiB of host FP32 masters and Adam moments for trainable parameters alone, compared with 0.56 GiB planned. Without the freeze switch the SFT trainer trains the entire model.

**Required fix.** Add explicit layer indices to the converter, model construction, sidecar, parameter counter, optimizer and reload checks. Retain the existing dense names for untouched layers and document the converted-key mapping. Support the 1,024-wide always-on residual control using the same seed and input slice bank. Preserve 16K context by default. Require exact shape, trainable-name and parameter-budget assertions before writing weights. Block mismatched or nonfinite parity results. An injected NaN produced a NaN parity score and the [current threshold check](../../../scripts/upcycle_dense_to_moe.py#L324) did not reject it. The parity test also substitutes the parent context for the output context.

### P0. The freeze policy and learning rates diverge from the plan

[Packed SFT](../../../trainer/train_packed_sft_pt.py#L328) trains every expert projection and the router when `--freeze_non_routed` is on. Its [parameter grouping](../../../trainer/train_packed_sft_pt.py#L144) gives these tensors a common multiplier. The [native trainer](../../../trainer/train_cublas.py#L477) uses the same broad predicate. The PyTorch [OPD](../../../trainer/train_opd.py#L1297) and [RLVR](../../../trainer/train_code_rlvr.py#L1120) paths reconstruct the student and do not reapply an adapter-only policy. Weight files do not preserve requires-grad flags.

In the two-layer CPU case, 26 tensors trained instead of the expected 10 after router activation. The router already had a nonzero gradient on the first backward with auxiliary loss enabled. Expert gate/up tensors changed by step two. Frozen shared parameters did stay unchanged. The [router calculation](../../../model/moe_dispatch.py#L409) returned BF16 probabilities after the trainer cast the entire model to BF16, despite the converter creating the router in FP32.

**Required fix.** Use one named trainability policy for SFT, RLVR and OPD. Assert an exact whitelist. Freeze shared, gate and up weights. Train only expert downs for the first ten updates, then add routers at their own rate. Keep router projection and softmax in FP32 outside autocast. Disable balancing during router warmup, set zero decay for new down matrices, persist the phase and optimizer groups, and check that no frozen tensor changes through resume. Do not assume a zero task gradient freezes a router with load-balancing loss or weight decay.

### P0 for the teacher comparison. MiniCPM5 is not interchangeable with the student

The [LCB driver](../../../scripts/eval_lcbv6.py#L565) calls the [Instinct checkpoint loader](../../../eval_llm.py#L68). The [prompt helper](../../../eval_llm.py#L286) passes `open_thinking`; the MiniCPM5 template consumes `enable_thinking`. With the real teacher tokenizer, the current LCB path left the thinking opener absent and ordinary tokenization started with two BOS tokens. The [distillation generator](../../../scripts/data_builder/generate_minicpm5_wasi_sft.py#L43) handles one BOS and the opener but uses only stop ID 130073. The teacher's generation config specifies 1 and 130073. The continuous generator currently expects one EOS ID.

On 16 short, independent list-operation prompts the generator's token IDs matched native chat templating 16/16. The BF16 CPU adapter matched native HF greedy first token on 14/16. The two disagreements had tied top HF logits. Maximum absolute logit difference was 0.625. Casting both loaded models to FP32 produced 16/16 first-token agreement and maximum difference 0.01782. This is a numerical parity warning. It does not establish an architectural defect or predict benchmark accuracy.

**Required fix.** Use a teacher-specific loader/template with both EOS values and consistent token accounting in prefill and decode. Compare 16 real independent coding prompts in both modes, including long inputs, stopping, answer extraction and execution. Keep the HF implementation as the reference. The [generator](../../../scripts/data_builder/generate_minicpm5_wasi_sft.py#L184) defaults to temperature 0.7, Hard-first ordering, Easy exclusion and a two-second judge. It drops long prompts. It is a training-data tool and cannot substitute for the locked benchmark.

## 2. Further correctness and cost risks

| Priority | Evidence | Action before use |
|---|---|---|
| P1 | [Release helper](../../../model/inference_runtime.py#L318) empties expert matrices whenever a stack exists. [Dispatch](../../../model/moe_dispatch.py#L417) reads those stacks only on eligible native/Triton paths. With a manually selected cached fallback on CPU, the next forward raised a size mismatch. A stack built with gradients enabled also retained the original parameter through autograd after release. | Only release when the actual forward consumes the detached stack. Keep fallback weights. Test cached, native, Triton and disabled paths. Measure free memory rather than counting nominal freed tensor bytes. |
| P1 | [SFT batching](../../../trainer/train_packed_sft_pt.py#L363) floors the number of optimizer steps, silently dropping a tail. Three blocks with accumulation four produce zero steps and still reach the final save. [Loss scaling](../../../trainer/train_packed_sft_pt.py#L473) weights microbatch means equally irrespective of supervised count. | Flush partial updates, measure the true supervised-token denominator, reject empty runs and assert row/token conservation for both arms. |
| P1 | [Resume](../../../trainer/train_packed_sft_pt.py#L381) silently starts fresh if the file is absent. It accepts a non-strict model, restores order but recomputes the cursor from current batch settings, and ignores the available [dataset fingerprint](../../../model/dense_cublas/sft_data.py#L55). [Pause](../../../trainer/train_packed_sft_pt.py#L526) clears markers before the save and never reopens the saved pair. | Fail closed on missing or incompatible resume. Persist data identity, batch geometry, cursor, scheduler, freeze phase, RNG and named masters. Save and reopen a matched pair before acknowledging pause. Simulate failed writes and compare the next batch and update against uninterrupted training. |
| P1 | [Router load and loss](../../../model/model_instinct.py#L450) include padded positions. Adding 24 pads to each of two identical 12-token sequences moved one expert's share from 22.9% to 41.0%. [Logging](../../../trainer/train_packed_sft_pt.py#L248) averages the latest loads across layers. | Exclude padding in both statistics and the auxiliary objective. Accumulate per-layer assignment counts over a defined window. Verify the dead-expert and 2×-uniform gates on valid tokens. |
| P1 | [SFT chunked CE](../../../trainer/train_packed_sft_pt.py#L83) builds every chunk's graph before backward. CPU saved-tensor hooks saw 24,576 unique FP32 vocabulary-shaped elements for 64 targets and vocabulary 128, identical for chunk sizes 8, 16 and 64 with z-loss. | Checkpoint or recompute the projection and CE. The observed scaling extrapolates to about 4.5 GiB at 16K fully supervised targets for this vocabulary. This is not a measured CUDA peak. |
| P1 | [OPD teacher setup](../../../trainer/train_opd.py#L1371) and [scoring](../../../trainer/train_opd.py#L1712) still execute with zero OPD weight. Neither trainer exposes the planned identical saved-rollout comparison. [Unpacked RLVR](../../../trainer/train_code_rlvr.py#L995) omits the auxiliary term present in the packed path. | Bypass teacher loading and scoring when disabled. Replay a fixed set of token IDs, old log-probs, group IDs, masks, rewards, teacher scores and seed. Verify zero-pass, mask, and packed/unpacked equivalence. |
| P1 | The [native config reader](../../../trainer/train_cublas.py#L145) rejects the real Stage 4B sidecar with converter overrides because the strict [schema](../../../model/dense_cublas/config.py#L16) rejects retained HF metadata. Tiny PTH → NPZ → PyTorch parity passed, which does not test this CLI. Native checkpoint modes 3–5 also reject MoE. | Export a canonical native config, validate the actual sidecar through the trainer, and keep the native path behind a mode-2 parity check. |
| P1 | [Native split Muon](../../../model/dense_cublas/muon.py#L129) maps a valid routed scale of 0 to 1 through a truthiness fallback. The [optimizer metadata](../../../model/dense_cublas/optim.py#L419) omits this setting. | Preserve literal zero and verify resumed scaling for both router and experts. The original dense Muon restart should not be reused as the adapter control. |
| P2 | [LCB reuse](../../../scripts/eval_lcbv6.py#L1097) checks only for a metrics file. [Union calculation](../../../scripts/eval_lcbv6.py#L966) uses the observed set of IDs as denominator. | Require a matching checkpoint, tokenizer, shard hashes, context, sampling settings and complete identical ID sets. Use fresh prefixes. Report the two single-attempt modes separately. |
| P2 | [Converter import](../../../scripts/upcycle_dense_to_moe.py#L28) changes CUDA visibility for the whole process if initially unset. The converter is imported by GPU tests. | Move the CPU-only default into CLI setup. Confirm CUDA visibility before test collection. |

## 3. Evidence and release order

**Passed:** 84 focused CPU tests, seven CUDA cases skipped. A separate tiny two-layer BF16 conversion matched the dense logits exactly, loaded strictly, and matched again after a PTH → NPZ → PyTorch round trip. Two synthetic packed updates preserved the frozen shared tensors. These are narrow checks, not full Stage 4B training or benchmark acceptance.

1. Run the existing dense baseline using the explicit [plan commands](REPORT.md), a clean prefix and PYTHONUTF8=1. Repair and calibrate the teacher adapter independently.
2. Fix stack refresh and lifetime, selective placement, the dense control, frozen optimizer groups and resume safety. Require the CPU regressions above to pass.
3. On an idle GPU, check grouped versus reference outputs and gradients, cache pointer stability across optimizer updates, CUDA graph replay, checkpoint reload, BF16 greedy parity, valid-token router load, peak VRAM and throughput. Verify the real Stage 4B sidecar. Only then spend the pilot budget.
4. Validate independent data splits, deduplication, post-tokenization final-answer retention, WASI execution, identity review and the 8M-token manifest. The presence of the teacher smoke output does not establish a completed pilot corpus.

**Reproduction from the repository root, PowerShell.** The direct-root finder and tests directory workaround address the Windows sharing violation. Probe scripts are local scratch files. They do not modify the production code or the real checkpoints.

```powershell
$env:PYTHONUTF8='1'
$env:CUDA_VISIBLE_DEVICES='-1'
$env:OMP_NUM_THREADS='4'
$env:PYTHONPATH="$PWD\scripts\_win_root_finder;$PWD"
python -m pytest --rootdir=tests --confcutdir=tests tests/test_moe_upcycling.py tests/test_moe_dispatch.py tests/test_moe_router_training.py tests/test_opd_trainer.py tests/test_opd_length_curriculum.py tests/test_muse_distillation.py tests/test_lcbv6_pass_k.py tests/test_rlvr_eval_optimizations.py --skip-gpu -q --disable-warnings --tb=short
python tmp/cpt_m10/lcb60_audit/cache.py
python tmp/cpt_m10/lcb60_audit/memory.py
python tmp/cpt_m10/lcb60_audit/roundtrip.py
python tmp/cpt_m10/lcb60_audit/teacher.py
```

