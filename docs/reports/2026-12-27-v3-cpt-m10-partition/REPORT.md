# CPT v6 L3CoT v2 m10 dataset partition

**Decision.** Start the comparison from the same m10 weights in two independent runs. Allocate 15% of pilot tokens to short Python exercises with checked examples. Keep the other 85% identical across arms. The two arms are alternatives. Concatenating them would repeat 41,765,203 tokens.

## Evidence from the checkpoint

Both local m10 files match the NPZ and PTH SHA-256 values in the [archived step 3,000 evaluation](../2026-12-26-v3-cpt-v6-l3cot-v2-500m-eval/v3_cpt_v6_l3cot_v2_m10_step3000_benchmark_summary.json). That run used a 32-layer dense model, width 1,536, 16K context, model_v3 tokenizer and BF16 inference. Its weight check reported no NaN or Inf across 354 tensors. This investigation used CPU analysis of the saved generations and grades. Neither new arm has been trained.

| Greedy pass@1 | m10 | Minimum to meet target | Net additional passes |
|---|---:|---:|---:|
| HumanEval Base | 102/164 (62.20%) | 112/164 (68.29%) | 10 |
| MBPP Base, zero-shot, 384 generated tokens | 256/378 (67.72%) | 333/378 (88.10%) | 77 |
| MBPP+ | 209/378 (55.29%) | Track separately | — |

- **Example use.** Replaying the literal assertion in each MBPP prompt against the sanitized output passed all 256 Base successes. Of 122 Base failures, 79 failed the visible assertion, 26 raised other errors or trapped, and 17 passed the visible example. The literal check is a diagnostic, separate from official scoring. Across the official failures, 94/122 MBPP and 50/62 HumanEval errors were assertions.
- **Data mismatch.** At the sequential 3,000-window cutoff, 30,141 source documents had started. Of 22,543 Python rows, 20,990 had an assertion line, 822 contained a doctest marker, and zero started with a triple-double-quoted prompt containing an assertion line. The v2 builder explicitly rejects many assertions before a definition. Assertions in a prompt are useful conditioning information. Standalone executable tests before the function would be invalid. The new format keeps these separate. This association motivates the experiment and does not establish a causal effect.
- **Why branch at m10.** Against m10, step 15,000 gained 7 and lost 12 HumanEval passes, and gained 8 and lost 13 MBPP passes. The union of v4 final, v5 m12, m10, m20, m30 and m39 covered 116 HumanEval and 294 MBPP problems. Even perfect task-by-task selection among these six saved responses falls 39 MBPP passes short. This comparison says nothing about a model capacity limit. [Paired counts and diagnostics](diagnosis.json)

## Training partition by token count

Each arm has **49,149,001 tokens** including BOS/EOS. At sequence length 16,384, stride 16,383 and batch size one, this is exactly 3,000 windows or 500 optimizer updates at accumulation six. Both arms use the same tokenizer and independent selection and shuffle keys with seed 20261226.

| Content | Pilot share | Pilot rows | Pilot tokens | Control share | Reason |
|---|---:|---:|---:|---:|---|
| Short specification, one visible assertion, complete function | 9% | 19,195 | 4,423,092 | 0% | Connect examples to argument order, constraints and return values |
| Signature, docstring, two doctests, implementation | 6% | 14,039 | 2,960,706 | 0% | Practice completing a supplied function from its contract |
| UltraData L3 Python with Args and Returns | 45% | 17,212 | 22,116,351 | 60% | Retain longer Python reasoning and function structure |
| Competitive Python | 5% | 1,544 | 2,455,401 | 5% | Retain algorithmic variety |
| UltraData Math and FineMath | 15% | 5,123 | 7,369,704 | 15% | Support arithmetic and boundary reasoning |
| English prose, multi-style and QA | 20% | 6,378 | 9,823,747 | 20% | Support specification reading and general language |
| **Total** | **100%** | **63,491** | **49,149,001** | **100%** | 36,002 control rows |

Shares are rounded. The 9% allocation uses most of the 4.74M available checked specification tokens without repeating them. The 6% allocation adds a second completion format. Together these short exercises already account for 52.3% of pilot rows. The 15% math and 20% English shares are experimental choices motivated by the earlier regression analysis, held fixed in both arms. This comparison measures the combined change in source, length and format. It cannot isolate each change.

The control replaces 33,234 exercises with 5,745 additional L3 Python records. All 30,257 shared rows retain the same relative order. The shorter pilot records introduce more masked document boundaries, leaving 49,085,510 useful targets versus 49,112,999 in control. Maximum per-component deviation in five equal token intervals was 0.89 percentage points for pilot and 0.97 for control.

## Development and final test

| Partition | Specification | Docstring | Use |
|---|---:|---:|---|
| dev.jsonl | 512 | 512 | Compare checkpoints at the same update counts |
| test.jsonl | 512 | 512 | Evaluate once after freezing the choice |

Use only the prompt field as input. Report visible pass rate and all-check pass rate separately per format. Keep reference completions and hidden assertions out of prompts and training. Each reserved name is unique across splits. The builder excludes names defined in the entire v2 corpus from reservation and removes matching definitions from both arms. It also caps source families, normalized prompt keys and code hashes. This cannot rule out related problems under other names or natural-language hints in source descriptions.

Use the same m10 initialization, fresh data cursor, optimizer settings, learning-rate schedule, embedding scale and decode settings for both runs. Compare m10 and both arms on dev at 1,000, 2,000 and 3,000 microsteps, using the mean of both formats’ all-check pass rates for selection. Prefer m10 if neither arm improves it. Inspect paired gains and losses. If only visible-example accuracy improves, investigate overfitting before scaling. Freeze the selection before running the reserved test and the standard benchmark suite. Report MBPP+ alongside Base and retain GSM8K and WikiText-2 as regression checks.

## Provenance and checks

- The background comes from the audited v5 pool. The parent of the m10 branch is v4 final. The builder uses the S1–v4 exact index and excludes every one of the 306,538 v2 documents, including the unused suffix. It also compares prompt and Python code keys to v2.
- The exercise source is KodCode/KodCode-V1, 15 train shards, 484,097 input rows. The caution shard was excluded. Repository metadata labels this source CC-BY-NC-4.0/Apache-2.0. Treat the pilot and reserved sets as noncommercial research material pending a license review. The audit records shard digests where the source revision is main.
- The AST pass requires a passing source trial, similarity below 0.80, a single top-level function plus allowed imports, and at least three distinct literal calls with at least two distinct expected outputs. It executes the reconstructed text and extracted checks in WASI. The final pass retained 99,576 candidates before Rust filtering, including 54,646 docstring candidates. One earlier run accepted one more candidate. The saved checked pool fixes this variation. The pilot exercises passed 250,302 source assertions. Their checks cannot prove correctness for untested inputs. Background solutions did not undergo this new execution check.
- The Rust gate screened text against 18,814 positive holdout controls, benchmark function names, SFT/RLVR history and identity rules. It applied the existing historical near-duplicate index to new exercises. The final identity triage found zero candidates across both JSONL and both Parquet files. The builder rejected 118 exercise rows on identity grounds. Benchmark data only contributed exclusions and diagnostics.
- Both JSONL-to-Parquet conversions were verified across every row with zero mismatches. Both XZ streams matched their raw token arrays window by window. Both reserved sets passed all 15,261 reference assertions. A replay from the saved checked shards reproduced both arms and both reserved file hashes. [Build audit](audit.json) and [stream checks](check.json)
- On this machine 20 Rust workers accrued about 40 CPU seconds during a two-second parallel scan sample. Each output stream is written sequentially. The native compiler parsed with 16 threads and the XZ packer used 16 compression threads. No GPU training was started.

## Local artifacts and reproduction

The trainer inputs are the individual directories `dataset/cpt_v3_m10_pilot_clean_xz` and `dataset/cpt_v3_m10_control_clean_xz`. The JSONL, raw u16, Parquet, development, test and audit files are in `dataset/v3_wsd_50b/cpt_m10`. Never point a trainer at that mixed directory. Generated corpora remain ignored by Git.

Run from the repository root with the local files listed in the audit. To replay the frozen selection with the existing intermediate files, run just the branch subcommand. A full source refresh replaces the scratch pool. An existing published build redirects the new branch output to `tmp/cpt_m10/replay` and checks it against the original.

```powershell
$env:RAYON_NUM_THREADS = '20'
$builder = 'scripts/data_builder/compcode_builder'
cargo test --release --manifest-path "$builder/Cargo.toml" --example cpt_v6_build
cargo build --release --manifest-path "$builder/Cargo.toml" --example cpt_v6_build
$exe = "$builder/target/release/examples/cpt_v6_build.exe"
& $exe branch-source
python -m scripts.data_builder.cpt_m10_examples
& $exe branch
python -m scripts.analyze_cpt_m10
```

On a fresh build, package and check the two arms separately.

```powershell
$d='dataset/v3_wsd_50b/cpt_m10'; $a=Get-Content $d/audit.json -Raw | ConvertFrom-Json; foreach ($label in 'pilot','control') {
    $p="$d/${label}_clean"
    python scripts/pack_xz_shards.py -i "$p.u16" -o "dataset/cpt_v3_m10_${label}_clean_xz" --xz-level 1 --threads 16 --vocab-size 24576 --eos-id 2
    if ($LASTEXITCODE){exit $LASTEXITCODE}
    dataset_compiler/target/release/dataset_compiler.exe compile -i "$p.jsonl" -o "$p.parquet" --threads 16 --format pretrain
    if ($LASTEXITCODE){exit $LASTEXITCODE}
    dataset_compiler/target/release/dataset_compiler.exe verify "$p.jsonl" "$p.parquet" --rows $a.$label.rows
    if ($LASTEXITCODE){exit $LASTEXITCODE}
    python scripts/data_builder/filter_anomaly_candidates.py "$p.jsonl" "$p.parquet" --profile identity --output "$d/${label}_review.jsonl"
    if ($LASTEXITCODE){exit $LASTEXITCODE}
}
python -m scripts.data_builder.check_cpt_m10
```
