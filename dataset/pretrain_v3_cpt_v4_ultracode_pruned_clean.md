# Instinct V3 1B · CPT v4 · Pruned UltraCode

Use `dataset/cpt_v3_v4_ultracode_pruned_clean_xz` for the cuBLAS pretrainer. The Parquet copy at `dataset/pretrain_v3_cpt_v4_ultracode_pruned_clean.parquet` contains the same examples and provenance. Train on one representation. The 7B mixture and 4.096B first pass are separate alternatives with overlapping material.

## Dataset

- 4,000,000,000 model_v3 tokens including BOS 1 and EOS 2, globally shuffled with seed 20261223. All 2,731,726 documents are whole. 98.29% of tokens occur in documents no longer than 4,096 tokens.
- Source is exclusively [OpenBMB UltraData-Code L3](https://huggingface.co/datasets/openbmb/UltraData-Code), revision `8ce985cfd4522832c8b986e05968c87fffa0c66a`. The source exercises include explanations, solutions and tests. No chat distillation, separate R1 reasoning, execution trace or math sources were added. Upstream teacher identity is not established for each individual exercise.
- Python accounts for 1.225B tokens, C++ 756M, Go 547M, JavaScript 518M, Java 488M, Rust 213M, Ruby 133M, PHP 71M and C# 48M. Topic tags are approximate keyword matches. The mix includes foundational exercises and applications. Difficulty labels are unavailable.
- Against the first pass, 2,501,158 document IDs stayed, 194,787 left, and 230,568 shorter alternatives entered. Training on both versions would duplicate much of the corpus.

## Cleaning and selection

The CPU build scans 101 cached shards. It excludes exact prior Stage 1, Stage 2 and CPT v3 document IDs, malformed records, model identity claims, thinking markers, missing solutions, suspicious repetition and matching benchmark content. It validates extracted Python syntax without executing code. Other languages receive structural checks. This is not an execution-verified corpus.

Of 3,228,894 initial candidates, 41,372 failed the first syntax or repetition screen. The next pass dropped 220,726 probable near-duplicates, 49,712 sparse or repetitive records, 38,130 off-topic records and 4,757 scaffolding or noise hits. The near-duplicate check compares sketches of normalized word five-grams. It looks for at least 26 shared values among the 32 smallest hashes, using four two-hash lookup bands and a bounded candidate list. This is approximate and cannot guarantee semantic uniqueness.

The normalized five-gram screen folds ASCII case and collapses digit runs. Retained records have at least 32 normalized words and a unique five-gram fraction of at least 0.74. Legitimate boilerplate can also trigger this rule. The earlier 7B corpus had 235,312 documents below 0.70 by the same diagnostic. Filtering the training text cannot guarantee a reduction in generated loops.

Selection rejects SFT or RL training prefix matches, limits each normalized first-65-word prompt group to one document, and prioritizes Python, algorithmic methods, edge cases and complexity explanations. The 18,814 distinct holdout texts cover both V3 benchmark lists and RLVR validation sets. Checks use exact matches, n-grams and selected signatures. Paraphrases can evade them.

## Evaluation context

The archived OPD cycle 2 step 151 run on LiveCodeBench latest-175 at 16K produced no extracted code for 115 of 132 Medium/Hard problems. All 122 capped responses across difficulties showed severe repetition. The later Muse off-policy C3 final evaluation had 57 Medium/Hard no-code outcomes at 16K but passed only seven Medium and zero Hard across three modes. Both completion and correctness matter. The checkpoint evidence does not isolate a teacher as the cause. Evaluate a fixed downstream SFT probe on the same tasks, decoding modes and seeds before drawing conclusions about CPT.

## Build and validation

The compact audit is `dataset/pretrain_v3_cpt_v4_ultracode_pruned_clean.report.json`. Detailed logs and JSONL are under `dataset/v3_wsd_50b/cpt_v4_ultracode_pruned/`. Rebuild the candidate pool with the lessons, compile-check and screen steps from the [initial pass](pretrain_v3_cpt_v4_ultracode_clean.md). Run the following from the repository root in a fresh build workspace. Existing assembled outputs are protected against overwrite.

```powershell
$env:RAYON_NUM_THREADS=24
$env:CPT_V4_NAME='pretrain_v3_cpt_v4_ultracode_pruned_clean'
$base='dataset/v3_wsd_50b/cpt_v4_ultracode'
$u='dataset/v3_wsd_50b/cpt_v4_ultracode_pruned'
$dir='scripts/data_builder/compcode_builder'
$exe="$dir/target/release/examples/cpt_v4_build.exe"
$rep="$dir/target/release/examples/cpt_v4_repetition.exe"
cargo build --release --manifest-path "$dir/Cargo.toml" --features pruned --example cpt_v4_build --example cpt_v4_repetition
& $rep prune "$base/lessons" $u
& $exe select 1 4000000000
& $exe assemble
& $exe audit
& $rep "$u/$env:CPT_V4_NAME.jsonl" "$u/repetition.json"
python scripts/pack_xz_shards.py -i "$u/$env:CPT_V4_NAME.u16" -o dataset/cpt_v3_v4_ultracode_pruned_clean_xz --threads 20 --xz-level 1 --shard-workers 2 --no-xz-cli
$dc='dataset_compiler/target/release/dataset_compiler.exe'
& $dc compile -i "$u/$env:CPT_V4_NAME.jsonl" -o "dataset/$env:CPT_V4_NAME.parquet" --format pretrain --align-chunk-bytes 1GiB --threads 12 --compression-level 3
& $dc verify "$u/$env:CPT_V4_NAME.jsonl" "dataset/$env:CPT_V4_NAME.parquet" --rows 2731726
```

