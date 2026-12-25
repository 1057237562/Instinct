# Instinct V3 1B CPT v4 · UltraCode

Use `dataset/cpt_v3_v4_ultracode_clean_xz` as the local cuBLAS pretraining data path. The equivalent Parquet is `dataset/pretrain_v3_cpt_v4_ultracode_clean.parquet`. Choose one representation. The previous 7B and 4.096B mixtures remain separate.

## Why this mix

On LiveCodeBench v6 latest-175 the OPD cycle 2 step 151 run at 16K produced no extracted code on 115 of 132 Medium/Hard problems. All 122 capped generations across all difficulties fell below 0.70 normalized word five-gram diversity. The later Muse off-policy C3 final run produced no code on 57 of 132 and passed only seven Medium and zero Hard across three modes. Each mode had one sample per task. Completion and correctness both need measurement. These observations cannot establish that one teacher caused looping.

The previous 7B release had 100,795 documents containing an added analysis section, representing 556,053,579 tokens including problem and solution. Multiple teachers contributed. The filtering pipeline now uses [OpenBMB UltraData-Code L3](https://huggingface.co/datasets/openbmb/UltraData-Code) exclusively, revision `8ce985cfd4522832c8b986e05968c87fffa0c66a`. It preserves the source's concise explanations, code and tests. It admits no separate chat, R1 CoT, unit-test trace, execution trace, math or teacher-distillation sources. Upstream generator identity is not attested per document.

## Contents

The 2,695,945 documents contain 4,096,000,000 tokens from `model_v3/tokenizer.json`, including BOS 1 and EOS 2 per document. Documents were selected whole and globally shuffled with seed 20261223. 98.18% of tokens are in documents of at most 4,096 tokens. Python contributes 1.287B, C++ 790M, Go 560M, Java 509M, JavaScript 472M and Rust, Ruby, PHP and C# another 477M combined.

The algorithm hints are based on text matches. For example, graph, search, dynamic programming and tree hints account for 356M, 314M, 185M and 171M tokens respectively. About 48% have the broad fundamentals label. The corpus covers prerequisites and applications across difficulty levels. There are no calibrated Medium/Hard labels.

## Quality and limitations

- Removed exact matches to Stage 1, Stage 2 decay and CPT v3 document fingerprints. Reuse of earlier candidate pools and overlap with alternative CPT recipes are possible. One normalized prompt prefix (1,111 tokens) also appears in the SFT/RL training index.
- Limited each normalized first-65-word prompt key to one document. Related problems can survive paraphrasing. Protected benchmark and RL validation texts were screened separately.
- Applied identity and scaffold filters, rejected repeated lines and low-diversity content, and removed explicit thinking tags and analysis headers. The additional screen hashes normalized ASCII word five-grams, folds digit runs, and exempts fewer than 30 words. Repeated tests can also trigger it. The older 7B corpus had 235,312 rows below 0.70 using this screen. The new corpus has zero. This is a dataset metric, not a guarantee about generated output.
- Compiled extracted Python solution sections without executing them. Other languages received structural filters. Correctness against test suites is unestablished.
- The Parquet file has 15 aligned row groups and 16 fields. The compact audit is `dataset/pretrain_v3_cpt_v4_ultracode_clean.report.json`. The retained JSONL, raw tokens and detailed logs are in `dataset/v3_wsd_50b/cpt_v4_ultracode/`.

## Reproduction

Run from the repository root using a separate build workspace with the same local source caches, prior fingerprints and SFT/RL indices. The assembly command creates new files and refuses to replace existing outputs.

```powershell
$env:RAYON_NUM_THREADS=24
$env:CPT_V4_NAME='pretrain_v3_cpt_v4_ultracode_clean'
$u='dataset/v3_wsd_50b/cpt_v4_ultracode'
$dir='scripts/data_builder/compcode_builder'
$exe="$dir/target/release/examples/cpt_v4_build.exe"
$rep="$dir/target/release/examples/cpt_v4_repetition.exe"
cargo build --release --manifest-path "$dir/Cargo.toml" --features ultracode --example cpt_v4_build --example cpt_v4_repetition
New-Item -ItemType Directory -Force $u
& $exe lessons
python scripts/data_builder/cpt_v4_compile_check.py --work $u lessons
& $rep screen "$u/lessons"
& $exe select 1 4096000000
& $exe assemble
& $exe audit
& $rep "$u/$env:CPT_V4_NAME.jsonl" "$u/repetition.json"
python scripts/pack_xz_shards.py -i "$u/$env:CPT_V4_NAME.u16" -o dataset/cpt_v3_v4_ultracode_clean_xz --threads 20 --xz-level 1 --shard-workers 2 --no-xz-cli
$dc='dataset_compiler/target/release/dataset_compiler.exe'
& $dc compile -i "$u/$env:CPT_V4_NAME.jsonl" -o "dataset/$env:CPT_V4_NAME.parquet" --format pretrain --align-chunk-bytes 1GiB --threads 12 --compression-level 3
& $dc verify "$u/$env:CPT_V4_NAME.jsonl" "dataset/$env:CPT_V4_NAME.parquet" --rows 2695945
```

