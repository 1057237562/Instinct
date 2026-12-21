# CPTv2 live dataset handoff • 2026-12-19

The balanced run started from Stage 2 final. This change preserves its consumed history and replaces only a future suffix. The local 3B CPTv3 candidate is a source of selected rows. It has never been installed wholesale on this run.

| Segment | Documents | Tokens | Share of new suffix |
|---|---:|---:|---:|
| Preserved prefix | 1,435,911 | 1,920,743,141 | — |
| Contest solutions | 151,000 | 352,096,791 | 32.62% |
| Execution, correction and repair | 149,604 | 209,267,799 | 19.39% |
| Python functions and algorithms | 370,532 | 139,892,188 | 12.96% |
| Math | 210,905 | 248,720,379 | 23.05% |
| English, Chinese and general text | 112,786 | 129,279,702 | 11.98% |
| **Replacement** | **994,827** | **1,079,256,859** | **100%** |

The new suffix has 65% code-related tokens. The previous recipe included 28.5% raw repository Python and no dedicated contest lane. The old raw Python and unchecked exercise lanes have no quota in the replacement. The original prefix still contains them. The shuffle uses seed 20261219 and whole records only. All six shard lengths, total budget of 3,000,000,000 tokens and 183,116 training windows stay fixed.

## What was checked

- Downloaded 39 Parquet files from [X-Coder-SFT-376k](https://huggingface.co/datasets/IIGroup/X-Coder-SFT-376k/tree/06a0ef70fd7ce864b28ca059a1d92246df26613c/data), checked all 7,657,966,060 bytes against per-file LFS SHA-256 values and retained the originals locally. Of 292,144 rows, 276,448 met the initial code filter and 244,162 were considered for testing. 151,348 passed the first screen, which allowed upstream-verified rows with no parsed examples. **The final selection requires at least two parsed and passing visible cases even on that split.** The selected 49,099 different problems passed 98,638 examples in isolated WASI. They contribute 117,557,761 tokens. Reasoning before the closing think tag was stripped. One passing solution was kept per normalized prompt.
- The separate function screen began with 959,110 candidate records. Of 473,488 eligible for WASI checks, 222,113 passed and 194,787 raised assertion errors. Other rejects include exceptions, timeouts and invalid syntax. Removed the assertion lists from training targets. Excluded 42,600 screened examples whose original text IDs occurred in CPTv2. The final 167,184 direct and worked functions each passed at least three distinct assertion lines.
- Included 454,853 records from the separately built CPTv3 corpus, limited to selected contest, algorithm, execution and repair lanes. The published local source audit was used for those records. They did not receive a new hidden-test run. The remaining 323,691 records are original math/general documents starting at offset 2B or later. None of the selected text IDs occur in the prefix. Blank Cosmopedia IDs and nine shared FineMath page URLs make source ID alone unsuitable for detecting repeats. Texts differ. The audit cannot exclude paraphrases or overlapping web passages.
- The [Rust processor](../../../scripts/data_builder/v3_wsd_builder/examples/cpt_tail.rs) applied the existing stage indexes and protected prompt keys to the new sources. Its first X-Coder screen rejected 3,437 holdout hits and 1,377 looping texts. A second check across all four candidate groups rejected 351 more holdout hits, 216 scaffold/header cases and 260 teacher artifacts. Reviewed a 1.11B-token superset with the local independent Rust auditor. Zero detected holdout hits, raw L2, forbidden headings or scaffolds. The V3 holdout self-test matched 2,916/2,916 including all 1,055 LCB tasks. The expanded SFT self-test matched 18,272/18,299 with 27 prompts below eight words. Exact matches have a separate check for short prompts. This is a filter-based result with incomplete semantic coverage.
- A broad identity screen reduced review to 888 candidate texts. The identity CLI returned 31 flags. Review distinguished factual names from boilerplate, injected ads and self-identification. Nineteen rows were excluded on review. The independent audit flagged 133 records in the superset. Of these, 130 had word-prefix matches such as “as an aid” or “as an aircraft”, two described a fictional AI in third person, and one had the dialogue label “Claude” for a character in Paris. These were retained as false positives where selected. The final suffix includes 130 of the 133.
- Source hashes, row counts, revisions, the selected text-ID manifest hash and output SHA-256 values are in [dataset.json](dataset.json). Several CPTv3 records use upstream revision `main`. The pinned local input hashes identify those snapshots. The original raw and cleaned artifacts stay outside Git.

## Training state and storage

1. Staged the three changed shards separately. Verified compressed and raw hashes remotely and compared the retained segment of shard 3 with the trainer's decoded cache through the terminating EOS. Shards 0–2 are unchanged hard links. The new stream begins at zero-based token offset 1,920,743,141, 221 tokens into the window for step 117,241.
2. The trainer completed its accumulation and saved paired weights and full state at step 117,042. The watcher recorded pause exit 42. The resume cursor was [3, 306886350] with 19,341 optimizer updates, zero accumulated microsteps, scale 1.0, and 1,917,616,128 processed tokens. The stream position is 1,917,499,086 because consecutive windows share one token.
3. Preserved the full original archive and rewrote just `progress.data_options.xz_fingerprint` in a new copy. Verified matching progress and all 355 model entries against the weights, all 1,063 array sizes and CRCs against the original resume, full ZIP integrity and metadata equality except that field. The old cache directory was set aside. The dataset directories were atomically exchanged under the watcher lock and the migrated state was atomically published. The two filesystem changes occurred while the trainer was paused.
4. The same watcher resumed step 117,042 with the same tier, Muon state, RNG, precision, 16K packing, accumulation, learning rate schedule and data path. The live decoded shard 3–5 SHA-256 values match the independently assembled local uint16 stream. The first logged interval after the switch was step 117,252, loss 0.939888 and learning rate 0.00001558. This confirms data consumption only. The next normal scheduled checkpoint is step 120,000.

| Artifact | Path |
|---|---|
| Active remote XZ | `/root/autodl-tmp/dataset/pretrain_v3_cpt_v2_16k_bal_3b_xz` |
| Original remote XZ | `/root/autodl-tmp/cpt_fresh_1219/previous_xz` |
| Original remote resume, launcher, log and state | `/root/instinct-runtime/checkpoints/_archive/pre_fresh_117042/` |
| Remote migration hashes | `/root/autodl-tmp/cpt_fresh_1219/migration.json` |
| Local SHA-verified pause weights | `checkpoints/_archive/cpt_v2_bal_step117042_before_fresh/pretrain_v3_cpt_v2_16k_bal_3b_1536.npz` |
| Local replacement stream | `dataset/cpt_v3_v2_bal_lcb_fresh_clean_xz/` |
| Local row selection, audit, raw sources, development data | `dataset/v3_wsd_50b/cpt_fresh_1219/` |

For a rollback, first save and pause the current run and archive the new progress. The original dataset and the original step-117,042 full state belong together. Restoring them creates a separate continuation from that step. Never point a later cursor into an incompatible tail. Keep enough free space for the next 8.61 GB temporary resume. Immediately after migration the root volume had 10.22 GB free and the data volume 13.28 GB free. Avoid extra artifacts on the root volume.

## Reproducing the data checks

The ignored work directory contains `raw/verified_hashes.json`, per-shard status reports, `audit.json`, `audited_pool_clean.jsonl`, `selection_clean.tsv`, `pools.json`, the two `*.gather.tsv` plans and `dev.tsv`. The selection records the source pool, original ordinal, offset, length, text ID, problem key and absolute destination offset. For unstructured documents the problem key can be a document fingerprint or a first-line proxy. Each of the 994,827 keys is unique. The retained inventory supports regeneration without recontacting the remote host.

Run from the repository root with the local prepared inputs and a new empty output location. The Rust gather reads the listed uint16 sources into memory and processes the plan in bounded batches. The review used 13 workers, with 13 threads each accumulating about 12 CPU seconds in the first measured interval. The four passes processed 1,217,260 candidates in 70.6 seconds. Compression used the repository packer and native liblzma with separate streaming writes. Its throughput differs from the Rust review.

```powershell
$project = 'scripts/data_builder/v3_wsd_builder'
$work = 'dataset/v3_wsd_50b/cpt_fresh_1219'
$env:RAYON_NUM_THREADS = '13'
cargo test --release --locked --manifest-path "$project/Cargo.toml" --example cpt_pool --example cpt_tail
cargo build --release --locked --manifest-path "$project/Cargo.toml" --example cpt_tail
$tool = "$project/target/release/examples/cpt_tail.exe"
& $tool review "$work/recheck.tsv" dataset/v3_wsd_50b/holdouts_v3.jsonl dataset/v3_sft_sources/holdouts_v3_sft.jsonl "$work/contest.jsonl" "$work/passed.jsonl" "$work/v2.jsonl" "$work/v3.jsonl"
& $tool gather "$work/pools.json" "$work/bridge.gather.tsv" "$work/recheck_bridge.u16"
& $tool gather "$work/pools.json" "$work/main.gather.tsv" "$work/recheck_main.u16"
```

The bridge contains 226,740,507 whole-document tokens through offset 2,147,483,648. The main segment contains the remaining 852,516,352 tokens. Place the bridge after the original shard 3 prefix and split the main segment after 536,870,912 tokens. Pack changed shards with `scripts.pack_xz_shards.write_shard_atomic`, level 2, verification on, no external XZ CLI. Keep the original first three level-6 shards. Compare uncompressed hashes with the manifest.

The development prompt files under `dev/` are separated from their judge files. All 1,024 function references and 1,024 stdio references passed. Two stdio cases required individual retries after guest batch limits. Use the prompts alone for generation, with the judge side kept out of training.
