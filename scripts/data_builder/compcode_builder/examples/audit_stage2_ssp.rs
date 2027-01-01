#![recursion_limit = "256"]
//! Multithreaded 24-core Rust auditor for Instinct V3 SSP Stage 2 (`instinctv3_sft_ssp_v6_32k_clean`).
//!
//! Audits 100% of all 436,666 Stage 2 examples (especially the 34,941 `hard_14k` and 18,792
//! `extreme_30k` rows) across 6 dimensions:
//!   1. Exact lane x source x interface breakdown
//!   2. True external algorithmic difficulty (matched against rlvr_v4, LeetCode, TACO, APPS,
//!      open_r1_codeforces Elo ratings, and code_contests)
//!   3. Final-code structural complexity & overthinking ratio (reasoning_tok / code_tok)
//!   4. Repetition (global & tail-1024 digit-normalized unique 5-gram ratio), self-verification
//!      bloat, algorithm restarts/pivots, embedded draft code blocks, and verification tail
//!   5. Reasoning length relative to shorter solutions for the EXACT SAME problem across Stage 1 U Stage 2
//!   6. True novelty vs Stage 1 exact-trace replay & same-problem replay
//! Also exports a stratified matched set (`wasi_audit_candidates.jsonl`) linked to `rlvr_v4`'s
//! 16,177 100%-WASI-preverified test suites for executable correctness verification.

#[path = "../src/v3"]
pub(crate) mod v3 {
    pub mod decontam;
}

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use aho_corasick::{AhoCorasick, AhoCorasickBuilder};
use anyhow::{Context, Result};
use arrow_array::{Array, Float64Array, Int32Array, Int64Array, LargeStringArray, StringArray};
use clap::Parser;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

use v3::decontam::FlatWords;

#[derive(Parser, Debug)]
struct Args {
    #[arg(long, default_value = "D:/AI/Instinct")]
    root: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/dataset/instinctv3_sft_ssp_v6_32k_clean")]
    stage2_dir: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/dataset/instinctv3_sft_ssp_v6_16k")]
    stage1_dir: PathBuf,
    #[arg(long)]
    out_dir: PathBuf,
    #[arg(long, default_value_t = 24)]
    threads: usize,
}

#[derive(Deserialize)]
struct ProvRow {
    lane: String,
    source: String,
    teacher: u8,
    thinking: bool,
    is_fn: bool,
    tokens: usize,
    reasoning_tokens: usize,
    #[serde(default)]
    hesit_per_1kch: f64,
    problem_hash: String,
}

#[derive(Clone, Debug)]
struct DiffMeta {
    tier: u8, // 1=easy, 2=medium, 3=med_hard, 4=hard, 5=very_hard
    cf_rating: Option<i32>,
    origin: &'static str,
    platform: String,
    rlvr_id: Option<String>,
    rlvr_is_fn: Option<bool>,
}

pub(crate) fn tier_name(t: u8) -> &'static str {
    match t {
        1 => "easy",
        2 => "medium",
        3 => "med_hard",
        4 => "hard",
        5 => "very_hard",
        _ => "unmatched",
    }
}

fn cf_bucket(r: i32) -> &'static str {
    if r <= 1200 {
        "cf_<=1200_easy"
    } else if r <= 1500 {
        "cf_1300-1500_easy_med"
    } else if r <= 1800 {
        "cf_1600-1800_med"
    } else if r <= 2100 {
        "cf_1900-2100_med_hard"
    } else if r <= 2400 {
        "cf_2200-2400_hard"
    } else {
        "cf_2500+_extreme"
    }
}

fn cf_rating_to_tier(r: i32) -> u8 {
    if r <= 1300 {
        1
    } else if r <= 1800 {
        2
    } else if r <= 2100 {
        3
    } else if r <= 2400 {
        4
    } else {
        5
    }
}

pub(crate) fn extract_question_body(user_content: &str) -> &str {
    let s = user_content
        .strip_prefix("### Question:\n")
        .or_else(|| user_content.strip_prefix("### Question:"))
        .unwrap_or(user_content);
    let end = s
        .find("\n\n### Format:")
        .or_else(|| s.find("\n### Format:"))
        .or_else(|| s.find("\n\n### Answer:"))
        .unwrap_or(s.len());
    s[..end].trim()
}

pub(crate) fn extract_last_python_code(ans: &str) -> String {
    let mut blocks: Vec<String> = Vec::new();
    let mut in_b = false;
    let mut cur = String::new();
    for ln in ans.lines() {
        let t = ln.trim();
        if t.starts_with("```") {
            if in_b {
                blocks.push(cur.clone());
                cur.clear();
                in_b = false;
            } else {
                in_b = true;
                cur.clear();
            }
        } else if in_b {
            cur.push_str(ln);
            cur.push('\n');
        }
    }
    blocks.pop().unwrap_or_default()
}

fn fingerprints(text: &str) -> (u64, Option<u64>, Option<u64>) {
    let fw = FlatWords::from_text(text);
    let n = fw.len();
    if n == 0 {
        return (0, None, None);
    }
    let full = fw.hash_range(0, n);
    let fp1 = if n >= 20 { Some(fw.hash_range(0, 20)) } else { None };
    let fp2 = if n >= 32 { Some(fw.hash_range(12, 32)) } else { None };
    (full, fp1, fp2)
}

fn str_col<'a>(col: &'a dyn Array, row: usize) -> Option<&'a str> {
    if col.is_null(row) {
        return None;
    }
    if let Some(a) = col.as_any().downcast_ref::<StringArray>() {
        return Some(a.value(row));
    }
    if let Some(a) = col.as_any().downcast_ref::<LargeStringArray>() {
        return Some(a.value(row));
    }
    None
}

fn int_col(col: &dyn Array, row: usize) -> Option<i32> {
    if col.is_null(row) {
        return None;
    }
    if let Some(a) = col.as_any().downcast_ref::<Int64Array>() {
        return Some(a.value(row) as i32);
    }
    if let Some(a) = col.as_any().downcast_ref::<Int32Array>() {
        return Some(a.value(row));
    }
    if let Some(a) = col.as_any().downcast_ref::<Float64Array>() {
        let v = a.value(row);
        if v.is_finite() && v > 0.0 {
            return Some(v.round() as i32);
        }
    }
    None
}

fn insert_meta(
    exact_map: &mut HashMap<u64, DiffMeta>,
    fp1_map: &mut HashMap<u64, DiffMeta>,
    fp2_map: &mut HashMap<u64, DiffMeta>,
    text: &str,
    meta: DiffMeta,
    prefer_override: bool,
) {
    let (full, fp1, fp2) = fingerprints(text);
    if full != 0 && (prefer_override || !exact_map.contains_key(&full)) {
        exact_map.insert(full, meta.clone());
    }
    if let Some(h) = fp1 {
        if prefer_override || !fp1_map.contains_key(&h) {
            fp1_map.insert(h, meta.clone());
        }
    }
    if let Some(h) = fp2 {
        if prefer_override || !fp2_map.contains_key(&h) {
            fp2_map.insert(h, meta);
        }
    }
}

pub(crate) struct ExternalOracle {
    exact_by_hash_str: HashMap<String, DiffMeta>,
    exact_by_u64: HashMap<u64, DiffMeta>,
    fp1: HashMap<u64, DiffMeta>,
    fp2: HashMap<u64, DiffMeta>,
    rlvr_exact_str: HashMap<String, (String, bool, u8, String)>, // prob_hash -> (id, is_fn, tier, platform)
    rlvr_fp1: HashMap<u64, (String, bool, u8, String)>,
    rlvr_fp2: HashMap<u64, (String, bool, u8, String)>,
    source_counts: BTreeMap<String, usize>,
}

pub(crate) fn load_external_oracle(root: &Path) -> Result<ExternalOracle> {
    let t0 = Instant::now();
    let mut exact_by_hash_str: HashMap<String, DiffMeta> = HashMap::new();
    let mut exact_by_u64: HashMap<u64, DiffMeta> = HashMap::new();
    let mut fp1: HashMap<u64, DiffMeta> = HashMap::new();
    let mut fp2: HashMap<u64, DiffMeta> = HashMap::new();
    let mut rlvr_exact_str: HashMap<String, (String, bool, u8, String)> = HashMap::new();
    let mut rlvr_fp1: HashMap<u64, (String, bool, u8, String)> = HashMap::new();
    let mut rlvr_fp2: HashMap<u64, (String, bool, u8, String)> = HashMap::new();
    let mut source_counts: BTreeMap<String, usize> = BTreeMap::new();

    // 1. TACO (9 parquet shards)
    let taco_dir = root.join("dataset/taco");
    if taco_dir.is_dir() {
        let mut files: Vec<PathBuf> = Vec::new();
        for e in walk_parquets(&taco_dir) {
            files.push(e);
        }
        let rows: Vec<(String, u8, String)> = files
            .par_iter()
            .flat_map(|p| {
                let mut local = Vec::new();
                if let Ok(f) = File::open(p) {
                    if let Ok(b) = ParquetRecordBatchReaderBuilder::try_new(f) {
                        if let Ok(rd) = b.with_batch_size(1024).build() {
                            for batch in rd.flatten() {
                                let schema = batch.schema();
                                let qi = schema.index_of("question").ok();
                                let di = schema.index_of("difficulty").ok();
                                let si = schema.index_of("source").ok();
                                if let (Some(qi), Some(di)) = (qi, di) {
                                    let qcol = batch.column(qi);
                                    let dcol = batch.column(di);
                                    let scol = si.map(|i| batch.column(i));
                                    for r in 0..batch.num_rows() {
                                        if let (Some(q), Some(d)) = (str_col(qcol.as_ref(), r), str_col(dcol.as_ref(), r)) {
                                            let tier = match d.trim().to_uppercase().as_str() {
                                                "EASY" => 1,
                                                "MEDIUM" => 2,
                                                "MEDIUM_HARD" => 3,
                                                "HARD" => 4,
                                                "VERY_HARD" => 5,
                                                _ => 0,
                                            };
                                            if tier > 0 {
                                                let plat = scol.and_then(|c| str_col(c.as_ref(), r)).unwrap_or("taco").to_lowercase();
                                                local.push((q.to_string(), tier, plat));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                local
            })
            .collect();
        source_counts.insert("taco".into(), rows.len());
        for (q, tier, plat) in rows {
            insert_meta(&mut exact_by_u64, &mut fp1, &mut fp2, &q, DiffMeta {
                tier,
                cf_rating: None,
                origin: "taco",
                platform: plat,
                rlvr_id: None,
                rlvr_is_fn: None,
            }, false);
        }
    }

    // 2. APPS train.jsonl
    let apps_path = root.join("dataset/v3_sft_sources/apps/train.jsonl");
    if apps_path.is_file() {
        let mut cnt = 0usize;
        if let Ok(f) = File::open(&apps_path) {
            for ln in BufReader::new(f).lines().flatten() {
                if let Ok(v) = serde_json::from_str::<Value>(&ln) {
                    if let (Some(q), Some(d)) = (v.get("question").and_then(|x| x.as_str()), v.get("difficulty").and_then(|x| x.as_str())) {
                        let tier = match d.trim().to_lowercase().as_str() {
                            "introductory" => 1,
                            "interview" => 2,
                            "competition" => 4,
                            _ => 0,
                        };
                        if tier > 0 {
                            cnt += 1;
                            insert_meta(&mut exact_by_u64, &mut fp1, &mut fp2, q, DiffMeta {
                                tier,
                                cf_rating: None,
                                origin: "apps",
                                platform: "apps".into(),
                                rlvr_id: None,
                                rlvr_is_fn: None,
                            }, false);
                        }
                    }
                }
            }
        }
        source_counts.insert("apps".into(), cnt);
    }

    // 3. LeetCodeDataset-train.jsonl (authoritative LeetCode difficulty)
    let lc_path = root.join("dataset/v3_rlvr_sources/leetcode_dataset/LeetCodeDataset-train.jsonl");
    if lc_path.is_file() {
        let mut cnt = 0usize;
        if let Ok(f) = File::open(&lc_path) {
            for ln in BufReader::new(f).lines().flatten() {
                if let Ok(v) = serde_json::from_str::<Value>(&ln) {
                    let q = v.get("problem_description").and_then(|x| x.as_str())
                        .or_else(|| v.get("query").and_then(|x| x.as_str()));
                    let d = v.get("difficulty").and_then(|x| x.as_str());
                    if let (Some(q), Some(d)) = (q, d) {
                        let tier = match d.trim().to_lowercase().as_str() {
                            "easy" => 1,
                            "medium" => 2,
                            "hard" => 4,
                            _ => 0,
                        };
                        if tier > 0 {
                            cnt += 1;
                            insert_meta(&mut exact_by_u64, &mut fp1, &mut fp2, q, DiffMeta {
                                tier,
                                cf_rating: None,
                                origin: "leetcode",
                                platform: "leetcode".into(),
                                rlvr_id: None,
                                rlvr_is_fn: None,
                            }, true);
                        }
                    }
                }
            }
        }
        source_counts.insert("leetcode_dataset".into(), cnt);
    }

    // 4. code_contests (39 parquet shards — has cf_rating!)
    let cc_dir = root.join("dataset/code_contests");
    if cc_dir.is_dir() {
        let files = walk_parquets(&cc_dir);
        let rows: Vec<(String, i32)> = files
            .par_iter()
            .flat_map(|p| {
                let mut local = Vec::new();
                if let Ok(f) = File::open(p) {
                    if let Ok(b) = ParquetRecordBatchReaderBuilder::try_new(f) {
                        if let Ok(rd) = b.with_batch_size(512).build() {
                            for batch in rd.flatten() {
                                let schema = batch.schema();
                                let di = schema.index_of("description").ok();
                                let ri = schema.index_of("cf_rating").ok();
                                if let (Some(di), Some(ri)) = (di, ri) {
                                    let dcol = batch.column(di);
                                    let rcol = batch.column(ri);
                                    for r in 0..batch.num_rows() {
                                        if let (Some(desc), Some(rat)) = (str_col(dcol.as_ref(), r), int_col(rcol.as_ref(), r)) {
                                            if rat >= 800 && rat <= 4000 {
                                                local.push((desc.to_string(), rat));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                local
            })
            .collect();
        source_counts.insert("code_contests_rated".into(), rows.len());
        for (desc, rat) in rows {
            insert_meta(&mut exact_by_u64, &mut fp1, &mut fp2, &desc, DiffMeta {
                tier: cf_rating_to_tier(rat),
                cf_rating: Some(rat),
                origin: "code_contests",
                platform: "codeforces".into(),
                rlvr_id: None,
                rlvr_is_fn: None,
            }, true);
        }
    }

    // 5. open_r1_codeforces (11 parquet shards — authoritative exact CF Elo rating!)
    let cf_dir = root.join("dataset/v3_sft_sources/open_r1_codeforces");
    if cf_dir.is_dir() {
        let files = walk_parquets(&cf_dir);
        let rows: Vec<(String, i32)> = files
            .par_iter()
            .flat_map(|p| {
                let mut local = Vec::new();
                if let Ok(f) = File::open(p) {
                    if let Ok(b) = ParquetRecordBatchReaderBuilder::try_new(f) {
                        if let Ok(rd) = b.with_batch_size(512).build() {
                            for batch in rd.flatten() {
                                let schema = batch.schema();
                                let di = schema.index_of("description").ok();
                                let ri = schema.index_of("rating").ok();
                                if let (Some(di), Some(ri)) = (di, ri) {
                                    let dcol = batch.column(di);
                                    let rcol = batch.column(ri);
                                    for r in 0..batch.num_rows() {
                                        if let (Some(desc), Some(rat)) = (str_col(dcol.as_ref(), r), int_col(rcol.as_ref(), r)) {
                                            if rat >= 800 && rat <= 4000 {
                                                local.push((desc.to_string(), rat));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                local
            })
            .collect();
        source_counts.insert("open_r1_codeforces_rated".into(), rows.len());
        for (desc, rat) in rows {
            insert_meta(&mut exact_by_u64, &mut fp1, &mut fp2, &desc, DiffMeta {
                tier: cf_rating_to_tier(rat),
                cf_rating: Some(rat),
                origin: "open_r1_cf",
                platform: "codeforces".into(),
                rlvr_id: None,
                rlvr_is_fn: None,
            }, true);
        }
    }

    // 6. rlvr_v4 code_train_preverified.jsonl (16,177 100%-WASI-verified executable test suites!)
    let rlvr_path = root.join("dataset/instinctv3_rlvr_v4/code_train_preverified.jsonl");
    if rlvr_path.is_file() {
        let mut cnt = 0usize;
        if let Ok(f) = File::open(&rlvr_path) {
            for ln in BufReader::new(f).lines().flatten() {
                if let Ok(v) = serde_json::from_str::<Value>(&ln) {
                    let id = v.get("id").and_then(|x| x.as_str()).unwrap_or("").to_string();
                    let ph = v.get("problem_hash").and_then(|x| x.as_str()).unwrap_or("").to_string();
                    let up = v.get("user_prompt").and_then(|x| x.as_str()).unwrap_or("");
                    let body = extract_question_body(up);
                    let is_fn = v.get("is_fn_call").and_then(|x| x.as_bool()).unwrap_or(false);
                    let plat = v.get("platform").and_then(|x| x.as_str()).unwrap_or("unknown").to_lowercase();
                    let diff = v.get("difficulty").and_then(|x| x.as_str()).unwrap_or("unknown").to_lowercase();
                    let tier = match diff.as_str() {
                        "easy" => 1,
                        "medium" => 2,
                        "hard" => 4,
                        _ => 0,
                    };
                    cnt += 1;
                    let (_full, f1, f2) = fingerprints(body);
                    if !ph.is_empty() {
                        rlvr_exact_str.insert(ph.clone(), (id.clone(), is_fn, tier, plat.clone()));
                        if tier > 0 && !exact_by_hash_str.contains_key(&ph) {
                            exact_by_hash_str.insert(ph.clone(), DiffMeta {
                                tier,
                                cf_rating: None,
                                origin: "rlvr_v4",
                                platform: plat.clone(),
                                rlvr_id: Some(id.clone()),
                                rlvr_is_fn: Some(is_fn),
                            });
                        }
                    }
                    if let Some(h1) = f1 {
                        rlvr_fp1.entry(h1).or_insert_with(|| (id.clone(), is_fn, tier, plat.clone()));
                    }
                    if let Some(h2) = f2 {
                        rlvr_fp2.entry(h2).or_insert_with(|| (id.clone(), is_fn, tier, plat.clone()));
                    }
                    if tier > 0 {
                        insert_meta(&mut exact_by_u64, &mut fp1, &mut fp2, body, DiffMeta {
                            tier,
                            cf_rating: None,
                            origin: "rlvr_v4",
                            platform: plat,
                            rlvr_id: Some(id),
                            rlvr_is_fn: Some(is_fn),
                        }, false);
                    }
                }
            }
        }
        source_counts.insert("rlvr_v4_preverified".into(), cnt);
    }

    eprintln!(
        "[Oracle] Loaded difficulty/test indices in {:.2}s: {:?}",
        t0.elapsed().as_secs_f64(),
        source_counts
    );
    Ok(ExternalOracle {
        exact_by_hash_str,
        exact_by_u64,
        fp1,
        fp2,
        rlvr_exact_str,
        rlvr_fp1,
        rlvr_fp2,
        source_counts,
    })
}

fn walk_parquets(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(rd) = fs::read_dir(dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                out.extend(walk_parquets(&p));
            } else if p.extension().and_then(|s| s.to_str()) == Some("parquet") {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

/// Digit-normalized unique 5-gram ratio matching `scripts/eval_lcbv6.py`.
pub(crate) fn digit_norm_u5(words: &[String]) -> f64 {
    if words.len() < 12 {
        return 1.0;
    }
    let total = words.len() - 4;
    let mut seen: HashSet<u64> = HashSet::with_capacity(total.min(16384));
    for i in 0..total {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for j in 0..5 {
            for &b in words[i + j].as_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x100_0000_01b3);
            }
            h ^= 0xff;
            h = h.wrapping_mul(0x100_0000_01b3);
        }
        seen.insert(h);
    }
    seen.len() as f64 / total as f64
}

pub(crate) fn tokenize_digit_norm_words(s: &str) -> Vec<String> {
    let mut out = Vec::with_capacity(s.len() / 5 + 8);
    let mut cur = String::new();
    for ch in s.chars() {
        if ch.is_alphanumeric() {
            if ch.is_ascii_digit() {
                cur.push('#');
            } else {
                cur.push(ch.to_ascii_lowercase());
            }
        } else if !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn verify_check_ac() -> &'static AhoCorasick {
    static AC: OnceLock<AhoCorasick> = OnceLock::new();
    AC.get_or_init(|| {
        AhoCorasickBuilder::new()
            .ascii_case_insensitive(true)
            .build([
                "let me check",
                "let's check",
                "let me double check",
                "let's double check",
                "double-check",
                "let me verify",
                "let's verify",
                "let's test",
                "let me test",
                "let's trace",
                "let me trace",
                "are we sure",
                "just to be sure",
                "sanity check",
                "wait,",
                "wait a second",
                "hold on",
                "hmm",
            ])
            .unwrap()
    })
}

pub(crate) fn restart_pivot_ac() -> &'static AhoCorasick {
    static AC: OnceLock<AhoCorasick> = OnceLock::new();
    AC.get_or_init(|| {
        AhoCorasickBuilder::new()
            .ascii_case_insensitive(true)
            .build([
                "actually, no",
                "no, wait",
                "wait, no",
                "wait no",
                "that won't work",
                "that doesn't work",
                "this doesn't work",
                "that's wrong",
                "is wrong",
                "that fails",
                "this fails",
                "let's rethink",
                "let me rethink",
                "start over",
                "scrap that",
                "different approach",
                "another approach",
                "try a different",
                "alternative approach",
                "backtrack",
                "counterexample",
                "contradiction",
                "oops",
                "wait, that's",
                "oh, wait",
                "but wait",
                "let me reconsider",
                "let's reconsider",
            ])
            .unwrap()
    })
}

fn adv_algo_ac() -> &'static AhoCorasick {
    static AC: OnceLock<AhoCorasick> = OnceLock::new();
    AC.get_or_init(|| {
        AhoCorasickBuilder::new()
            .ascii_case_insensitive(true)
            .build([
                "segment tree",
                "segtree",
                "fenwick",
                "binary indexed tree",
                "dinic",
                "max_flow",
                "maxflow",
                "min_cost",
                "dijkstra",
                "bellman",
                "floyd",
                "tarjan",
                "kosaraju",
                "strongly connected",
                "heavy-light",
                "centroid decomposition",
                "convex hull",
                "suffix array",
                "suffix automaton",
                "aho-corasick",
                "kmp",
                "z-function",
                "manacher",
                "ntt",
                "fft",
                "fast fourier",
                "matrix exponentiation",
                "gaussian elimination",
                "linear basis",
                "xor basis",
                "bitmask dp",
                "digit dp",
                "tree dp",
                "rerooting",
                "lca",
                "binary lifting",
                "sparse table",
                "trie",
                "treap",
                "splay",
                "euler tour",
                "mo's algorithm",
                "sqrt decomposition",
                "bipartite matching",
                "hopcroft",
                "kruskal",
                "prim's",
                "topological sort",
                "bellman-ford",
                "miller-rabin",
                "pollard",
            ])
            .unwrap()
    })
}

fn std_algo_ac() -> &'static AhoCorasick {
    static AC: OnceLock<AhoCorasick> = OnceLock::new();
    AC.get_or_init(|| {
        AhoCorasickBuilder::new()
            .ascii_case_insensitive(true)
            .build([
                "dynamic programming",
                "dp[",
                "bisect",
                "binary search",
                "heapq",
                "priority queue",
                "deque",
                "bfs",
                "dfs",
                "union-find",
                "dsu",
                "disjoint set",
                "sliding window",
                "two pointers",
                "prefix sum",
                "monotonic stack",
                "monotonic queue",
                "backtracking",
                "memoization",
                "lru_cache",
                "knapsack",
                "longest increasing",
                "shortest path",
                "modulo",
                "10**9 + 7",
                "998244353",
            ])
            .unwrap()
    })
}

fn first_impl_pos_ac() -> &'static AhoCorasick {
    static AC: OnceLock<AhoCorasick> = OnceLock::new();
    AC.get_or_init(|| {
        AhoCorasickBuilder::new()
            .ascii_case_insensitive(true)
            .build([
                "```python",
                "let's implement",
                "let me implement",
                "let's write the code",
                "final algorithm",
                "so the algorithm is",
                "time complexity is o(",
                "overall time complexity",
            ])
            .unwrap()
    })
}

#[derive(Default)]
struct LaneStats {
    rows: usize,
    tokens: u64,
    reasoning_tokens: u64,
    fn_rows: usize,
    s1_exact_replay_rows: usize,
    s1_exact_replay_tokens: u64,
    s1_same_prob_rows: usize,
    s1_same_prob_tokens: u64,
    truly_new_prob_rows: usize,
    truly_new_prob_tokens: u64,
    unique_probs: HashSet<String>,
    source_rows: BTreeMap<String, usize>,
    source_tokens: BTreeMap<String, u64>,
    diff_tiers: BTreeMap<String, usize>,
    diff_tiers_tokens: BTreeMap<String, u64>,
    diff_by_source: BTreeMap<String, BTreeMap<String, usize>>,
    cf_buckets: BTreeMap<String, usize>,
    algo_tiers: BTreeMap<String, usize>,
    // Distributions (collected for quantiles)
    rc_toks: Vec<u32>,
    code_lines: Vec<u32>,
    overthink_x10: Vec<u32>, // (rc_toks / max(code_est_toks, 1)) * 10
    u5_global_x1000: Vec<u16>,
    u5_tail_x1000: Vec<u16>,
    verify_cnts: Vec<u16>,
    verify_per_1ktok_x100: Vec<u32>,
    restart_cnts: Vec<u16>,
    draft_code_blocks: Vec<u8>,
    post_first_impl_pct: Vec<u8>,
    u5_global_lt_080: usize,
    u5_tail_lt_080: usize,
    u5_tail_lt_070: usize,
    restarts_ge_5: usize,
    restarts_ge_10: usize,
    restarts_ge_20: usize,
    draft_blocks_ge_2: usize,
    // Relative length vs shortest solution for same problem across S1 U S2
    has_shorter_sibling: usize,
    has_sibling_le_4500: usize,
    has_sibling_le_8500: usize,
    bloat_ratios_x100: Vec<u32>,
    bloat_ge_2x: usize,
    bloat_ge_4x: usize,
    rlvr_matched: usize,
}

impl LaneStats {
    fn merge(&mut self, o: LaneStats) {
        self.rows += o.rows;
        self.tokens += o.tokens;
        self.reasoning_tokens += o.reasoning_tokens;
        self.fn_rows += o.fn_rows;
        self.s1_exact_replay_rows += o.s1_exact_replay_rows;
        self.s1_exact_replay_tokens += o.s1_exact_replay_tokens;
        self.s1_same_prob_rows += o.s1_same_prob_rows;
        self.s1_same_prob_tokens += o.s1_same_prob_tokens;
        self.truly_new_prob_rows += o.truly_new_prob_rows;
        self.truly_new_prob_tokens += o.truly_new_prob_tokens;
        self.unique_probs.extend(o.unique_probs);
        for (k, v) in o.source_rows { *self.source_rows.entry(k).or_insert(0) += v; }
        for (k, v) in o.source_tokens { *self.source_tokens.entry(k).or_insert(0) += v; }
        for (k, v) in o.diff_tiers { *self.diff_tiers.entry(k).or_insert(0) += v; }
        for (k, v) in o.diff_tiers_tokens { *self.diff_tiers_tokens.entry(k).or_insert(0) += v; }
        for (src, m) in o.diff_by_source {
            let e = self.diff_by_source.entry(src).or_default();
            for (k, v) in m { *e.entry(k).or_insert(0) += v; }
        }
        for (k, v) in o.cf_buckets { *self.cf_buckets.entry(k).or_insert(0) += v; }
        for (k, v) in o.algo_tiers { *self.algo_tiers.entry(k).or_insert(0) += v; }
        self.rc_toks.extend(o.rc_toks);
        self.code_lines.extend(o.code_lines);
        self.overthink_x10.extend(o.overthink_x10);
        self.u5_global_x1000.extend(o.u5_global_x1000);
        self.u5_tail_x1000.extend(o.u5_tail_x1000);
        self.verify_cnts.extend(o.verify_cnts);
        self.verify_per_1ktok_x100.extend(o.verify_per_1ktok_x100);
        self.restart_cnts.extend(o.restart_cnts);
        self.draft_code_blocks.extend(o.draft_code_blocks);
        self.post_first_impl_pct.extend(o.post_first_impl_pct);
        self.u5_global_lt_080 += o.u5_global_lt_080;
        self.u5_tail_lt_080 += o.u5_tail_lt_080;
        self.u5_tail_lt_070 += o.u5_tail_lt_070;
        self.restarts_ge_5 += o.restarts_ge_5;
        self.restarts_ge_10 += o.restarts_ge_10;
        self.restarts_ge_20 += o.restarts_ge_20;
        self.draft_blocks_ge_2 += o.draft_blocks_ge_2;
        self.has_shorter_sibling += o.has_shorter_sibling;
        self.has_sibling_le_4500 += o.has_sibling_le_4500;
        self.has_sibling_le_8500 += o.has_sibling_le_8500;
        self.bloat_ratios_x100.extend(o.bloat_ratios_x100);
        self.bloat_ge_2x += o.bloat_ge_2x;
        self.bloat_ge_4x += o.bloat_ge_4x;
        self.rlvr_matched += o.rlvr_matched;
    }
}

fn quantiles_u32(v: &mut [u32], scale: f64) -> Value {
    if v.is_empty() {
        return Value::Null;
    }
    v.sort_unstable();
    let n = v.len();
    let q = |p: f64| -> f64 {
        let idx = ((n - 1) as f64 * p).round() as usize;
        ((v[idx] as f64 / scale) * 1000.0).round() / 1000.0
    };
    let mean = (v.iter().map(|&x| x as f64).sum::<f64>() / (n as f64) / scale * 1000.0).round() / 1000.0;
    json!({"n": n, "mean": mean, "p10": q(0.10), "p25": q(0.25), "p50": q(0.50), "p75": q(0.75), "p90": q(0.90), "p99": q(0.99)})
}

fn quantiles_u16(v: &mut [u16], scale: f64) -> Value {
    if v.is_empty() {
        return Value::Null;
    }
    v.sort_unstable();
    let n = v.len();
    let q = |p: f64| -> f64 {
        let idx = ((n - 1) as f64 * p).round() as usize;
        ((v[idx] as f64 / scale) * 1000.0).round() / 1000.0
    };
    let mean = (v.iter().map(|&x| x as f64).sum::<f64>() / (n as f64) / scale * 1000.0).round() / 1000.0;
    json!({"n": n, "mean": mean, "p10": q(0.10), "p50": q(0.50), "p90": q(0.90)})
}

#[derive(Serialize)]
struct WasiCandidate {
    lane: String,
    source: String,
    problem_hash: String,
    rlvr_id: String,
    rlvr_difficulty: String,
    rlvr_platform: String,
    is_fn: bool,
    reasoning_tokens: usize,
    tokens: usize,
    restarts: u16,
    u5_tail: f64,
    code: String,
}

#[derive(Serialize)]
struct Specimen {
    category: String,
    lane: String,
    source: String,
    problem_hash: String,
    matched_diff: String,
    cf_rating: Option<i32>,
    reasoning_tokens: usize,
    min_sibling_rc: Option<usize>,
    code_lines: usize,
    restarts: u16,
    verify_cnt: u16,
    u5_global: f64,
    u5_tail: f64,
    question_preview: String,
    code_preview: String,
}

fn main() -> Result<()> {
    let args = Args::parse();
    rayon::ThreadPoolBuilder::new()
        .num_threads(args.threads)
        .build_global()
        .ok();
    fs::create_dir_all(&args.out_dir)?;
    let t_start = Instant::now();

    // 1. Load external difficulty & executable test oracle
    let oracle = load_external_oracle(&args.root)?;

    // 2. Load Stage 1 provenance + payload hashes AND Stage 2 provenance (to build global min rc per problem_hash!)
    let t1 = Instant::now();
    let s1_payloads: HashSet<String> = {
        let p = args.stage1_dir.join("used_payload_hashes.txt");
        if p.is_file() {
            BufReader::new(File::open(&p)?)
                .lines()
                .flatten()
                .map(|l| l.trim().to_string())
                .filter(|l| !l.is_empty())
                .collect()
        } else {
            HashSet::new()
        }
    };
    let s2_payloads_list: Vec<String> = {
        let p = args.stage2_dir.join("used_payload_hashes.txt");
        if p.is_file() {
            BufReader::new(File::open(&p)?)
                .lines()
                .flatten()
                .map(|l| l.trim().to_string())
                .filter(|l| !l.is_empty())
                .collect()
        } else {
            Vec::new()
        }
    };
    let s1_prov_shards: Vec<PathBuf> = (0..96)
        .map(|i| args.stage1_dir.join(format!("provenance/part-{i:02}.jsonl")))
        .filter(|p| p.is_file())
        .collect();
    let s1_prob_stats: HashMap<String, (usize, usize)> = s1_prov_shards
        .par_iter()
        .map(|p| {
            let mut m: HashMap<String, (usize, usize)> = HashMap::new();
            if let Ok(f) = File::open(p) {
                for ln in BufReader::new(f).lines().flatten() {
                    if let Ok(pr) = serde_json::from_str::<ProvRow>(&ln) {
                        let e = m.entry(pr.problem_hash).or_insert((usize::MAX, 0));
                        e.1 += 1;
                        if pr.thinking && pr.reasoning_tokens > 0 && pr.reasoning_tokens < e.0 {
                            e.0 = pr.reasoning_tokens;
                        }
                    }
                }
            }
            m
        })
        .reduce(HashMap::new, |mut a, b| {
            for (k, (mn, cnt)) in b {
                let e = a.entry(k).or_insert((usize::MAX, 0));
                e.0 = e.0.min(mn);
                e.1 += cnt;
            }
            a
        });

    let s2_prov_shards: Vec<PathBuf> = (0..96)
        .map(|i| args.stage2_dir.join(format!("provenance/part-{i:02}.jsonl")))
        .filter(|p| p.is_file())
        .collect();
    let s2_prob_min: HashMap<String, (usize, usize)> = s2_prov_shards
        .par_iter()
        .map(|p| {
            let mut m: HashMap<String, (usize, usize)> = HashMap::new();
            if let Ok(f) = File::open(p) {
                for ln in BufReader::new(f).lines().flatten() {
                    if let Ok(pr) = serde_json::from_str::<ProvRow>(&ln) {
                        let e = m.entry(pr.problem_hash).or_insert((usize::MAX, 0));
                        e.1 += 1;
                        if pr.thinking && pr.reasoning_tokens > 0 && pr.reasoning_tokens < e.0 {
                            e.0 = pr.reasoning_tokens;
                        }
                    }
                }
            }
            m
        })
        .reduce(HashMap::new, |mut a, b| {
            for (k, (mn, cnt)) in b {
                let e = a.entry(k).or_insert((usize::MAX, 0));
                e.0 = e.0.min(mn);
                e.1 += cnt;
            }
            a
        });

    // Global min reasoning tokens across Stage 1 U Stage 2 per problem_hash
    let mut global_prob_min: HashMap<String, (usize, usize)> = s1_prob_stats.clone();
    for (k, (mn, cnt)) in &s2_prob_min {
        let e = global_prob_min.entry(k.clone()).or_insert((usize::MAX, 0));
        e.0 = e.0.min(*mn);
        e.1 += *cnt;
    }
    let exact_payload_overlap = s2_payloads_list.iter().filter(|h| s1_payloads.contains(*h)).count();
    eprintln!(
        "[Cross-Stage] S1 payloads={} S2 payloads={} exact_overlap={} ({:.2}%) | S1 unique_probs={} S2 unique_probs={} (loaded in {:.2}s)",
        s1_payloads.len(),
        s2_payloads_list.len(),
        exact_payload_overlap,
        exact_payload_overlap as f64 / s2_payloads_list.len().max(1) as f64 * 100.0,
        s1_prob_stats.len(),
        s2_prob_min.len(),
        t1.elapsed().as_secs_f64()
    );

    // 3. Parallel audit over all 96 Stage 2 shards!
    let t2 = Instant::now();
    let shard_indices: Vec<usize> = (0..96).collect();
    let per_shard: Vec<(BTreeMap<String, LaneStats>, Vec<WasiCandidate>, Vec<Specimen>)> = shard_indices
        .par_iter()
        .map(|&idx| {
            let jp = args.stage2_dir.join(format!("train_jsonl/part-{idx:02}.jsonl"));
            let pp = args.stage2_dir.join(format!("provenance/part-{idx:02}.jsonl"));
            let mut lanes: BTreeMap<String, LaneStats> = BTreeMap::new();
            let mut wasi_cands: Vec<WasiCandidate> = Vec::new();
            let mut specs: Vec<Specimen> = Vec::new();

            let jf = match File::open(&jp) { Ok(f) => f, Err(_) => return (lanes, wasi_cands, specs) };
            let pf = match File::open(&pp) { Ok(f) => f, Err(_) => return (lanes, wasi_cands, specs) };
            let mut j_lines = BufReader::with_capacity(1 << 20, jf).lines();
            let mut p_lines = BufReader::with_capacity(1 << 18, pf).lines();

            // Pre-initialize thread-safe AhoCorasick refs
            let ver_ac = verify_check_ac();
            let rst_ac = restart_pivot_ac();
            let adv_ac = adv_algo_ac();
            let std_ac = std_algo_ac();
            let impl_ac = first_impl_pos_ac();

            while let (Some(Ok(jl)), Some(Ok(pl))) = (j_lines.next(), p_lines.next()) {
                let pr: ProvRow = match serde_json::from_str(&pl) { Ok(x) => x, Err(_) => continue };
                let jv: Value = match serde_json::from_str(&jl) { Ok(x) => x, Err(_) => continue };
                let st = lanes.entry(pr.lane.clone()).or_default();
                st.rows += 1;
                st.tokens += pr.tokens as u64;
                st.reasoning_tokens += pr.reasoning_tokens as u64;
                if pr.is_fn { st.fn_rows += 1; }
                st.unique_probs.insert(pr.problem_hash.clone());
                *st.source_rows.entry(pr.source.clone()).or_insert(0) += 1;
                *st.source_tokens.entry(pr.source.clone()).or_insert(0) += pr.tokens as u64;

                let in_s1_prob = s1_prob_stats.contains_key(&pr.problem_hash);
                if in_s1_prob {
                    st.s1_same_prob_rows += 1;
                    st.s1_same_prob_tokens += pr.tokens as u64;
                } else {
                    st.truly_new_prob_rows += 1;
                    st.truly_new_prob_tokens += pr.tokens as u64;
                }

                // Extract user prompt, reasoning_content, assistant content
                let mut user_txt = "";
                let mut rc_txt = "";
                let mut ans_txt = "";
                if let Some(convs) = jv.get("conversations").and_then(|x| x.as_array()) {
                    for turn in convs {
                        match turn.get("role").and_then(|x| x.as_str()) {
                            Some("user") => {
                                if let Some(c) = turn.get("content").and_then(|x| x.as_str()) {
                                    user_txt = c;
                                }
                            }
                            Some("assistant") => {
                                if let Some(c) = turn.get("content").and_then(|x| x.as_str()) {
                                    ans_txt = c;
                                }
                                if let Some(rc) = turn.get("reasoning_content").and_then(|x| x.as_str()) {
                                    rc_txt = rc;
                                }
                            }
                            _ => {}
                        }
                    }
                }

                let is_compcode_think = pr.lane.starts_with("compcode_think_");
                let is_compcode = pr.lane.starts_with("compcode_");

                // External difficulty & WASI oracle matching for all compcode rows
                let mut matched_meta: Option<&DiffMeta> = None;
                let mut matched_rlvr: Option<&(String, bool, u8, String)> = None;
                let body = extract_question_body(user_txt);
                if is_compcode {
                    let (full, h1, h2) = fingerprints(body);
                    matched_meta = oracle.exact_by_u64.get(&full)
                        .or_else(|| oracle.exact_by_hash_str.get(&pr.problem_hash))
                        .or_else(|| h1.and_then(|h| oracle.fp1.get(&h)))
                        .or_else(|| h2.and_then(|h| oracle.fp2.get(&h)));

                    // Strict WASI match: exact problem_hash OR BOTH fp1 & fp2 agree on same rlvr_id + identical is_fn
                    if let Some(m) = oracle.rlvr_exact_str.get(&pr.problem_hash) {
                        if m.1 == pr.is_fn {
                            matched_rlvr = Some(m);
                        }
                    } else if let (Some(a), Some(b)) = (
                        h1.and_then(|h| oracle.rlvr_fp1.get(&h)),
                        h2.and_then(|h| oracle.rlvr_fp2.get(&h)),
                    ) {
                        if a.0 == b.0 && a.1 == pr.is_fn {
                            matched_rlvr = Some(a);
                        }
                    }

                    let d_label = matched_meta.map(|m| tier_name(m.tier)).unwrap_or("unmatched");
                    *st.diff_tiers.entry(d_label.to_string()).or_insert(0) += 1;
                    *st.diff_tiers_tokens.entry(d_label.to_string()).or_insert(0) += pr.tokens as u64;
                    *st.diff_by_source.entry(pr.source.clone()).or_default().entry(d_label.to_string()).or_insert(0) += 1;
                    if let Some(cf_r) = matched_meta.and_then(|m| m.cf_rating) {
                        *st.cf_buckets.entry(cf_bucket(cf_r).to_string()).or_insert(0) += 1;
                    }
                }

                // Only do deep text/code analysis on compcode rows (fast!)
                if is_compcode {
                    let code = extract_last_python_code(ans_txt);
                    let clines = code.lines().filter(|l| !l.trim().is_empty()).count();
                    st.code_lines.push(clines.min(u32::MAX as usize) as u32);
                    let code_est_toks = (code.len() / 4).max(1);

                    // Algo complexity tier from reasoning + code
                    let algo_tier = if adv_ac.is_match(rc_txt) || adv_ac.is_match(&code) {
                        "advanced_ds_graph_dp"
                    } else if std_ac.is_match(rc_txt) || std_ac.is_match(&code) {
                        "standard_algo"
                    } else {
                        "basic_impl"
                    };
                    *st.algo_tiers.entry(algo_tier.to_string()).or_insert(0) += 1;

                    if is_compcode_think && !rc_txt.is_empty() {
                        st.rc_toks.push(pr.reasoning_tokens as u32);
                        let ot = ((pr.reasoning_tokens as f64 / code_est_toks as f64) * 10.0).round().min(100000.0) as u32;
                        st.overthink_x10.push(ot);

                        let words = tokenize_digit_norm_words(rc_txt);
                        let u5_g = digit_norm_u5(&words);
                        let tail_start = words.len().saturating_sub(1024);
                        let u5_t = digit_norm_u5(&words[tail_start..]);
                        st.u5_global_x1000.push((u5_g * 1000.0).round().min(1000.0) as u16);
                        st.u5_tail_x1000.push((u5_t * 1000.0).round().min(1000.0) as u16);
                        if u5_g < 0.80 { st.u5_global_lt_080 += 1; }
                        if u5_t < 0.80 { st.u5_tail_lt_080 += 1; }
                        if u5_t < 0.70 { st.u5_tail_lt_070 += 1; }

                        let v_cnt = ver_ac.find_iter(rc_txt).count();
                        let r_cnt = rst_ac.find_iter(rc_txt).count();
                        st.verify_cnts.push(v_cnt.min(u16::MAX as usize) as u16);
                        st.restart_cnts.push(r_cnt.min(u16::MAX as usize) as u16);
                        let v_per_1k = (v_cnt as f64 / (pr.reasoning_tokens.max(1) as f64 / 1000.0) * 100.0).round().min(100000.0) as u32;
                        st.verify_per_1ktok_x100.push(v_per_1k);
                        if r_cnt >= 5 { st.restarts_ge_5 += 1; }
                        if r_cnt >= 10 { st.restarts_ge_10 += 1; }
                        if r_cnt >= 20 { st.restarts_ge_20 += 1; }

                        let d_blocks = rc_txt.lines().filter(|l| l.trim().starts_with("```")).count() / 2;
                        st.draft_code_blocks.push(d_blocks.min(255) as u8);
                        if d_blocks >= 2 { st.draft_blocks_ge_2 += 1; }

                        if let Some(m) = impl_ac.find(rc_txt) {
                            let pct = ((rc_txt.len().saturating_sub(m.start())) as f64 / rc_txt.len().max(1) as f64 * 100.0).round().min(100.0) as u8;
                            st.post_first_impl_pct.push(pct);
                        }

                        // Relative length vs shortest verified solution for same problem across S1 U S2
                        let min_sib = global_prob_min.get(&pr.problem_hash).map(|x| x.0).filter(|&mn| mn < usize::MAX);
                        if let Some(mn) = min_sib {
                            if mn < pr.reasoning_tokens {
                                st.has_shorter_sibling += 1;
                                if mn <= 4500 { st.has_sibling_le_4500 += 1; }
                                if mn <= 8500 { st.has_sibling_le_8500 += 1; }
                                let ratio = pr.reasoning_tokens as f64 / mn.max(1) as f64;
                                st.bloat_ratios_x100.push((ratio * 100.0).round().min(100000.0) as u32);
                                if ratio >= 2.0 { st.bloat_ge_2x += 1; }
                                if ratio >= 4.0 { st.bloat_ge_4x += 1; }
                            }
                        }

                        // Collect WASI verification candidates (up to 40 per shard per lane, deduplicated/sampled later)
                        if let Some((rid, _rfn, rtier, rplat)) = matched_rlvr {
                            st.rlvr_matched += 1;
                            if !code.trim().is_empty() && wasi_cands.len() < 120 {
                                wasi_cands.push(WasiCandidate {
                                    lane: pr.lane.clone(),
                                    source: pr.source.clone(),
                                    problem_hash: pr.problem_hash.clone(),
                                    rlvr_id: rid.clone(),
                                    rlvr_difficulty: tier_name(*rtier).to_string(),
                                    rlvr_platform: rplat.clone(),
                                    is_fn: pr.is_fn,
                                    reasoning_tokens: pr.reasoning_tokens,
                                    tokens: pr.tokens,
                                    restarts: r_cnt.min(u16::MAX as usize) as u16,
                                    u5_tail: (u5_t * 10000.0).round() / 10000.0,
                                    code: code.clone(),
                                });
                            }
                        }

                        // Collect qualitative specimens from shard 0..4
                        if idx < 4 && specs.len() < 6 && pr.lane == "compcode_think_extreme_30k" {
                            let d_lbl = matched_meta.map(|m| tier_name(m.tier)).unwrap_or("unmatched").to_string();
                            let cf_r = matched_meta.and_then(|m| m.cf_rating);
                            let cat = if d_lbl == "easy" {
                                Some("extreme_on_easy_problem")
                            } else if min_sib.map(|mn| mn <= 3500).unwrap_or(false) {
                                Some("extreme_with_crisp_sibling")
                            } else if r_cnt >= 25 {
                                Some("extreme_high_restarts")
                            } else if d_lbl == "hard" || d_lbl == "very_hard" {
                                Some("extreme_on_genuine_hard")
                            } else {
                                None
                            };
                            if let Some(cat) = cat {
                                specs.push(Specimen {
                                    category: cat.to_string(),
                                    lane: pr.lane.clone(),
                                    source: pr.source.clone(),
                                    problem_hash: pr.problem_hash.clone(),
                                    matched_diff: d_lbl,
                                    cf_rating: cf_r,
                                    reasoning_tokens: pr.reasoning_tokens,
                                    min_sibling_rc: min_sib,
                                    code_lines: clines,
                                    restarts: r_cnt.min(u16::MAX as usize) as u16,
                                    verify_cnt: v_cnt.min(u16::MAX as usize) as u16,
                                    u5_global: (u5_g * 10000.0).round() / 10000.0,
                                    u5_tail: (u5_t * 10000.0).round() / 10000.0,
                                    question_preview: body.chars().take(260).collect(),
                                    code_preview: code.chars().take(360).collect(),
                                });
                            }
                        }
                    }
                }
            }
            (lanes, wasi_cands, specs)
        })
        .collect();

    // Merge all shard stats
    let mut merged: BTreeMap<String, LaneStats> = BTreeMap::new();
    let mut all_wasi: Vec<WasiCandidate> = Vec::new();
    let mut all_specs: Vec<Specimen> = Vec::new();
    for (lm, wc, sp) in per_shard {
        for (k, v) in lm {
            merged.entry(k).or_default().merge(v);
        }
        all_wasi.extend(wc);
        all_specs.extend(sp);
    }

    // Write stratified WASI candidates (up to 300 per thinking lane, balanced across sources)
    let mut by_lane_wasi: BTreeMap<String, Vec<WasiCandidate>> = BTreeMap::new();
    for c in all_wasi {
        by_lane_wasi.entry(c.lane.clone()).or_default().push(c);
    }
    let wasi_out_path = args.out_dir.join("wasi_audit_candidates.jsonl");
    let mut wf = BufWriter::new(File::create(&wasi_out_path)?);
    let mut wasi_exported_counts: BTreeMap<String, usize> = BTreeMap::new();
    for (lane, mut vec) in by_lane_wasi {
        // Deterministic spread by sorting by (source, problem_hash) then striding
        vec.sort_by(|a, b| a.source.cmp(&b.source).then(a.problem_hash.cmp(&b.problem_hash)));
        let cap = 300usize;
        let step = (vec.len() / cap).max(1);
        let mut taken = 0usize;
        for (i, item) in vec.into_iter().enumerate() {
            if i % step == 0 && taken < cap {
                writeln!(wf, "{}", serde_json::to_string(&item)?)?;
                taken += 1;
            }
        }
        wasi_exported_counts.insert(lane, taken);
    }
    wf.flush()?;

    // Write specimens
    fs::write(
        args.out_dir.join("extreme_specimens.json"),
        serde_json::to_string_pretty(&all_specs)?,
    )?;

    // Build JSON report
    let mut lane_reports: BTreeMap<String, Value> = BTreeMap::new();
    let mut total_rows = 0usize;
    let mut total_tokens = 0u64;
    let mut total_s1_same_prob_rows = 0usize;
    let mut total_s1_same_prob_tokens = 0u64;
    let mut total_new_prob_rows = 0usize;
    let mut total_new_prob_tokens = 0u64;

    for (lane, mut st) in merged {
        total_rows += st.rows;
        total_tokens += st.tokens;
        total_s1_same_prob_rows += st.s1_same_prob_rows;
        total_s1_same_prob_tokens += st.s1_same_prob_tokens;
        total_new_prob_rows += st.truly_new_prob_rows;
        total_new_prob_tokens += st.truly_new_prob_tokens;

        let matched_total: usize = st.diff_tiers.iter().filter(|(k, _)| k.as_str() != "unmatched").map(|(_, &v)| v).sum();
        let mut diff_pct_of_matched: BTreeMap<String, f64> = BTreeMap::new();
        if matched_total > 0 {
            for (k, &v) in &st.diff_tiers {
                if k != "unmatched" {
                    diff_pct_of_matched.insert(k.clone(), (v as f64 / matched_total as f64 * 10000.0).round() / 100.0);
                }
            }
        }

        let mut d_u32: Vec<u32> = st.draft_code_blocks.iter().map(|&x| x as u32).collect();
        let mut p_u32: Vec<u32> = st.post_first_impl_pct.iter().map(|&x| x as u32).collect();
        lane_reports.insert(
            lane,
            json!({
                "rows": st.rows,
                "tokens": st.tokens,
                "reasoning_tokens": st.reasoning_tokens,
                "unique_problems": st.unique_probs.len(),
                "rows_per_unique_prob": (st.rows as f64 / st.unique_probs.len().max(1) as f64 * 1000.0).round() / 1000.0,
                "fn_rows": st.fn_rows,
                "fn_pct": (st.fn_rows as f64 / st.rows.max(1) as f64 * 10000.0).round() / 100.0,
                "s1_same_prob_rows": st.s1_same_prob_rows,
                "s1_same_prob_token_pct": (st.s1_same_prob_tokens as f64 / st.tokens.max(1) as f64 * 10000.0).round() / 100.0,
                "truly_new_prob_rows": st.truly_new_prob_rows,
                "truly_new_prob_token_pct": (st.truly_new_prob_tokens as f64 / st.tokens.max(1) as f64 * 10000.0).round() / 100.0,
                "source_rows": st.source_rows,
                "source_tokens": st.source_tokens,
                "diff_matched_rows": matched_total,
                "diff_match_rate_pct": (matched_total as f64 / st.rows.max(1) as f64 * 10000.0).round() / 100.0,
                "diff_tiers": st.diff_tiers,
                "diff_pct_of_matched": diff_pct_of_matched,
                "diff_tiers_tokens": st.diff_tiers_tokens,
                "diff_by_source": st.diff_by_source,
                "cf_rating_buckets": st.cf_buckets,
                "algo_complexity_tiers": st.algo_tiers,
                "rlvr_v4_test_matched_rows": st.rlvr_matched,
                "rc_tokens_q": quantiles_u32(&mut st.rc_toks, 1.0),
                "code_lines_q": quantiles_u32(&mut st.code_lines, 1.0),
                "overthink_ratio_q": quantiles_u32(&mut st.overthink_x10, 10.0),
                "u5_global_q": quantiles_u16(&mut st.u5_global_x1000, 1000.0),
                "u5_tail1024_q": quantiles_u16(&mut st.u5_tail_x1000, 1000.0),
                "u5_global_lt_080": st.u5_global_lt_080,
                "u5_tail_lt_080": st.u5_tail_lt_080,
                "u5_tail_lt_070": st.u5_tail_lt_070,
                "verify_markers_q": quantiles_u16(&mut st.verify_cnts, 1.0),
                "verify_per_1k_rc_tok_q": quantiles_u32(&mut st.verify_per_1ktok_x100, 100.0),
                "restart_pivots_q": quantiles_u16(&mut st.restart_cnts, 1.0),
                "restarts_ge_5": st.restarts_ge_5,
                "restarts_ge_10": st.restarts_ge_10,
                "restarts_ge_20": st.restarts_ge_20,
                "draft_code_blocks_q": quantiles_u32(&mut d_u32, 1.0),
                "draft_blocks_ge_2": st.draft_blocks_ge_2,
                "post_first_impl_tail_pct_q": quantiles_u32(&mut p_u32, 1.0),
                "has_shorter_sibling_rows": st.has_shorter_sibling,
                "has_sibling_le_4500_rows": st.has_sibling_le_4500,
                "has_sibling_le_8500_rows": st.has_sibling_le_8500,
                "bloat_ratio_vs_min_sibling_q": quantiles_u32(&mut st.bloat_ratios_x100, 100.0),
                "bloat_ge_2x_rows": st.bloat_ge_2x,
                "bloat_ge_4x_rows": st.bloat_ge_4x,
            }),
        );
    }

    let report = json!({
        "elapsed_sec": (t_start.elapsed().as_secs_f64() * 100.0).round() / 100.0,
        "audit_scan_sec": (t2.elapsed().as_secs_f64() * 100.0).round() / 100.0,
        "threads": args.threads,
        "oracle_source_counts": oracle.source_counts,
        "stage1_vs_stage2_overlap": {
            "stage1_payload_hashes": s1_payloads.len(),
            "stage2_payload_hashes": s2_payloads_list.len(),
            "exact_payload_hash_overlap_rows": exact_payload_overlap,
            "exact_payload_hash_overlap_pct": (exact_payload_overlap as f64 / s2_payloads_list.len().max(1) as f64 * 10000.0).round() / 100.0,
            "stage2_total_rows": total_rows,
            "stage2_total_tokens": total_tokens,
            "same_problem_in_stage1_rows": total_s1_same_prob_rows,
            "same_problem_in_stage1_token_pct": (total_s1_same_prob_tokens as f64 / total_tokens.max(1) as f64 * 10000.0).round() / 100.0,
            "truly_new_problem_rows": total_new_prob_rows,
            "truly_new_problem_token_pct": (total_new_prob_tokens as f64 / total_tokens.max(1) as f64 * 10000.0).round() / 100.0,
        },
        "wasi_candidates_exported": wasi_exported_counts,
        "lanes": lane_reports,
    });
    let out_json = args.out_dir.join("stage2_full_audit.json");
    fs::write(&out_json, serde_json::to_string_pretty(&report)?)?;
    eprintln!(
        "[DONE] Audited {} rows ({:.2}M tokens) in {:.2}s -> {}",
        total_rows,
        total_tokens as f64 / 1e6,
        t_start.elapsed().as_secs_f64(),
        out_json.display()
    );
    Ok(())
}

// Stricter join for training selection. Prefix fingerprints are diagnostic only.
impl ExternalOracle {
    pub(crate) fn full_match(&self, body: &str, ph: &str) -> (u8, i32, &'static str) {
        let hash = fingerprints(body).0;
        self.exact_by_u64.get(&hash).or_else(|| self.exact_by_hash_str.get(ph))
            .map(|m| (m.tier, m.cf_rating.unwrap_or(0), m.origin))
            .unwrap_or((0, 0, "unknown"))
    }

    /// Exact full-text or problem-hash match to an executable `rlvr_v4` test suite.
    pub(crate) fn rlvr_exact_match(&self, body: &str, ph: &str) -> Option<(String, bool, u8)> {
        if let Some((id, is_fn, tier, _)) = self.rlvr_exact_str.get(ph) {
            return Some((id.clone(), *is_fn, *tier));
        }
        let hash = fingerprints(body).0;
        if let Some(m) = self.exact_by_u64.get(&hash) {
            if let Some(ref id) = m.rlvr_id {
                return Some((id.clone(), m.rlvr_is_fn.unwrap_or(false), m.tier));
            }
        }
        None
    }
}
