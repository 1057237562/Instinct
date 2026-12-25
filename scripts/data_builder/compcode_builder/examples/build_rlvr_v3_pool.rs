//! Multithreaded Rust builder for `dataset/instinctv3_rlvr_v3/code_train.jsonl`.
//!
//! Starts from the already WASI-verified `dataset/instinctv3_rlvr_v2/code_train.jsonl` (19,995 rows,
//! 100% preserved at priority 0) and augments it with verified multi-test competitive programming
//! problems from `nvidia/Nemotron-RL-coding-competitive_coding` (`dataset/v3_rlvr_sources/nemotron_rl_compcode`).
//!
//! Safety invariants:
//! - 100% holdout self-test against `holdouts_v3_sft.jsonl` (18,299 holdouts incl. LCBv6 1,055).
//! - 100% separation from `code_val_verified.jsonl` (wrapper-stripped exact + 13-gram overlap).
//! - Rejects interactive, special-judge, float-tolerance, and multiple-answer stdio problems.
//! - Normalizes CRLF -> LF on all stdin/stdout unit tests and caps per-problem tests cleanly.
//! - Deduplicates against RLVR v2 and within Nemotron-RL by BOTH full normalized hash and head-32 hash.

mod v3 {
    #[path = "../../src/v3/decontam.rs"]
    pub mod decontam;
}

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use anyhow::{Context, Result};
use arrow_array::{Array, ListArray, StringArray, StructArray};
use clap::Parser;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use v3::decontam::{FlatWords, V3DecontamIndex};

const LCB_SYSTEM_PROMPT: &str = "You are an expert Python programmer. You will be given a question (problem specification) and will generate a correct Python program that matches the specification and passes all tests.";
const LCB_FMT_STDIO: &str = "Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on the sample inputs). Enclose your code within delimiters as follows. Ensure that when the python program runs, it reads the inputs, runs the algorithm and writes output to STDOUT.";
const NEMO_PREFIX_MARKER: &str = "```python\n# Your code here\n```";

#[derive(Parser, Debug)]
struct Args {
    #[arg(long, default_value = "D:/AI/Instinct")]
    root: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/dataset/instinctv3_rlvr_v2/code_train.jsonl")]
    base_rlvr_v2: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/dataset/v3_rlvr_sources/nemotron_rl_compcode")]
    nemotron_rl_dir: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/dataset/instinctv3_rlvr_v3")]
    out_dir: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/dataset/v3_sft_sources/holdouts_v3_sft.jsonl")]
    holdouts: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/dataset/instinctv3_rlvr_v2/code_val_verified.jsonl")]
    rlvr_val: PathBuf,
    #[arg(long, default_value_t = 8)]
    threads: usize,
    #[arg(long, default_value_t = 2)]
    min_tests: usize,
    #[arg(long, default_value_t = 16)]
    max_tests: usize,
    #[arg(long, default_value_t = 65536)]
    max_test_bytes: usize,
}

#[derive(Serialize, Deserialize, Clone)]
struct ProblemRow {
    id: String,
    source: String,
    platform: String,
    difficulty: String,
    is_fn_call: bool,
    fn_name: Option<String>,
    system_prompt: String,
    user_prompt: String,
    inputs: Vec<String>,
    outputs: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    test_prelude: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    test_code: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    entry_point: Option<String>,
    ref_solution: String,
    problem_hash: String,
    wasi_preverified: bool,
    #[serde(skip)]
    norm_hash: u64,
    #[serde(skip)]
    head32_hash: Option<u64>,
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0xf) as usize] as char);
    }
    out
}

fn sha16(s: &str) -> String {
    let d = Sha256::digest(s.as_bytes());
    hex_encode(&d[..8])
}

fn strip_lcb_wrapper(text: &str) -> &str {
    let mut s = text.trim();
    if let Some(rest) = s.strip_prefix("### Question:") {
        s = rest.trim_start();
    }
    if let Some(pos) = s.find("\n### Format:") {
        s = s[..pos].trim_end();
    }
    s
}

fn strip_nemotron_wrapper(text: &str) -> &str {
    let s = text.trim();
    if let Some(pos) = s.find(NEMO_PREFIX_MARKER) {
        return s[pos + NEMO_PREFIX_MARKER.len()..].trim();
    }
    s
}

fn format_lcb_stdio(question: &str) -> String {
    format!(
        "### Question:\n{}\n\n### Format: {}\n```python\n# YOUR CODE HERE\n```\n\n### Answer: (use the provided format with backticks)\n\n",
        question.trim(),
        LCB_FMT_STDIO
    )
}

fn normalize_crlf(s: &str) -> String {
    if !s.contains('\r') {
        return s.to_string();
    }
    s.replace("\r\n", "\n").replace('\r', "\n")
}

fn is_interactive_or_special_judge(text: &str) -> bool {
    let low = text.to_ascii_lowercase();
    for pat in [
        "this is an interactive problem",
        "interactive problem",
        "flush the output",
        "fflush(stdout)",
        "sys.stdout.flush",
        "cout.flush",
        "interactor",
        "interaction protocol",
        "hack the",
        "output any",
        "print any",
        "any valid",
        "any of them",
        "special judge",
        "if there are multiple",
        "multiple solutions",
        "multiple answers",
        "multiple valid",
        "any order",
        "absolute or relative error",
        "relative or absolute error",
        "within 10^-",
        "within 10^{-",
        "error does not exceed",
        "1e-6",
        "1e-9",
        "1e-4",
        "10^-6",
        "10^-9",
        "10^{-6}",
        "10^{-9}",
        "floating point",
        "decimal places",
    ] {
        if low.contains(pat) {
            return true;
        }
    }
    false
}

fn infer_platform(source_col: &str, text: &str) -> String {
    let src = source_col.trim().to_ascii_lowercase();
    if matches!(src.as_str(), "atcoder" | "codeforces" | "codechef" | "aizu" | "hackerearth" | "leetcode") {
        return src;
    }
    let low = text.to_ascii_lowercase();
    if low.contains("takahashi") || low.contains("snuke") || low.contains("aoki") || low.contains("atcoder") {
        return "atcoder".to_string();
    }
    if low.contains("codeforces") || low.contains("polycarp") || low.contains("monocarp") || low.contains("berland") {
        return "codeforces".to_string();
    }
    if !src.is_empty() { src } else { "compcode".to_string() }
}

fn strip_io_boilerplate(text: &str) -> &str {
    for marker in [
        "\nInput\n",
        "\n-----Input-----",
        "\n------ Input Format",
        "\nSample Input",
        "Sample Input 1:",
        "\nConstraints\n",
        "\n### Constraints",
        "\n----Examples-----",
    ] {
        if let Some(pos) = text.find(marker) {
            let prefix = text[..pos].trim();
            if prefix.len() >= 120 {
                return prefix;
            }
        }
    }
    text
}

struct ValIndex {
    exact: HashSet<u64>,
    gram13: HashSet<u64>,
}

impl ValIndex {
    fn from_file(path: &Path) -> Result<Self> {
        let mut exact = HashSet::new();
        let mut df: std::collections::HashMap<u64, usize> = std::collections::HashMap::new();
        if !path.is_file() {
            return Ok(Self { exact, gram13: HashSet::new() });
        }
        let f = File::open(path)?;
        for line in BufReader::new(f).lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let v: Value = serde_json::from_str(&line)?;
            let q = v.get("user_prompt").and_then(|x| x.as_str()).unwrap_or("");
            let body = strip_lcb_wrapper(q);
            let fw_full = FlatWords::from_text(body);
            if fw_full.len() >= 4 {
                exact.insert(fw_full.hash_range(0, fw_full.len()));
            }
            let core = strip_io_boilerplate(body);
            let fw = FlatWords::from_text(core);
            if fw.len() >= 13 {
                let mut doc_grams: HashSet<u64> = HashSet::new();
                for i in 0..=fw.len() - 13 {
                    doc_grams.insert(fw.hash_range(i, i + 13));
                }
                for g in doc_grams {
                    *df.entry(g).or_insert(0) += 1;
                }
            }
        }
        // Exempt boilerplate 13-grams appearing in >= 2 distinct val problems
        let gram13: HashSet<u64> = df.into_iter().filter_map(|(g, c)| if c == 1 { Some(g) } else { None }).collect();
        Ok(Self { exact, gram13 })
    }

    fn overlaps(&self, body: &str) -> bool {
        let fw_full = FlatWords::from_text(body);
        if fw_full.len() >= 4 && self.exact.contains(&fw_full.hash_range(0, fw_full.len())) {
            return true;
        }
        let core = strip_io_boilerplate(body);
        let fw = FlatWords::from_text(core);
        if fw.len() >= 13 {
            for i in 0..=fw.len() - 13 {
                if self.gram13.contains(&fw.hash_range(i, i + 13)) {
                    return true;
                }
            }
        }
        false
    }
}

fn str_at(arr: &dyn Array, i: usize) -> Option<&str> {
    if arr.is_null(i) {
        return None;
    }
    arr.as_any().downcast_ref::<StringArray>().map(|a| a.value(i))
}

/// Evenly select up to `max_tests` pairs from valid tests, keeping first (sample), last (hardest),
/// and evenly spaced interior tests so small & edge cases are both represented.
fn select_tests(pairs: Vec<(String, String)>, max_tests: usize) -> (Vec<String>, Vec<String>) {
    let n = pairs.len();
    if n <= max_tests {
        let mut ins = Vec::with_capacity(n);
        let mut outs = Vec::with_capacity(n);
        for (a, b) in pairs {
            ins.push(a);
            outs.push(b);
        }
        return (ins, outs);
    }
    let mut ins = Vec::with_capacity(max_tests);
    let mut outs = Vec::with_capacity(max_tests);
    for k in 0..max_tests {
        let idx = (k * (n - 1)) / (max_tests - 1).max(1);
        let (ref a, ref b) = pairs[idx];
        ins.push(a.clone());
        outs.push(b.clone());
    }
    (ins, outs)
}

fn collect_nemotron_rl(
    dir: &Path,
    decontam: &V3DecontamIndex,
    val_idx: &ValIndex,
    min_tests: usize,
    max_tests: usize,
    max_test_bytes: usize,
) -> Result<(Vec<ProblemRow>, BTreeMap<String, usize>)> {
    let mut files: Vec<PathBuf> = fs::read_dir(dir)
        .with_context(|| format!("read {:?}", dir))?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("parquet"))
        .collect();
    files.sort();

    let per_file: Vec<(Vec<ProblemRow>, BTreeMap<String, usize>)> = files
        .par_iter()
        .map(|fp| {
            let mut local_rows = Vec::new();
            let mut drops: BTreeMap<String, usize> = BTreeMap::new();
            let mut bump = |k: &str| *drops.entry(k.to_string()).or_insert(0) += 1;

            let f = match File::open(fp) {
                Ok(x) => x,
                Err(_) => {
                    bump("open_err");
                    return (local_rows, drops);
                }
            };
            let builder = match ParquetRecordBatchReaderBuilder::try_new(f) {
                Ok(b) => b.with_batch_size(256),
                Err(_) => {
                    bump("parquet_err");
                    return (local_rows, drops);
                }
            };
            let reader = match builder.build() {
                Ok(r) => r,
                Err(_) => {
                    bump("reader_err");
                    return (local_rows, drops);
                }
            };

            for batch_res in reader {
                let batch = match batch_res {
                    Ok(b) => b,
                    Err(_) => {
                        bump("batch_err");
                        continue;
                    }
                };
                let schema = batch.schema();
                let idx_rcp = match schema.index_of("responses_create_params") {
                    Ok(i) => i,
                    Err(_) => continue,
                };
                let idx_vm = match schema.index_of("verifier_metadata") {
                    Ok(i) => i,
                    Err(_) => continue,
                };
                let idx_hid = schema.index_of("hash_id").ok();
                let idx_ds = schema.index_of("dataset").ok();
                let idx_src = schema.index_of("source").ok();

                let Some(rcp_struct) = batch.column(idx_rcp).as_any().downcast_ref::<StructArray>() else {
                    continue;
                };
                let Some(inp_col) = rcp_struct.column_by_name("input").and_then(|c| c.as_any().downcast_ref::<ListArray>()) else {
                    continue;
                };

                let Some(vm_struct) = batch.column(idx_vm).as_any().downcast_ref::<StructArray>() else {
                    continue;
                };
                let Some(ut_struct) = vm_struct.column_by_name("unit_tests").and_then(|c| c.as_any().downcast_ref::<StructArray>()) else {
                    continue;
                };
                let Some(t_ins_list) = ut_struct.column_by_name("inputs").and_then(|c| c.as_any().downcast_ref::<ListArray>()) else {
                    continue;
                };
                let Some(t_outs_list) = ut_struct.column_by_name("outputs").and_then(|c| c.as_any().downcast_ref::<ListArray>()) else {
                    continue;
                };

                for i in 0..batch.num_rows() {
                    bump("scanned");
                    if rcp_struct.is_null(i) || inp_col.is_null(i) || vm_struct.is_null(i) || ut_struct.is_null(i) {
                        bump("null_col");
                        continue;
                    }
                    // Extract last user message content
                    let msg_arr = inp_col.value(i);
                    let Some(msg_struct) = msg_arr.as_any().downcast_ref::<StructArray>() else {
                        bump("bad_msg");
                        continue;
                    };
                    if msg_struct.len() == 0 {
                        bump("empty_msg");
                        continue;
                    }
                    let Some(content_col) = msg_struct.column_by_name("content") else {
                        bump("no_content");
                        continue;
                    };
                    let Some(raw_prompt) = str_at(content_col.as_ref(), msg_struct.len() - 1) else {
                        bump("null_content");
                        continue;
                    };
                    let q = normalize_crlf(strip_nemotron_wrapper(raw_prompt));
                    let q = q.trim();
                    if q.len() < 40 || q.len() > 14000 {
                        bump("len_bounds");
                        continue;
                    }
                    if is_interactive_or_special_judge(q) {
                        bump("interactive_or_spj");
                        continue;
                    }
                    if decontam.is_contaminated(q, None) {
                        bump("holdout_decontam");
                        continue;
                    }
                    if val_idx.overlaps(q) {
                        bump("val_overlap");
                        continue;
                    }

                    // Extract unit tests
                    if t_ins_list.is_null(i) || t_outs_list.is_null(i) {
                        bump("null_tests");
                        continue;
                    }
                    let ins_v = t_ins_list.value(i);
                    let outs_v = t_outs_list.value(i);
                    let (Some(ins_sa), Some(outs_sa)) = (
                        ins_v.as_any().downcast_ref::<StringArray>(),
                        outs_v.as_any().downcast_ref::<StringArray>(),
                    ) else {
                        bump("bad_tests_type");
                        continue;
                    };
                    let n_pairs = ins_sa.len().min(outs_sa.len());
                    let mut pairs: Vec<(String, String)> = Vec::new();
                    for j in 0..n_pairs {
                        if ins_sa.is_null(j) || outs_sa.is_null(j) {
                            continue;
                        }
                        let iv = normalize_crlf(ins_sa.value(j));
                        let ov = normalize_crlf(outs_sa.value(j));
                        if ov.trim().is_empty() {
                            continue;
                        }
                        if iv.len() + ov.len() <= max_test_bytes {
                            pairs.push((iv, ov));
                        }
                    }
                    if pairs.len() < min_tests {
                        bump("too_few_tests");
                        continue;
                    }
                    let (ins, outs) = select_tests(pairs, max_tests);

                    let fw = FlatWords::from_text(q);
                    if fw.len() < 8 {
                        bump("too_few_words");
                        continue;
                    }
                    let norm_hash = fw.hash_range(0, fw.len());
                    let head32_hash = if fw.len() >= 32 {
                        Some(fw.hash_range(0, 32))
                    } else {
                        None
                    };

                    let hid = idx_hid
                        .and_then(|c| str_at(batch.column(c).as_ref(), i))
                        .unwrap_or("");
                    let ds_col = idx_ds
                        .and_then(|c| str_at(batch.column(c).as_ref(), i))
                        .unwrap_or("nemotron_rl");
                    let src_col = idx_src
                        .and_then(|c| str_at(batch.column(c).as_ref(), i))
                        .unwrap_or("");
                    let plat = infer_platform(src_col, q);
                    let short_id = if hid.len() >= 12 { &hid[..12] } else { "" };
                    let id = if !short_id.is_empty() {
                        format!("nemorl_{}_{}", plat, short_id)
                    } else {
                        format!("nemorl_{}_{:016x}", plat, norm_hash)
                    };
                    let source_tag = if ds_col.contains("codeforces") {
                        "nemotron_rl_or1cf".to_string()
                    } else if ds_col.contains("code_contests") {
                        "nemotron_rl_cc".to_string()
                    } else {
                        format!("nemotron_rl_{}", ds_col)
                    };

                    local_rows.push(ProblemRow {
                        id,
                        source: source_tag,
                        platform: plat,
                        difficulty: "unknown".to_string(),
                        is_fn_call: false,
                        fn_name: None,
                        system_prompt: LCB_SYSTEM_PROMPT.to_string(),
                        user_prompt: format_lcb_stdio(q),
                        inputs: ins,
                        outputs: outs,
                        test_prelude: None,
                        test_code: None,
                        entry_point: None,
                        ref_solution: String::new(),
                        problem_hash: sha16(&format!("nemorl:{:016x}", norm_hash)),
                        wasi_preverified: false,
                        norm_hash,
                        head32_hash,
                    });
                    bump("kept");
                }
            }
            (local_rows, drops)
        })
        .collect();

    let mut all = Vec::new();
    let mut totals: BTreeMap<String, usize> = BTreeMap::new();
    for (mut r, d) in per_file {
        all.append(&mut r);
        for (k, v) in d {
            *totals.entry(k).or_insert(0) += v;
        }
    }
    Ok((all, totals))
}

fn main() -> Result<()> {
    let args = Args::parse();
    rayon::ThreadPoolBuilder::new().num_threads(args.threads).build_global()?;
    let t0 = Instant::now();

    println!("[rlvr-v3] loading holdouts from {:?}...", args.holdouts);
    let decontam = V3DecontamIndex::from_file(&args.holdouts).context("load holdouts")?;
    let (passed, total, _) = decontam.self_test(&args.holdouts)?;
    anyhow::ensure!(passed == total, "Holdout self-test failed: {}/{}", passed, total);
    println!("[rlvr-v3] holdout self-test PASSED: {}/{} ({:.2}s)", passed, total, t0.elapsed().as_secs_f64());

    let val_idx = ValIndex::from_file(&args.rlvr_val)?;
    println!("[rlvr-v3] loaded RLVR val index ({} exact, {} 13-grams)", val_idx.exact.len(), val_idx.gram13.len());

    // 1. Load existing WASI-verified RLVR v2 rows (100% preserved)
    let mut base_rows: Vec<ProblemRow> = Vec::new();
    let mut seen_exact: HashSet<u64> = HashSet::new();
    let mut seen_head32: HashSet<u64> = HashSet::new();
    let mut seen_ids: HashSet<String> = HashSet::new();
    let f = File::open(&args.base_rlvr_v2).with_context(|| format!("open {:?}", args.base_rlvr_v2))?;
    for line in BufReader::new(f).lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let mut r: ProblemRow = serde_json::from_str(&line)?;
        let body = strip_lcb_wrapper(&r.user_prompt);
        let fw = FlatWords::from_text(body);
        if fw.len() >= 8 {
            let nh = fw.hash_range(0, fw.len());
            r.norm_hash = nh;
            seen_exact.insert(nh);
            if fw.len() >= 32 {
                let hh = fw.hash_range(0, 32);
                r.head32_hash = Some(hh);
                seen_head32.insert(hh);
            }
        }
        seen_ids.insert(r.id.clone());
        base_rows.push(r);
    }
    println!(
        "[rlvr-v3] loaded base RLVR v2: {} rows (exact={}, head32={})",
        base_rows.len(),
        seen_exact.len(),
        seen_head32.len()
    );

    // 2. Collect Nemotron-RL competitive coding problems
    let (mut nemo_rows, nemo_stats) = collect_nemotron_rl(
        &args.nemotron_rl_dir,
        &decontam,
        &val_idx,
        args.min_tests,
        args.max_tests,
        args.max_test_bytes,
    )?;
    // Deterministic sort preferring more tests, then id
    nemo_rows.sort_by(|a, b| b.inputs.len().cmp(&a.inputs.len()).then_with(|| a.id.cmp(&b.id)));
    println!("[rlvr-v3] nemotron_rl pre-dedup: {:?}", nemo_stats);

    let mut added_nemo = 0usize;
    let mut dup_exact = 0usize;
    let mut dup_head32 = 0usize;
    let mut dup_id = 0usize;
    let mut nemo_added_by_plat: BTreeMap<String, usize> = BTreeMap::new();
    let mut nemo_added_by_src: BTreeMap<String, usize> = BTreeMap::new();
    for r in nemo_rows {
        if seen_exact.contains(&r.norm_hash) {
            dup_exact += 1;
            continue;
        }
        if let Some(hh) = r.head32_hash {
            if seen_head32.contains(&hh) {
                dup_head32 += 1;
                continue;
            }
        }
        if !seen_ids.insert(r.id.clone()) {
            dup_id += 1;
            continue;
        }
        seen_exact.insert(r.norm_hash);
        if let Some(hh) = r.head32_hash {
            seen_head32.insert(hh);
        }
        *nemo_added_by_plat.entry(r.platform.clone()).or_insert(0) += 1;
        *nemo_added_by_src.entry(r.source.clone()).or_insert(0) += 1;
        base_rows.push(r);
        added_nemo += 1;
    }

    // Deterministic final order by id
    base_rows.sort_by(|a, b| a.id.cmp(&b.id));

    fs::create_dir_all(&args.out_dir)?;
    let out_path = args.out_dir.join("code_train.jsonl");
    let mut w = BufWriter::with_capacity(4 << 20, File::create(&out_path)?);
    let mut hasher = Sha256::new();
    let mut by_src: BTreeMap<String, usize> = BTreeMap::new();
    let mut by_plat: BTreeMap<String, usize> = BTreeMap::new();
    let mut by_diff: BTreeMap<String, usize> = BTreeMap::new();
    let mut fn_cnt = 0usize;
    let mut pre_cnt = 0usize;
    for r in &base_rows {
        *by_src.entry(r.source.clone()).or_insert(0) += 1;
        *by_plat.entry(r.platform.clone()).or_insert(0) += 1;
        *by_diff.entry(r.difficulty.clone()).or_insert(0) += 1;
        if r.is_fn_call { fn_cnt += 1; }
        if r.wasi_preverified { pre_cnt += 1; }
        let line = serde_json::to_string(r)? + "\n";
        w.write_all(line.as_bytes())?;
        hasher.update(line.as_bytes());
    }
    w.flush()?;
    let out_sha = hex_encode(&hasher.finalize());

    if args.rlvr_val.is_file() {
        fs::copy(&args.rlvr_val, args.out_dir.join("code_val_verified.jsonl"))?;
    }

    let report = json!({
        "tool": "build_rlvr_v3_pool",
        "elapsed_sec": (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0,
        "holdouts_self_test": format!("{}/{}", passed, total),
        "output": out_path,
        "output_sha256": out_sha,
        "total_rows": base_rows.len(),
        "base_rlvr_v2_rows": base_rows.len() - added_nemo,
        "added_nemotron_rl_rows": added_nemo,
        "nemotron_dup_exact": dup_exact,
        "nemotron_dup_head32": dup_head32,
        "nemotron_dup_id": dup_id,
        "nemotron_pre_dedup_stats": nemo_stats,
        "nemotron_added_by_platform": nemo_added_by_plat,
        "nemotron_added_by_source": nemo_added_by_src,
        "fn_call_rows": fn_cnt,
        "stdio_rows": base_rows.len() - fn_cnt,
        "wasi_preverified_rows": pre_cnt,
        "final_by_source": by_src,
        "final_by_platform": by_plat,
        "final_by_difficulty": by_diff,
    });
    fs::write(
        args.out_dir.join("build.report.json"),
        serde_json::to_string_pretty(&report)? + "\n",
    )?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
