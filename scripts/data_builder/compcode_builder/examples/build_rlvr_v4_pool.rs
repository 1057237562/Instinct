//! Multithreaded Rust builder for `dataset/instinctv3_rlvr_v4/`:
//!   1. Starts from 0/0/0/0-certified `dataset/instinctv3_rlvr_v3/code_train.jsonl` (25,321 rows).
//!   2. Scans `dataset/v3_sft_sources/open_r1_codeforces/*.parquet` (9 shards, 7,818 Elo-rated CF tasks):
//!      - Backfills exact Elo-derived `difficulty` (`<=1300=easy`, `1400..1800=medium`, `>=1900=hard`)
//!        onto matching `unknown`-difficulty Codeforces problems in `rlvr_v3`!
//!      - Adds all non-duplicate, strictly exact-stdout (`generated_checker` empty, `executable=true`,
//!        `input_mode=="stdio"`, `>=3` official_tests), 0/0/0/0-decontaminated CF problems.
//!   3. Carves out an independent 200-task Hard/Med-balanced `code_val_v4_hard.jsonl`
//!      (target: 40 Easy / 80 Medium / 80 Hard across LeetCode fn-call, AtCoder, and Codeforces,
//!       100% `wasi_preverified == true`, strictly removed from `code_train.jsonl` with exact +
//!       head-32 + 13-gram zero overlap!).
//!   4. Copies legacy `code_val_verified.jsonl` (100 tasks, verified 0 overlap with `code_train.jsonl`)
//!      for continuous apples-to-apples tracking alongside `code_val_v4_hard.jsonl`.
//!   5. Enforces 100% holdout self-test (`holdouts_v3_sft.jsonl`, 18,299 holdouts incl. all 1,055 LCBv6).

mod v3 {
    #[path = "../../src/v3/decontam.rs"]
    pub mod decontam;
}

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use anyhow::{Context, Result};
use arrow_array::{Array, BooleanArray, Int64Array, LargeStringArray, ListArray, StringArray, StructArray};
use clap::Parser;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use v3::decontam::{FlatWords, V3DecontamIndex};

const LCB_SYSTEM_PROMPT: &str = "You are an expert Python programmer. You will be given a question (problem specification) and will generate a correct Python program that matches the specification and passes all tests.";
const LCB_FMT_STDIO: &str = "Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on the sample inputs). Enclose your code within delimiters as follows. Ensure that when the python program runs, it reads the inputs, runs the algorithm and writes output to STDOUT.";

#[derive(Parser, Debug)]
struct Args {
    #[arg(long, default_value = "D:/AI/Instinct/dataset/instinctv3_rlvr_v3/code_train.jsonl")]
    base_rlvr_v3: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/dataset/v3_sft_sources/open_r1_codeforces")]
    or1_cf_dir: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/dataset/instinctv3_rlvr_v4")]
    out_dir: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/dataset/v3_sft_sources/holdouts_v3_sft.jsonl")]
    holdouts: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/dataset/instinctv3_rlvr_v3/code_val_verified.jsonl")]
    legacy_val: PathBuf,
    #[arg(long, default_value_t = 16)]
    threads: usize,
    #[arg(long, default_value_t = 3)]
    min_tests: usize,
    #[arg(long, default_value_t = 16)]
    max_tests: usize,
    #[arg(long, default_value_t = 65536)]
    max_test_bytes: usize,
    #[arg(long, default_value_t = 20261228)]
    seed: u64,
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
    #[serde(skip)]
    core_body: String,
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

fn seeded_key(seed: u64, id: &str) -> u64 {
    let mut h = Sha256::new();
    h.update(seed.to_le_bytes());
    h.update(id.as_bytes());
    let d = h.finalize();
    u64::from_le_bytes(d[..8].try_into().unwrap())
}

fn str_at<'a>(arr: &'a dyn Array, i: usize) -> Option<&'a str> {
    if arr.is_null(i) {
        return None;
    }
    if let Some(a) = arr.as_any().downcast_ref::<StringArray>() {
        return Some(a.value(i));
    }
    if let Some(a) = arr.as_any().downcast_ref::<LargeStringArray>() {
        return Some(a.value(i));
    }
    None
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

fn normalize_crlf(s: &str) -> String {
    if !s.contains('\r') {
        return s.to_string();
    }
    s.replace("\r\n", "\n").replace('\r', "\n")
}

fn format_lcb_stdio(question: &str) -> String {
    format!(
        "### Question:\n{}\n\n### Format: {}\n```python\n# YOUR CODE HERE\n```\n\n### Answer: (use the provided format with backticks)\n\n",
        question.trim(),
        LCB_FMT_STDIO
    )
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

fn elo_to_difficulty(rating: Option<i64>) -> &'static str {
    match rating {
        Some(r) if r <= 1300 => "easy",
        Some(r) if r <= 1800 => "medium",
        Some(_) => "hard",
        None => "unknown",
    }
}

struct ValIndex {
    exact: HashSet<u64>,
    head32: HashSet<u64>,
    gram13: HashSet<u64>,
}

impl ValIndex {
    fn from_bodies(bodies: &[String]) -> Self {
        let mut exact = HashSet::new();
        let mut head32 = HashSet::new();
        let mut df: HashMap<u64, usize> = HashMap::new();
        for body in bodies {
            let fw_full = FlatWords::from_text(body);
            if fw_full.len() >= 4 {
                exact.insert(fw_full.hash_range(0, fw_full.len()));
            }
            if fw_full.len() >= 32 {
                head32.insert(fw_full.hash_range(0, 32));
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
        let gram13: HashSet<u64> = df
            .into_iter()
            .filter_map(|(g, c)| if c == 1 { Some(g) } else { None })
            .collect();
        Self { exact, head32, gram13 }
    }

    fn from_file(path: &Path) -> Result<Self> {
        let mut bodies = Vec::new();
        if path.is_file() {
            for line in BufReader::new(File::open(path)?).lines() {
                let line = line?;
                if line.trim().is_empty() {
                    continue;
                }
                let v: Value = serde_json::from_str(&line)?;
                let q = v.get("user_prompt").and_then(|x| x.as_str()).unwrap_or("");
                bodies.push(strip_lcb_wrapper(q).to_string());
            }
        }
        Ok(Self::from_bodies(&bodies))
    }

    fn overlaps(&self, body: &str) -> bool {
        let fw_full = FlatWords::from_text(body);
        if fw_full.len() >= 4 && self.exact.contains(&fw_full.hash_range(0, fw_full.len())) {
            return true;
        }
        if fw_full.len() >= 32 && self.head32.contains(&fw_full.hash_range(0, 32)) {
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

/// Scans `open_r1_codeforces/*.parquet` for BOTH:
///   - Elo rating map keyed by normalized description head-24 / exact description (to backfill `unknown` CF rows in rlvr_v3)
///   - Clean exact-stdout problems (`executable=true`, `generated_checker` null, `input_mode=="stdio"`, `>=min_tests`)
fn scan_open_r1_codeforces(
    dir: &Path,
    decontam: &V3DecontamIndex,
    legacy_val: &ValIndex,
    min_tests: usize,
    max_tests: usize,
    max_test_bytes: usize,
) -> Result<(Vec<ProblemRow>, HashMap<u64, &'static str>, BTreeMap<String, usize>)> {
    if !dir.is_dir() {
        return Ok((Vec::new(), HashMap::new(), BTreeMap::new()));
    }
    let mut files: Vec<PathBuf> = fs::read_dir(dir)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("parquet"))
        .collect();
    files.sort();

    let per_file: Vec<(Vec<ProblemRow>, Vec<(u64, &'static str)>, BTreeMap<String, usize>)> = files
        .par_iter()
        .map(|fp| {
            let mut local_rows = Vec::new();
            let mut local_elos: Vec<(u64, &'static str)> = Vec::new();
            let mut drops: BTreeMap<String, usize> = BTreeMap::new();
            let mut bump = |k: &str| *drops.entry(k.to_string()).or_insert(0) += 1;

            let Ok(f) = File::open(fp) else { return (local_rows, local_elos, drops); };
            let Ok(builder) = ParquetRecordBatchReaderBuilder::try_new(f) else { return (local_rows, local_elos, drops); };
            let Ok(reader) = builder.with_batch_size(256).build() else { return (local_rows, local_elos, drops); };

            for batch_res in reader {
                let Ok(batch) = batch_res else { continue; };
                let id_c = batch.column_by_name("id");
                let title_c = batch.column_by_name("title");
                let desc_c = batch.column_by_name("description");
                let inf_c = batch.column_by_name("input_format");
                let outf_c = batch.column_by_name("output_format");
                let note_c = batch.column_by_name("note");
                let ex_c = batch.column_by_name("examples").and_then(|c| c.as_any().downcast_ref::<ListArray>());
                let ot_c = batch.column_by_name("official_tests").and_then(|c| c.as_any().downcast_ref::<ListArray>());
                let rat_c = batch.column_by_name("rating").and_then(|c| c.as_any().downcast_ref::<Int64Array>());
                let exec_c = batch.column_by_name("executable").and_then(|c| c.as_any().downcast_ref::<BooleanArray>());
                let im_c = batch.column_by_name("input_mode");
                let chk_c = batch.column_by_name("generated_checker");

                let (Some(id_a), Some(desc_a), Some(ot_a), Some(exec_a), Some(im_a)) =
                    (id_c, desc_c, ot_c, exec_c, im_c)
                else {
                    bump("missing_cols");
                    continue;
                };

                for i in 0..batch.num_rows() {
                    bump("scanned");
                    let desc = str_at(desc_a.as_ref(), i).unwrap_or("").trim();
                    let rating = rat_c.and_then(|a| if a.is_null(i) { None } else { Some(a.value(i)) });
                    let diff = elo_to_difficulty(rating);
                    if !desc.is_empty() && diff != "unknown" {
                        let fw_d = FlatWords::from_text(desc);
                        if fw_d.len() >= 24 {
                            local_elos.push((fw_d.hash_range(0, 24), diff));
                        }
                        if fw_d.len() >= 16 {
                            local_elos.push((fw_d.hash_range(0, 16), diff));
                        }
                    }

                    if exec_a.is_null(i) || !exec_a.value(i) {
                        bump("not_executable");
                        continue;
                    }
                    if str_at(im_a.as_ref(), i) != Some("stdio") {
                        bump("not_stdio");
                        continue;
                    }
                    if let Some(ca) = chk_c {
                        if let Some(cs) = str_at(ca.as_ref(), i) {
                            if !cs.trim().is_empty() {
                                bump("has_custom_checker");
                                continue;
                            }
                        }
                    }
                    if desc.len() < 40 {
                        bump("short_desc");
                        continue;
                    }

                    // Assemble clean problem statement
                    let mut stmt = String::new();
                    if let Some(ta) = title_c {
                        if let Some(t) = str_at(ta.as_ref(), i) {
                            if !t.trim().is_empty() {
                                stmt.push_str(t.trim());
                                stmt.push_str("\n\n");
                            }
                        }
                    }
                    stmt.push_str(desc);
                    if let Some(ia) = inf_c {
                        if let Some(s) = str_at(ia.as_ref(), i) {
                            if !s.trim().is_empty() {
                                stmt.push_str("\n\nInput\n");
                                stmt.push_str(s.trim());
                            }
                        }
                    }
                    if let Some(oa) = outf_c {
                        if let Some(s) = str_at(oa.as_ref(), i) {
                            if !s.trim().is_empty() {
                                stmt.push_str("\n\nOutput\n");
                                stmt.push_str(s.trim());
                            }
                        }
                    }
                    if let Some(exa) = ex_c {
                        if !exa.is_null(i) {
                            let ev = exa.value(i);
                            if let Some(sa) = ev.as_any().downcast_ref::<StructArray>() {
                                if let (Some(ei), Some(eo)) = (sa.column_by_name("input"), sa.column_by_name("output")) {
                                    if sa.len() > 0 {
                                        stmt.push_str("\n\nExamples\n");
                                        for k in 0..sa.len().min(3) {
                                            let iv = str_at(ei.as_ref(), k).unwrap_or("");
                                            let ov = str_at(eo.as_ref(), k).unwrap_or("");
                                            stmt.push_str(&format!("Input\n{}\nOutput\n{}\n", iv.trim_end(), ov.trim_end()));
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if let Some(na) = note_c {
                        if let Some(s) = str_at(na.as_ref(), i) {
                            if !s.trim().is_empty() && s.len() <= 2000 {
                                stmt.push_str("\n\nNote\n");
                                stmt.push_str(s.trim());
                            }
                        }
                    }
                    let q = normalize_crlf(&stmt);
                    let q = q.trim();
                    if q.len() < 40 || q.len() > 14000 {
                        bump("len_bounds");
                        continue;
                    }
                    if is_interactive_or_special_judge(q) {
                        bump("interactive_or_spj");
                        continue;
                    }
                    if decontam.is_contaminated(q, None) || decontam.is_contaminated(desc, None) {
                        bump("holdout_decontam");
                        continue;
                    }
                    if legacy_val.overlaps(q) || legacy_val.overlaps(desc) {
                        bump("val_overlap");
                        continue;
                    }

                    if ot_a.is_null(i) {
                        bump("null_tests");
                        continue;
                    }
                    let tv = ot_a.value(i);
                    let Some(tsa) = tv.as_any().downcast_ref::<StructArray>() else {
                        bump("bad_tests");
                        continue;
                    };
                    let (Some(ti), Some(to)) = (tsa.column_by_name("input"), tsa.column_by_name("output")) else {
                        bump("bad_tests_fields");
                        continue;
                    };
                    let mut pairs = Vec::new();
                    for k in 0..tsa.len() {
                        let (Some(iv), Some(ov)) = (str_at(ti.as_ref(), k), str_at(to.as_ref(), k)) else {
                            continue;
                        };
                        let iv = normalize_crlf(iv);
                        let ov = normalize_crlf(ov);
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

                    let fw_q = FlatWords::from_text(q);
                    let fw_d = FlatWords::from_text(desc);
                    if fw_q.len() < 8 {
                        bump("too_few_words");
                        continue;
                    }
                    let norm_hash = fw_q.hash_range(0, fw_q.len());
                    let head32_hash = if fw_d.len() >= 32 {
                        Some(fw_d.hash_range(0, 32))
                    } else if fw_q.len() >= 32 {
                        Some(fw_q.hash_range(0, 32))
                    } else {
                        None
                    };
                    let raw_id = str_at(id_a.as_ref(), i).unwrap_or("cf").replace('/', "_");
                    let id = format!("or1cf_v4_{}", raw_id);
                    local_rows.push(ProblemRow {
                        id,
                        source: "open_r1_codeforces_v4".to_string(),
                        platform: "codeforces".to_string(),
                        difficulty: diff.to_string(),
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
                        problem_hash: sha16(&format!("or1cf_v4:{raw_id}:{norm_hash:016x}")),
                        wasi_preverified: false,
                        norm_hash,
                        head32_hash,
                        core_body: q.to_string(),
                    });
                    bump("kept");
                }
            }
            (local_rows, local_elos, drops)
        })
        .collect();

    let mut all_rows = Vec::new();
    let mut elo_map: HashMap<u64, &'static str> = HashMap::new();
    let mut totals: BTreeMap<String, usize> = BTreeMap::new();
    for (mut r, elos, d) in per_file {
        all_rows.append(&mut r);
        for (h, diff) in elos {
            elo_map.entry(h).or_insert(diff);
        }
        for (k, v) in d {
            *totals.entry(k).or_insert(0) += v;
        }
    }
    Ok((all_rows, elo_map, totals))
}

fn main() -> Result<()> {
    let args = Args::parse();
    rayon::ThreadPoolBuilder::new().num_threads(args.threads).build_global()?;
    let t0 = Instant::now();

    println!("[rlvr-v4] loading holdouts from {:?}...", args.holdouts);
    let decontam = V3DecontamIndex::from_file(&args.holdouts)?;
    let (passed, total, _) = decontam.self_test(&args.holdouts)?;
    anyhow::ensure!(passed == total, "Holdout self-test failed: {}/{}", passed, total);
    println!("[rlvr-v4] holdout self-test PASSED: {}/{}", passed, total);

    let legacy_val = ValIndex::from_file(&args.legacy_val)?;
    println!("[rlvr-v4] legacy val index: {} exact, {} 13-grams", legacy_val.exact.len(), legacy_val.gram13.len());

    // 1. Scan open_r1_codeforces for Elo backfill + brand-new Hard/Med CF tasks
    let (mut cf_new, elo_map, cf_stats) = scan_open_r1_codeforces(
        &args.or1_cf_dir,
        &decontam,
        &legacy_val,
        args.min_tests,
        args.max_tests,
        args.max_test_bytes,
    )?;
    println!("[rlvr-v4] open_r1_codeforces scan: elo_keys={} stats={:?}", elo_map.len(), cf_stats);

    // 2. Load certified RLVR v3 rows + backfill Elo difficulty on unknown CF rows
    let mut all_rows: Vec<ProblemRow> = Vec::new();
    let mut seen_exact: HashSet<u64> = HashSet::new();
    let mut seen_head32: HashSet<u64> = HashSet::new();
    let mut seen_desc24: HashSet<u64> = HashSet::new();
    let mut seen_ids: HashSet<String> = HashSet::new();
    let mut backfilled_elo = 0usize;

    let f = File::open(&args.base_rlvr_v3).with_context(|| format!("open {:?}", args.base_rlvr_v3))?;
    for line in BufReader::new(f).lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let mut r: ProblemRow = serde_json::from_str(&line)?;
        let body = strip_lcb_wrapper(&r.user_prompt).to_string();
        let fw = FlatWords::from_text(&body);
        if fw.len() >= 8 {
            let nh = fw.hash_range(0, fw.len());
            r.norm_hash = nh;
            seen_exact.insert(nh);
            if fw.len() >= 32 {
                let hh = fw.hash_range(0, 32);
                r.head32_hash = Some(hh);
                seen_head32.insert(hh);
            }
            if fw.len() >= 24 {
                seen_desc24.insert(fw.hash_range(0, 24));
            }
            // Also index after title line for dedup & Elo matching
            if let Some(nl) = body.find("\n\n") {
                let after = body[nl + 2..].trim();
                let fwa = FlatWords::from_text(after);
                if fwa.len() >= 24 {
                    seen_desc24.insert(fwa.hash_range(0, 24));
                    if r.difficulty == "unknown" {
                        if let Some(&d) = elo_map.get(&fwa.hash_range(0, 24)) {
                            r.difficulty = d.to_string();
                            backfilled_elo += 1;
                        }
                    }
                }
                if r.difficulty == "unknown" && fwa.len() >= 16 {
                    if let Some(&d) = elo_map.get(&fwa.hash_range(0, 16)) {
                        r.difficulty = d.to_string();
                        backfilled_elo += 1;
                    }
                }
            }
            if r.difficulty == "unknown" && fw.len() >= 24 {
                if let Some(&d) = elo_map.get(&fw.hash_range(0, 24)) {
                    r.difficulty = d.to_string();
                    backfilled_elo += 1;
                }
            }
            if r.difficulty == "unknown" && fw.len() >= 16 {
                if let Some(&d) = elo_map.get(&fw.hash_range(0, 16)) {
                    r.difficulty = d.to_string();
                    backfilled_elo += 1;
                }
            }
        }
        r.core_body = body;
        seen_ids.insert(r.id.clone());
        all_rows.push(r);
    }
    println!("[rlvr-v4] loaded rlvr_v3: {} rows (Elo backfilled: {})", all_rows.len(), backfilled_elo);

    // 3. Add brand-new non-duplicate open_r1_codeforces problems
    cf_new.sort_by(|a, b| b.inputs.len().cmp(&a.inputs.len()).then_with(|| a.id.cmp(&b.id)));
    let mut added_cf = 0usize;
    let mut cf_dup = 0usize;
    for r in cf_new {
        let fw = FlatWords::from_text(&r.core_body);
        let d24 = if fw.len() >= 24 { Some(fw.hash_range(0, 24)) } else { None };
        let after_d24 = r.core_body.find("\n\n").and_then(|nl| {
            let fwa = FlatWords::from_text(r.core_body[nl + 2..].trim());
            if fwa.len() >= 24 { Some(fwa.hash_range(0, 24)) } else { None }
        });
        if seen_exact.contains(&r.norm_hash)
            || r.head32_hash.map(|h| seen_head32.contains(&h)).unwrap_or(false)
            || d24.map(|h| seen_desc24.contains(&h)).unwrap_or(false)
            || after_d24.map(|h| seen_desc24.contains(&h)).unwrap_or(false)
            || !seen_ids.insert(r.id.clone())
        {
            cf_dup += 1;
            continue;
        }
        seen_exact.insert(r.norm_hash);
        if let Some(h) = r.head32_hash { seen_head32.insert(h); }
        if let Some(h) = d24 { seen_desc24.insert(h); }
        if let Some(h) = after_d24 { seen_desc24.insert(h); }
        all_rows.push(r);
        added_cf += 1;
    }
    println!("[rlvr-v4] added {} new Elo-rated CF problems (deduped {}) -> total pool={}", added_cf, cf_dup, all_rows.len());

    // 4. Carve out independent 200-task Hard/Med-balanced `code_val_v4_hard.jsonl`
    // Quotas (all wasi_preverified == true):
    //   - leetcode (fn-call): 15 easy, 28 medium, 27 hard (= 70)
    //   - atcoder  (stdio):   12 easy, 24 medium, 24 hard (= 60)
    //   - codeforces (stdio): 13 easy, 28 medium, 29 hard (= 70)
    //   Total: 40 easy, 80 medium, 80 hard = 200 tasks!
    let quotas: &[(&str, &str, usize)] = &[
        ("leetcode", "easy", 15),
        ("leetcode", "medium", 28),
        ("leetcode", "hard", 27),
        ("atcoder", "easy", 12),
        ("atcoder", "medium", 24),
        ("atcoder", "hard", 24),
        ("codeforces", "easy", 13),
        ("codeforces", "medium", 28),
        ("codeforces", "hard", 29),
    ];

    let mut cand_indices: Vec<usize> = (0..all_rows.len())
        .filter(|&i| all_rows[i].wasi_preverified && matches!(all_rows[i].difficulty.as_str(), "easy" | "medium" | "hard"))
        .collect();
    cand_indices.sort_by_key(|&i| seeded_key(args.seed ^ 0x7a10_0400, &all_rows[i].id));

    let mut picked_val_idx: HashSet<usize> = HashSet::new();
    let mut val_rows: Vec<ProblemRow> = Vec::new();
    for &(plat, diff, target_n) in quotas {
        let mut got = 0usize;
        for &i in &cand_indices {
            if got >= target_n {
                break;
            }
            if picked_val_idx.contains(&i) {
                continue;
            }
            let r = &all_rows[i];
            if r.platform == plat && r.difficulty == diff {
                picked_val_idx.insert(i);
                val_rows.push(r.clone());
                got += 1;
            }
        }
        // Fallback within same difficulty if one platform has fewer preverified rows (e.g. AtCoder Hard)
        if got < target_n {
            for &i in &cand_indices {
                if got >= target_n {
                    break;
                }
                if picked_val_idx.contains(&i) {
                    continue;
                }
                let r = &all_rows[i];
                if r.difficulty == diff {
                    picked_val_idx.insert(i);
                    val_rows.push(r.clone());
                    got += 1;
                }
            }
        }
    }

    // Build strict 13-gram ValIndex over BOTH new hard val AND legacy val to purge any near-duplicates from train!
    let val_bodies: Vec<String> = val_rows.iter().map(|r| r.core_body.clone()).collect();
    let hard_val_idx = ValIndex::from_bodies(&val_bodies);
    let mut train_rows: Vec<ProblemRow> = Vec::with_capacity(all_rows.len());
    let mut purged_near_val = 0usize;
    for (i, r) in all_rows.into_iter().enumerate() {
        if picked_val_idx.contains(&i) {
            continue;
        }
        if hard_val_idx.overlaps(&r.core_body) || legacy_val.overlaps(&r.core_body) {
            purged_near_val += 1;
            continue;
        }
        train_rows.push(r);
    }

    train_rows.sort_by(|a, b| a.id.cmp(&b.id));
    val_rows.sort_by(|a, b| a.id.cmp(&b.id));

    fs::create_dir_all(&args.out_dir)?;
    let write_jsonl = |path: &Path, rows: &[ProblemRow]| -> Result<String> {
        let mut w = BufWriter::with_capacity(4 << 20, File::create(path)?);
        let mut h = Sha256::new();
        for r in rows {
            let line = serde_json::to_string(r)? + "\n";
            w.write_all(line.as_bytes())?;
            h.update(line.as_bytes());
        }
        w.flush()?;
        Ok(hex_encode(&h.finalize()))
    };

    let train_path = args.out_dir.join("code_train.jsonl");
    let hard_val_path = args.out_dir.join("code_val_v4_hard.jsonl");
    let train_sha = write_jsonl(&train_path, &train_rows)?;
    let hard_val_sha = write_jsonl(&hard_val_path, &val_rows)?;
    if args.legacy_val.is_file() {
        fs::copy(&args.legacy_val, args.out_dir.join("code_val_verified.jsonl"))?;
    }

    let mut tr_plat: BTreeMap<String, usize> = BTreeMap::new();
    let mut tr_diff: BTreeMap<String, usize> = BTreeMap::new();
    let mut tr_fn = 0usize;
    for r in &train_rows {
        *tr_plat.entry(r.platform.clone()).or_insert(0) += 1;
        *tr_diff.entry(r.difficulty.clone()).or_insert(0) += 1;
        if r.is_fn_call { tr_fn += 1; }
    }
    let mut v_plat: BTreeMap<String, usize> = BTreeMap::new();
    let mut v_diff: BTreeMap<String, usize> = BTreeMap::new();
    let mut v_fn = 0usize;
    for r in &val_rows {
        *v_plat.entry(r.platform.clone()).or_insert(0) += 1;
        *v_diff.entry(r.difficulty.clone()).or_insert(0) += 1;
        if r.is_fn_call { v_fn += 1; }
    }

    let report = json!({
        "tool": "build_rlvr_v4_pool",
        "elapsed_sec": (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0,
        "holdouts_self_test": format!("{}/{}", passed, total),
        "train_path": train_path,
        "train_sha256": train_sha,
        "train_rows": train_rows.len(),
        "train_fn_call": tr_fn,
        "train_by_platform": tr_plat,
        "train_by_difficulty": tr_diff,
        "hard_val_path": hard_val_path,
        "hard_val_sha256": hard_val_sha,
        "hard_val_rows": val_rows.len(),
        "hard_val_fn_call": v_fn,
        "hard_val_by_platform": v_plat,
        "hard_val_by_difficulty": v_diff,
        "elo_backfilled_rows": backfilled_elo,
        "added_open_r1_cf_rows": added_cf,
        "purged_near_val_duplicates": purged_near_val,
        "open_r1_cf_scan": cf_stats,
    });
    fs::write(
        args.out_dir.join("build.report.json"),
        serde_json::to_string_pretty(&report)? + "\n",
    )?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
