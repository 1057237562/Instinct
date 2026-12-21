//! Multithreaded Rust cleaner, deduplicator, decontaminator, and auditor for CPT v3.
//!
//! Subcommands:
//!   1. `clean-verified`: Clean, format, deduplicate (against Stage 1, Stage 2, OCR bank,
//!      ALL SFT/RLVR protected prompts, BOTH holdouts_v3.jsonl & holdouts_v3_sft.jsonl,
//!      LCB v6 date/URL/PID guard, and cross-source problem dedup), H4-H6 normalize,
//!      quality/CoT-loop/identity filter, and tokenize all 6 verified coding/execution sources.
//!   2. `filter-existing`: Scan eligible existing UltraData-Code-L3 (`python_*`) and
//!      `math_long` candidates in `capacity.tsv` to flag teacher-CoT leaks, unbalanced quotes,
//!      expanded foreign-identity leaks, and `holdouts_v3.jsonl` + `holdouts_v3_sft.jsonl` hits.
//!   3. `audit-jsonl`: Independent multithreaded Rust audit over final assembled JSONL proving
//!      zero overlaps against BOTH holdouts_v3.jsonl & holdouts_v3_sft.jsonl, zero H4-H6 headers,
//!      zero identity/refusal claims, zero leaked teacher-CoT markers, and exact token sum.

#[allow(dead_code)]
#[path = "../src/decontam.rs"]
mod decontam;
#[allow(dead_code)]
#[path = "../src/quality.rs"]
mod quality;
#[allow(dead_code)]
#[path = "../src/sanitize.rs"]
mod sanitize;

use anyhow::{ensure, Context, Result};
use arrow_array::{
    Array, Float32Array, Float64Array, Int64Array, LargeStringArray, ListArray,
    StringArray, StructArray,
};
use clap::{Parser, Subcommand};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use rayon::prelude::*;
use regex::Regex;
use serde::Serialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;
use tokenizers::Tokenizer;

static TOK_BYTES: OnceLock<Vec<u8>> = OnceLock::new();

fn init_tok(path: &Path) -> Result<()> {
    let bytes = fs::read(path).with_context(|| format!("read tokenizer {:?}", path))?;
    let _ = TOK_BYTES.set(bytes);
    Ok(())
}

fn count_v3_tokens(text: &str) -> Result<u64> {
    use std::cell::OnceCell;
    thread_local! {
        static TL_TOK: OnceCell<Tokenizer> = OnceCell::new();
    }
    TL_TOK.with(|cell| {
        let tok = cell.get_or_init(|| {
            let bytes = TOK_BYTES.get().expect("tokenizer not initialized");
            Tokenizer::from_bytes(bytes).expect("parse tokenizer.json")
        });
        let enc = tok
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("tokenize error: {e}"))?;
        Ok((enc.len() + 2) as u64)
    })
}

fn fp128(x: &[u8]) -> u128 {
    u128::from_be_bytes(Sha256::digest(x)[..16].try_into().unwrap())
}

fn fp128_hex(text: &str) -> String {
    let d = Sha256::digest(text.trim().as_bytes());
    let mut s = String::with_capacity(32);
    for b in &d[..16] {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

/// Exact same normalization as `cpt_pool.rs::norm`.
fn norm_hash(t: &str) -> u128 {
    let mut buf = Vec::with_capacity(t.len());
    for b in t.bytes() {
        if !b.is_ascii_whitespace() && b != b'`' && b != b'$' {
            buf.push(b.to_ascii_lowercase());
        }
    }
    fp128(&buf)
}

/// Exact same problem extractor as `cpt_pool.rs::question`.
fn extract_question(t: &str) -> Option<&str> {
    let t = t.trim();
    let body = if let Some(s) = t.strip_prefix("### Problem\n") {
        s
    } else if t.starts_with("### Problem:") {
        t.split_once('\n')?.1
    } else if let Some(s) = t.strip_prefix("### Question:\n") {
        s
    } else {
        return None;
    };
    let mut q = body;
    for mark in [
        "\n### Analysis",
        "\n### Starter Code",
        "\n### Solution",
        "\n### Editorial",
        "\n### Answer",
        "\n### Response",
        "\n### Format",
        "\n### Unit Tests",
        "\n### Execution Trace",
        "\n### Buggy Attempt",
    ] {
        if let Some((s, _)) = q.split_once(mark) {
            q = s;
        }
    }
    let q = q.trim();
    if matches!(q, "" | "-" | "..." | "None" | "N/A") {
        None
    } else {
        Some(q)
    }
}

#[allow(dead_code)]
fn first_line_proxy(t: &str) -> Option<u128> {
    let line = t
        .lines()
        .map(|s| s.trim_start_matches([' ', '#', '\t', '/', '"', '\'']))
        .find(|s| !s.is_empty())
        .unwrap_or("");
    if line.len() >= 48 && !line.starts_with("def ") && !line.starts_with("import ") {
        Some(norm_hash(line))
    } else {
        None
    }
}

/// Strip common prompt wrappers so dedup catches wrapped vs unwrapped versions of the same task.
fn strip_prompt_wrappers(raw: &str) -> String {
    let mut s = raw.trim();
    for prefix in [
        "Please provide a self-contained Python script that solves the following problem in a markdown code block:",
        "Solve the following coding problem using the programming language python:",
        "Write a Python program to solve the following problem:",
        "Write a python program to solve the following problem:",
        "Solve the following competitive programming problem in Python:",
        "You are given the following problem:",
        "### Problem\n",
        "### Problem:\n",
        "Problem:\n",
    ] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest.trim();
        }
    }
    if let Some(rest) = s.strip_prefix("```python") {
        s = rest.trim();
        if let Some(inner) = s.strip_suffix("```") {
            s = inner.trim();
        }
    } else if let Some(rest) = s.strip_prefix("```") {
        s = rest.trim();
        if let Some(inner) = s.strip_suffix("```") {
            s = inner.trim();
        }
    }
    if let Some(rest) = s.strip_prefix("\"\"\"") {
        if let Some((doc, _)) = rest.split_once("\"\"\"") {
            let doc = doc.trim();
            if doc.len() >= 40 {
                return doc.to_string();
            }
        }
    }
    s.to_string()
}

fn prompt_keys(raw: &str) -> Vec<u128> {
    let mut keys = Vec::with_capacity(3);
    let r = raw.trim();
    if r.is_empty() {
        return keys;
    }
    keys.push(norm_hash(r));
    if let Some(q) = extract_question(r) {
        let h = norm_hash(q);
        if !keys.contains(&h) {
            keys.push(h);
        }
    }
    let stripped = strip_prompt_wrappers(r);
    if !stripped.is_empty() && stripped != r {
        let h = norm_hash(&stripped);
        if !keys.contains(&h) {
            keys.push(h);
        }
    }
    keys
}

fn read_idx_u128(path: &Path) -> Result<HashSet<u128>> {
    let n = fs::metadata(path)?.len() as usize;
    let expected: BTreeMap<String, [usize; 3]> =
        serde_json::from_reader(File::open(path.with_extension("json"))?)?;
    ensure!(
        n == expected.values().map(|v| v[0]).sum::<usize>() * 48,
        "incomplete index {:?}",
        path
    );
    let mut set = HashSet::with_capacity(n / 48 + n / 192);
    let mut reader = BufReader::with_capacity(1 << 20, File::open(path)?);
    let mut buf = [0u8; 48];
    for _ in 0..n / 48 {
        reader.read_exact(&mut buf)?;
        for b in buf.chunks_exact(16) {
            let k = u128::from_le_bytes(b.try_into().unwrap());
            if k != 0 {
                set.insert(k);
            }
        }
    }
    Ok(set)
}

fn load_protected_prompts(paths: &[PathBuf], root: &Path) -> Result<HashSet<u128>> {
    let parts: Result<Vec<Vec<u128>>> = paths
        .par_iter()
        .map(|rel| -> Result<Vec<u128>> {
            let p = if rel.is_absolute() {
                rel.clone()
            } else {
                root.join(rel)
            };
            let mut out = Vec::new();
            let f = File::open(&p).with_context(|| format!("open protected {:?}", p))?;
            for line in BufReader::with_capacity(1 << 20, f).lines() {
                let line = line?;
                if line.trim().is_empty() {
                    continue;
                }
                let v: Value = serde_json::from_str(&line)?;
                let t = v
                    .get("question")
                    .and_then(|x| x.as_str())
                    .or_else(|| v.get("user_prompt").and_then(|x| x.as_str()))
                    .or_else(|| {
                        v.get("conversations")
                            .and_then(|c| c.as_array())?
                            .iter()
                            .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("user"))?
                            .get("content")
                            .and_then(|x| x.as_str())
                    })
                    .or_else(|| {
                        v.get("messages")
                            .and_then(|c| c.as_array())?
                            .iter()
                            .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("user"))?
                            .get("content")
                            .and_then(|x| x.as_str())
                    });
                let Some(t) = t else {
                    continue;
                };
                let q = extract_question(t)
                    .unwrap_or(t)
                    .split("\n\nStarter code:")
                    .next()
                    .unwrap_or(t);
                out.extend(prompt_keys(q));
            }
            Ok(out)
        })
        .collect();
    let mut set = HashSet::new();
    for v in parts? {
        set.extend(v);
    }
    Ok(set)
}

fn load_holdout_ids(paths: &[PathBuf]) -> Result<HashSet<String>> {
    let mut ids = HashSet::new();
    for p in paths {
        let f = File::open(p).with_context(|| format!("open holdout {:?}", p))?;
        for line in BufReader::new(f).lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let v: Value = serde_json::from_str(&line)?;
            if let Some(id) = v.get("id").and_then(|x| x.as_str()) {
                let norm = id.trim().to_ascii_lowercase();
                if norm.len() >= 3 {
                    ids.insert(norm.clone());
                    for pref in ["codeforces_", "atcoder_", "leetcode_", "cf_", "ac_"] {
                        if let Some(s) = norm.strip_prefix(pref) {
                            ids.insert(s.to_string());
                        }
                    }
                }
            }
        }
    }
    Ok(ids)
}

struct MultiHoldout {
    indices: Vec<(String, decontam::DecontamIndex)>,
    ids: HashSet<String>,
    short_exact: HashSet<u128>,
}

impl MultiHoldout {
    fn load(paths: &[PathBuf]) -> Result<Self> {
        let mut indices = Vec::new();
        let mut short_exact = HashSet::new();
        for p in paths {
            let idx = decontam::DecontamIndex::from_file(p)?;
            let (total, hits, _) = idx.self_test(p)?;
            let mut short_rows = 0usize;
            for line in BufReader::new(File::open(p)?).lines() {
                let line = line?;
                if line.trim().is_empty() {
                    continue;
                }
                let v: Value = serde_json::from_str(&line)?;
                let text = v.get("text").and_then(|x| x.as_str()).unwrap_or("");
                if decontam::normalize_words(text).len() < 8 {
                    short_rows += 1;
                    short_exact.insert(norm_hash(text));
                }
            }
            ensure!(
                hits + short_rows >= total && total > 0,
                "holdout self-test failed for {:?}: hits={hits} short={short_rows} total={total}",
                p
            );
            eprintln!(
                "Loaded holdout {:?}: {} problems (self-test {}/{}, short<8w={}, exempt_13g={})",
                p.file_name().unwrap_or_default(),
                idx.holdout_count,
                hits,
                total,
                short_rows,
                idx.exempted_common_13grams
            );
            indices.push((p.display().to_string(), idx));
        }
        let ids = load_holdout_ids(paths)?;
        Ok(Self {
            indices,
            ids,
            short_exact,
        })
    }

    fn is_contaminated(&self, text: &str, title: Option<&str>, pid: Option<&str>) -> bool {
        if self.short_exact.contains(&norm_hash(text)) {
            return true;
        }
        if let Some(p) = pid {
            let pl = p.trim().to_ascii_lowercase();
            if self.ids.contains(&pl) {
                return true;
            }
            for pref in ["codeforces_", "atcoder_", "leetcode_", "cf_", "ac_"] {
                if let Some(s) = pl.strip_prefix(pref) {
                    if self.ids.contains(s) {
                        return true;
                    }
                }
            }
        }
        for (_, idx) in &self.indices {
            if idx.is_contaminated(text, title) {
                return true;
            }
        }
        false
    }
}

// ── Shared Regexes ──────────────────────────────────────────────────────────

fn rx_h4_h6_prose() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?m)^([ \t]*)#{4,6} ").unwrap())
}

fn rx_h4_py() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?m)^([ \t]*)#### ").unwrap())
}

fn normalize_headers(text: &str, pure_python: bool) -> String {
    if pure_python {
        rx_h4_py().replace_all(text, "${1}### ").into_owned()
    } else {
        rx_h4_h6_prose().replace_all(text, "${1}### ").into_owned()
    }
}

/// Comprehensive foreign-model identity / refusal / AI-persona filter.
fn rx_foreign_identity() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(concat!(
            r"(?i)(?:i am|i'm|my name is|you are|call me)\s+(?:a\s+|an\s+|your\s+)?",
            r"(?:qwen\w*|chatgpt|claude\b|deepseek\w*|gemini\w*|chatglm\d*|llama[\w .-]*|mistral[\w .-]*|nemotron[\w .-]*|minicpm\w*|kimi\b|通义千问|文心一言|豆包)",
            r"|(?:as an ai(?: language model| assistant)?|as a large language model|i am an ai(?: language model| assistant)?|i'm an ai(?: language model| assistant)?)",
            r"|(?:(?:created|developed|trained|powered)\s+by\s+(?:openai|anthropic|alibaba|deepseek|google deepmind|zhipu|baidu|nvidia|meta ai|mistral|openbmb|modelbest|codeium))",
            r"|(?:(?:我是|我叫|我是由|对不起，我是).{0,20}(?:qwen|通义千问|阿里云|chatgpt|openai|claude|deepseek|智谱|chatglm|文心一言|豆包|kimi|人工智能|语言模型|ai助手))",
            r"|(?:developer on alibaba coud:|doesn't represent alibaba cloud's opinion|post was created by chatgpt|this content created by chatgpt)",
            r"|(?:\\(?:author|affiliation)\{[^}]*(?:qwen|alibaba|chatgpt|openai|deepseek|claude\b|anthropic|gemini|chatglm))",
            r"|(?m)^\s*(?:\*\*)?(?:Qwen|ChatGPT|DeepSeek|Claude|Gemini|ChatGLM\d*|GPT-?[34]o?|通义千问|文心一言|豆包|Kimi)(?:\*\*)?\s*:"
        ))
        .unwrap()
    })
}

/// High-precision synthetic-teacher CoT leakage detector for raw UltraData-Code-L3 Python & Math.
fn rx_teacher_cot_leak() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(concat!(
            r"(?i)(?:write the final (?:answer|response|solution)",
            r"|produce the final answer",
            r"|create an independent task",
            r"|no main guard",
            r"|let's write the (?:code|solution|final answer|final response)",
            r"|let me double[ -]check",
            r"|wait,\s+let's",
            r"|okay,\s+let's",
            r"|the user wants me to",
            r"|without any extra explanation",
            r"|here is the final (?:python )?(?:code|solution|script):)"
        ))
        .unwrap()
    })
}

fn rx_scaffold_or_bad_code() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)#\s*write your code|from solution import |<think>|</think>|<image>|\[image\]|<\|im_start\|>|<\|im_end\|>").unwrap()
    })
}

fn has_unbalanced_triple_quotes(text: &str) -> bool {
    let dq = text.matches("\"\"\"").count();
    let sq = text.matches("'''").count();
    (dq % 2 != 0) || (sq % 2 != 0)
}

fn common_reject_reason(text: &str, is_code: bool, check_cot_leak: bool) -> Option<&'static str> {
    if let Some(r) = quality::check_text_quality(text, is_code) {
        return Some(r);
    }
    if rx_foreign_identity().is_match(text) {
        return Some("foreign_identity_extended");
    }
    if rx_scaffold_or_bad_code().is_match(text) {
        return Some("scaffold_or_think_tag");
    }
    if check_cot_leak && rx_teacher_cot_leak().is_match(text) {
        return Some("teacher_cot_leak");
    }
    None
}

// ── Arrow Helpers ───────────────────────────────────────────────────────────

fn col_str<'a>(arr: &'a dyn Array, row: usize) -> Option<&'a str> {
    if arr.is_null(row) {
        return None;
    }
    if let Some(s) = arr.as_any().downcast_ref::<StringArray>() {
        Some(s.value(row))
    } else if let Some(s) = arr.as_any().downcast_ref::<LargeStringArray>() {
        Some(s.value(row))
    } else {
        None
    }
}

fn col_f64(arr: &dyn Array, row: usize) -> Option<f64> {
    if arr.is_null(row) {
        return None;
    }
    if let Some(a) = arr.as_any().downcast_ref::<Float64Array>() {
        Some(a.value(row))
    } else if let Some(a) = arr.as_any().downcast_ref::<Float32Array>() {
        Some(a.value(row) as f64)
    } else {
        None
    }
}

fn col_id_string(arr: &dyn Array, row: usize) -> String {
    if arr.is_null(row) {
        return String::new();
    }
    if let Some(s) = col_str(arr, row) {
        return s.to_string();
    }
    if let Some(a) = arr.as_any().downcast_ref::<Int64Array>() {
        return a.value(row).to_string();
    }
    String::new()
}

fn list_parquets(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut v: Vec<PathBuf> = fs::read_dir(dir)
        .with_context(|| format!("read_dir {:?}", dir))?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "parquet"))
        .collect();
    v.sort();
    Ok(v)
}

// ── HardTests LCB v6 Date & URL/PID Guard ───────────────────────────────────

fn rx_cf_contest_num() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)(?:codeforces_|/contest/|/problemset/problem/)(\d{1,5})").unwrap()
    })
}

fn rx_ac_year_recent() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"202[3-9]").unwrap())
}

fn rx_ac_series() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)(abc|arc|agc|ahc)(\d{3})").unwrap())
}

fn rx_ac_year_old() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"201\d|202[0-2]").unwrap())
}

/// Returns true if the HardTests problem is strictly verified pre-2023-05-01 (safe from LCB v6).
fn hardtests_is_date_safe(platform: &str, contest_date: &str, pid: &str, url: &str) -> bool {
    let plat = platform.trim().to_ascii_lowercase();
    let cd = contest_date.trim();
    if !cd.is_empty() {
        // Require strict YYYY-MM-DD prefix and strictly before 2023-05-01.
        let b = cd.as_bytes();
        if b.len() < 10 || b[4] != b'-' || b[7] != b'-' || !b[0..4].iter().all(|c| c.is_ascii_digit()) {
            return false;
        }
        return &cd[..10] < "2023-05-01";
    }
    // Undated row: apply strict conservative per-platform guard.
    let combined = format!("{pid} {url}");
    if rx_ac_year_recent().is_match(&combined) {
        return false;
    }
    match plat.as_str() {
        "codeforces" => {
            if let Some(cap) = rx_cf_contest_num().captures(&combined) {
                if let Ok(num) = cap[1].parse::<u32>() {
                    return num > 0 && num < 1825;
                }
            }
            false
        }
        "atcoder" => {
            if let Some(cap) = rx_ac_series().captures(&combined) {
                let kind = cap[1].to_ascii_lowercase();
                if let Ok(num) = cap[2].parse::<u32>() {
                    return match kind.as_str() {
                        "abc" => num < 300,
                        "arc" => num < 160,
                        "agc" => num < 62,
                        "ahc" => num < 20,
                        _ => false,
                    };
                }
            }
            // Allow explicitly pre-2023 dated AtCoder contest URLs (e.g. ...2019, ...2021).
            rx_ac_year_old().is_match(&combined)
        }
        "leetcode" => false,
        // Non-LCB platforms (UVa, SPOJ, Luogu, Kattis, etc.): safe after recent-year & 13-gram checks.
        _ => true,
    }
}

// ── Emitted Candidate Record ────────────────────────────────────────────────

#[derive(Debug)]
struct CleanCandidate {
    lane: &'static str,
    text: String,
    text_id: String,
    doc_u128: u128,
    prob_keys: Vec<u128>,
    token_count: u64,
    language: &'static str,
    license: &'static str,
    source: &'static str,
    source_id: String,
    upstream_shard: String,
}

#[derive(Default, Serialize)]
struct SourceStats {
    raw_rows: u64,
    kept_rows: u64,
    kept_tokens: u64,
    by_lane_rows: BTreeMap<String, u64>,
    by_lane_tokens: BTreeMap<String, u64>,
    rejects: BTreeMap<String, u64>,
}

impl SourceStats {
    fn reject(&mut self, reason: &str) {
        *self.rejects.entry(reason.to_string()).or_default() += 1;
    }
    fn merge(&mut self, other: SourceStats) {
        self.raw_rows += other.raw_rows;
        self.kept_rows += other.kept_rows;
        self.kept_tokens += other.kept_tokens;
        for (k, v) in other.by_lane_rows {
            *self.by_lane_rows.entry(k).or_default() += v;
        }
        for (k, v) in other.by_lane_tokens {
            *self.by_lane_tokens.entry(k).or_default() += v;
        }
        for (k, v) in other.rejects {
            *self.rejects.entry(k).or_default() += v;
        }
    }
}

struct DedupCtx {
    s1: HashSet<u128>,
    s2: HashSet<u128>,
    old: HashSet<u128>,
    bank: HashSet<u128>,
    protected: HashSet<u128>,
    holdouts: MultiHoldout,
}

impl DedupCtx {
    fn check_keys(&self, keys: &[u128]) -> Option<&'static str> {
        for k in keys {
            if self.s1.contains(k) {
                return Some("dup_s1");
            }
            if self.s2.contains(k) {
                return Some("dup_s2");
            }
            if self.old.contains(k) {
                return Some("dup_old_cpt");
            }
            if self.bank.contains(k) {
                return Some("dup_ocr_bank");
            }
            if self.protected.contains(k) {
                return Some("dup_sft_rlvr");
            }
        }
        None
    }
}

/// Extract pure code interior if `s` is a single ```python ... ``` fenced block.
fn strip_single_python_fence(s: &str) -> Option<&str> {
    let t = s.trim();
    if !t.starts_with("```python\n") && !t.starts_with("```python\r\n") {
        return None;
    }
    if !t.ends_with("\n```") && !t.ends_with("\r\n```") {
        return None;
    }
    if t.matches("```").count() != 2 {
        return None;
    }
    let after_open = t.split_once('\n')?.1;
    let body = after_open.strip_suffix("```")?.trim_end();
    if body.is_empty() {
        None
    } else {
        Some(body)
    }
}

/// Check unsolicited ValueError/TypeError inside a standalone function+docstring snippet.
fn has_unsolicited_raise_in_fn(code: &str) -> bool {
    if !code.contains("raise ValueError") && !code.contains("raise TypeError") {
        return false;
    }
    let low = code.to_ascii_lowercase();
    for kw in [
        "except valueerror",
        "except typeerror",
        "raises(valueerror",
        "raises(typeerror",
        "raises:",
        "valueerror",
        "typeerror",
        "invalid",
        "error",
        "exception",
        "negative",
        "non-negative",
        "empty",
    ] {
        // Check if keyword appears in docstring (before body raises)
        if let Some(pos) = low.find(kw) {
            if let Some(rpos) = low.find("raise ") {
                if pos < rpos {
                    return false;
                }
            }
        }
    }
    true
}

// ── Per-Source Parallel Processors ──────────────────────────────────────────

fn process_hardtests(
    raw_dir: &Path,
    ctx: &DedupCtx,
) -> Result<(Vec<CleanCandidate>, SourceStats)> {
    let files = list_parquets(raw_dir)?;
    let results: Result<Vec<(Vec<CleanCandidate>, SourceStats)>> = files
        .par_iter()
        .map(|p| -> Result<_> {
            let fname = p.file_name().unwrap().to_string_lossy().to_string();
            let b = ParquetRecordBatchReaderBuilder::try_new(File::open(p)?)?;
            let reader = b.with_batch_size(512).build()?;
            let mut out = Vec::new();
            let mut st = SourceStats::default();
            for batch in reader {
                let batch = batch?;
                let c_pid = batch.column_by_name("pid").context("pid")?;
                let c_title = batch.column_by_name("question_title").context("question_title")?;
                let c_q = batch.column_by_name("question_content").context("question_content")?;
                let c_plat = batch.column_by_name("platform").context("platform")?;
                let c_date = batch.column_by_name("contest_date").context("contest_date")?;
                let c_url = batch.column_by_name("url").context("url")?;
                let c_sols = batch
                    .column_by_name("solutions")
                    .context("solutions")?
                    .as_any()
                    .downcast_ref::<ListArray>()
                    .context("solutions list")?;

                for i in 0..batch.num_rows() {
                    st.raw_rows += 1;
                    let pid = col_str(c_pid.as_ref(), i).unwrap_or("");
                    let title = col_str(c_title.as_ref(), i).unwrap_or("");
                    let q = col_str(c_q.as_ref(), i).unwrap_or("").trim();
                    let plat = col_str(c_plat.as_ref(), i).unwrap_or("");
                    let cdate = col_str(c_date.as_ref(), i).unwrap_or("");
                    let url = col_str(c_url.as_ref(), i).unwrap_or("");

                    if q.len() < 40 {
                        st.reject("empty_question");
                        continue;
                    }
                    if !hardtests_is_date_safe(plat, cdate, pid, url) {
                        st.reject("lcb_date_or_undated_guard");
                        continue;
                    }
                    let mut pkeys = prompt_keys(q);
                    if title.len() >= 20 {
                        pkeys.push(norm_hash(title));
                    }
                    if let Some(r) = ctx.check_keys(&pkeys) {
                        st.reject(r);
                        continue;
                    }
                    if ctx.holdouts.is_contaminated(q, Some(title), Some(pid)) {
                        st.reject("holdout_hit");
                        continue;
                    }
                    if c_sols.is_null(i) {
                        st.reject("no_solutions");
                        continue;
                    }
                    let sub = c_sols.value(i);
                    let sa = sub
                        .as_any()
                        .downcast_ref::<StructArray>()
                        .context("solutions struct")?;
                    let s_code = sa.column_by_name("code").context("sol.code")?;
                    let s_lang = sa.column_by_name("language").context("sol.language")?;
                    let s_rel = sa
                        .column_by_name("source_reliability")
                        .context("sol.source_reliability")?;

                    let mut py_cands: Vec<(u8, usize, &str)> = Vec::new();
                    let mut cpp_cands: Vec<(u8, usize, &str)> = Vec::new();
                    for j in 0..sa.len() {
                        let code = col_str(s_code.as_ref(), j).unwrap_or("").trim();
                        let lang = col_str(s_lang.as_ref(), j)
                            .unwrap_or("")
                            .to_ascii_lowercase();
                        let rel = col_str(s_rel.as_ref(), j)
                            .unwrap_or("")
                            .to_ascii_lowercase();
                        if code.len() < 20 || code.len() > 16_000 {
                            continue;
                        }
                        let prio = if rel == "high" { 0u8 } else { 1u8 };
                        if matches!(lang.as_str(), "python" | "python3" | "py" | "pypy" | "pypy3") {
                            if !code.contains("#include <") && !code.contains("public static void main") {
                                py_cands.push((prio, code.len(), code));
                            }
                        } else if matches!(lang.as_str(), "cpp" | "c++" | "cpp17" | "cpp20") {
                            cpp_cands.push((prio, code.len(), code));
                        }
                    }
                    py_cands.sort_by_key(|x| (x.0, x.1));
                    cpp_cands.sort_by_key(|x| (x.0, x.1));

                    let chosen = if let Some((_, _, code)) = py_cands.first() {
                        Some(("v3_hardtests_py", "py", "python", *code))
                    } else if let Some((_, _, code)) = cpp_cands.first() {
                        Some(("v3_hardtests_cpp", "cpp", "cpp", *code))
                    } else {
                        None
                    };
                    let Some((lane, lang_tag, fence, code)) = chosen else {
                        st.reject("no_valid_solution");
                        continue;
                    };

                    let raw_doc = format!("### Problem\n{q}\n\n### Solution\n```{fence}\n{code}\n```");
                    let text = normalize_headers(&raw_doc, false);
                    if let Some(r) = common_reject_reason(&text, true, false) {
                        st.reject(r);
                        continue;
                    }
                    if ctx.holdouts.is_contaminated(&text, Some(title), Some(pid)) {
                        st.reject("holdout_hit_full");
                        continue;
                    }
                    let tok = count_v3_tokens(&text)?;
                    let min_tok = if lane == "v3_oci_direct_fn" { 64 } else { 128 };
                    if !(min_tok..=4096).contains(&tok) {
                        st.reject("token_bounds");
                        continue;
                    }
                    let doc_u128 = fp128(text.trim().as_bytes());
                    if let Some(r) = ctx.check_keys(&[doc_u128]) {
                        st.reject(r);
                        continue;
                    }
                    out.push(CleanCandidate {
                        lane,
                        text_id: fp128_hex(&text),
                        doc_u128,
                        prob_keys: pkeys,
                        text,
                        token_count: tok,
                        language: lang_tag,
                        license: "mit",
                        source: "sigcp/hardtests_problems",
                        source_id: pid.to_string(),
                        upstream_shard: fname.clone(),
                    });
                }
            }
            Ok((out, st))
        })
        .collect();
    let mut all = Vec::new();
    let mut tot = SourceStats::default();
    for (c, s) in results? {
        all.extend(c);
        tot.merge(s);
    }
    Ok((all, tot))
}

fn process_synthetic2(
    raw_dir: &Path,
    ctx: &DedupCtx,
) -> Result<(Vec<CleanCandidate>, SourceStats)> {
    let files = list_parquets(raw_dir)?;
    let results: Result<Vec<(Vec<CleanCandidate>, SourceStats)>> = files
        .par_iter()
        .map(|p| -> Result<_> {
            let fname = p.file_name().unwrap().to_string_lossy().to_string();
            let b = ParquetRecordBatchReaderBuilder::try_new(File::open(p)?)?;
            let reader = b.with_batch_size(256).build()?;
            let mut out = Vec::new();
            let mut st = SourceStats::default();
            for batch in reader {
                let batch = batch?;
                let c_pid = batch.column_by_name("problem_id").context("problem_id")?;
                let c_task = batch.column_by_name("task_type").context("task_type")?;
                let c_rew = batch.column_by_name("reward").context("reward")?;
                let c_msgs = batch
                    .column_by_name("messages")
                    .context("messages")?
                    .as_any()
                    .downcast_ref::<ListArray>()
                    .context("messages list")?;

                for i in 0..batch.num_rows() {
                    st.raw_rows += 1;
                    let task = col_str(c_task.as_ref(), i).unwrap_or("");
                    if task != "prime_rl_code" {
                        st.reject("non_code_task");
                        continue;
                    }
                    let rew = col_f64(c_rew.as_ref(), i).unwrap_or(0.0);
                    if rew < 0.999999 {
                        st.reject("reward_lt_1");
                        continue;
                    }
                    let pid = col_str(c_pid.as_ref(), i).unwrap_or("");
                    if c_msgs.is_null(i) {
                        st.reject("no_messages");
                        continue;
                    }
                    let sub = c_msgs.value(i);
                    let sa = sub
                        .as_any()
                        .downcast_ref::<StructArray>()
                        .context("msg struct")?;
                    let m_role = sa.column_by_name("role").context("role")?;
                    let m_content = sa.column_by_name("content").context("content")?;

                    let mut user = "";
                    let mut assistant = "";
                    for j in 0..sa.len() {
                        match col_str(m_role.as_ref(), j).unwrap_or("") {
                            "user" if user.is_empty() => {
                                user = col_str(m_content.as_ref(), j).unwrap_or("").trim();
                            }
                            "assistant" if assistant.is_empty() => {
                                assistant = col_str(m_content.as_ref(), j).unwrap_or("").trim();
                            }
                            _ => {}
                        }
                    }
                    if user.len() < 40 || assistant.len() < 40 {
                        st.reject("empty_turn");
                        continue;
                    }
                    let mut pkeys = prompt_keys(user);
                    if !pid.is_empty() {
                        pkeys.push(fp128(format!("syn2\0{pid}").as_bytes()));
                    }
                    if let Some(r) = ctx.check_keys(&pkeys) {
                        st.reject(r);
                        continue;
                    }
                    if ctx.holdouts.is_contaminated(user, None, None) {
                        st.reject("holdout_hit");
                        continue;
                    }

                    // Parse `<think>...</think>` cleanly into (think, solution).
                    let (think, sol) = if let Some((pre, post)) = assistant.split_once("</think>") {
                        let th = pre.trim().strip_prefix("<think>").unwrap_or(pre).trim();
                        (th, post.trim())
                    } else {
                        ("", assistant)
                    };
                    if sol.contains("<think>")
                        || sol.contains("</think>")
                        || think.contains("<think>")
                        || think.contains("</think>")
                    {
                        st.reject("malformed_think_tags");
                        continue;
                    }
                    if !sol.contains("```python")
                        || sol.contains("#include <")
                        || sol.contains("public static void main")
                    {
                        st.reject("no_python_block");
                        continue;
                    }

                    // Try full 4K-16K first; otherwise fall back to concise 0-4K.
                    let mut emitted = false;
                    if !think.is_empty() && think.len() <= 160_000 {
                        let raw_full = format!(
                            "### Problem\n{user}\n\n### Analysis\n{think}\n\n### Solution\n{sol}"
                        );
                        let full = normalize_headers(&raw_full, false);
                        if common_reject_reason(&full, true, false).is_none()
                            && quality::check_cot_loop(&full, None).is_none()
                        {
                            let tok = count_v3_tokens(&full)?;
                            if (4097..=16384).contains(&tok)
                                && !ctx.holdouts.is_contaminated(&full, None, None)
                            {
                                let doc_u128 = fp128(full.trim().as_bytes());
                                if ctx.check_keys(&[doc_u128]).is_none() {
                                    out.push(CleanCandidate {
                                        lane: "v3_synthetic2_long",
                                        text_id: fp128_hex(&full),
                                        doc_u128,
                                        prob_keys: pkeys.clone(),
                                        text: full,
                                        token_count: tok,
                                        language: "py",
                                        license: "apache-2.0",
                                        source: "PrimeIntellect/SYNTHETIC-2-SFT-verified",
                                        source_id: pid.to_string(),
                                        upstream_shard: fname.clone(),
                                    });
                                    emitted = true;
                                }
                            }
                        }
                    }
                    if !emitted {
                        let raw_concise = format!("### Problem\n{user}\n\n### Solution\n{sol}");
                        let concise = normalize_headers(&raw_concise, false);
                        if let Some(r) = common_reject_reason(&concise, true, false) {
                            st.reject(r);
                            continue;
                        }
                        if ctx.holdouts.is_contaminated(&concise, None, None) {
                            st.reject("holdout_hit_full");
                            continue;
                        }
                        let tok = count_v3_tokens(&concise)?;
                        if !(128..=4096).contains(&tok) {
                            st.reject("token_bounds");
                            continue;
                        }
                        let doc_u128 = fp128(concise.trim().as_bytes());
                        if let Some(r) = ctx.check_keys(&[doc_u128]) {
                            st.reject(r);
                            continue;
                        }
                        out.push(CleanCandidate {
                            lane: "v3_synthetic2_concise",
                            text_id: fp128_hex(&concise),
                            doc_u128,
                            prob_keys: pkeys,
                            text: concise,
                            token_count: tok,
                            language: "py",
                            license: "apache-2.0",
                            source: "PrimeIntellect/SYNTHETIC-2-SFT-verified",
                            source_id: pid.to_string(),
                            upstream_shard: fname.clone(),
                        });
                    }
                }
            }
            Ok((out, st))
        })
        .collect();
    let mut all = Vec::new();
    let mut tot = SourceStats::default();
    for (c, s) in results? {
        all.extend(c);
        tot.merge(s);
    }
    Ok((all, tot))
}

fn process_infinibyte(
    jsonl_path: &Path,
    ctx: &DedupCtx,
) -> Result<(Vec<CleanCandidate>, SourceStats)> {
    let fname = jsonl_path
        .file_name()
        .unwrap()
        .to_string_lossy()
        .to_string();
    let f = File::open(jsonl_path).with_context(|| format!("open {:?}", jsonl_path))?;
    let reader = BufReader::with_capacity(8 * 1024 * 1024, f);
    let mut all = Vec::new();
    let mut tot = SourceStats::default();
    let mut batch: Vec<String> = Vec::with_capacity(4096);

    let process_batch = |lines: &[String]| -> Result<(Vec<CleanCandidate>, SourceStats)> {
        let res: Result<Vec<(Option<CleanCandidate>, Option<&'static str>)>> = lines
            .par_iter()
            .map(|line| -> Result<_> {
                let v: Value = match serde_json::from_str(line) {
                    Ok(x) => x,
                    Err(_) => return Ok((None, Some("json_err"))),
                };
                let uuid = v.get("uuid").and_then(|x| x.as_str()).unwrap_or("");
                let Some(msgs) = v.get("messages").and_then(|x| x.as_array()) else {
                    return Ok((None, Some("no_messages")));
                };
                let mut user = "";
                let mut asst = "";
                let mut reason = "";
                for m in msgs {
                    match m.get("role").and_then(|x| x.as_str()).unwrap_or("") {
                        "user" if user.is_empty() => {
                            user = m.get("content").and_then(|x| x.as_str()).unwrap_or("").trim();
                        }
                        "assistant" if asst.is_empty() => {
                            asst = m.get("content").and_then(|x| x.as_str()).unwrap_or("").trim();
                            reason = m
                                .get("reasoning_content")
                                .and_then(|x| x.as_str())
                                .unwrap_or("")
                                .trim();
                        }
                        _ => {}
                    }
                }
                if user.len() < 40 || asst.len() < 40 {
                    return Ok((None, Some("empty_turn")));
                }
                if !asst.contains("```python")
                    || asst.contains("#include <")
                    || asst.contains("public static void main")
                {
                    return Ok((None, Some("no_python_block")));
                }
                let pkeys = prompt_keys(user);
                if let Some(r) = ctx.check_keys(&pkeys) {
                    return Ok((None, Some(r)));
                }
                if ctx.holdouts.is_contaminated(user, None, None) {
                    return Ok((None, Some("holdout_hit")));
                }

                // Deterministic 42% route to long (4K-16K) if eligible, else concise (0-4K).
                let route_mod = (fp128(if uuid.is_empty() {
                    user.as_bytes()
                } else {
                    uuid.as_bytes()
                }) % 100) as u64;

                if route_mod < 42 && !reason.is_empty() && reason.len() <= 140_000 {
                    let raw_full = format!(
                        "### Problem\n{user}\n\n### Analysis\n{reason}\n\n### Solution\n{asst}"
                    );
                    let full = normalize_headers(&raw_full, false);
                    if common_reject_reason(&full, true, false).is_none()
                        && quality::check_cot_loop(&full, None).is_none()
                    {
                        let tok = count_v3_tokens(&full)?;
                        if (4097..=16384).contains(&tok)
                            && !ctx.holdouts.is_contaminated(&full, None, None)
                        {
                            let doc_u128 = fp128(full.trim().as_bytes());
                            if ctx.check_keys(&[doc_u128]).is_none() {
                                return Ok((
                                    Some(CleanCandidate {
                                        lane: "v3_infinibyte_long",
                                        text_id: fp128_hex(&full),
                                        doc_u128,
                                        prob_keys: pkeys,
                                        text: full,
                                        token_count: tok,
                                        language: "py",
                                        license: "cc-by-4.0",
                                        source: "nvidia/Nemotron-Competitive-Programming-v1",
                                        source_id: uuid.to_string(),
                                        upstream_shard: fname.clone(),
                                    }),
                                    None,
                                ));
                            }
                        }
                    }
                }

                let raw_concise = format!("### Problem\n{user}\n\n### Solution\n{asst}");
                let concise = normalize_headers(&raw_concise, false);
                if let Some(r) = common_reject_reason(&concise, true, false) {
                    return Ok((None, Some(r)));
                }
                if ctx.holdouts.is_contaminated(&concise, None, None) {
                    return Ok((None, Some("holdout_hit_full")));
                }
                let tok = count_v3_tokens(&concise)?;
                if !(128..=4096).contains(&tok) {
                    return Ok((None, Some("token_bounds")));
                }
                let doc_u128 = fp128(concise.trim().as_bytes());
                if let Some(r) = ctx.check_keys(&[doc_u128]) {
                    return Ok((None, Some(r)));
                }
                Ok((
                    Some(CleanCandidate {
                        lane: "v3_infinibyte_concise",
                        text_id: fp128_hex(&concise),
                        doc_u128,
                        prob_keys: pkeys,
                        text: concise,
                        token_count: tok,
                        language: "py",
                        license: "cc-by-4.0",
                        source: "nvidia/Nemotron-Competitive-Programming-v1",
                        source_id: uuid.to_string(),
                        upstream_shard: fname.clone(),
                    }),
                    None,
                ))
            })
            .collect();
        let mut cands = Vec::new();
        let mut st = SourceStats::default();
        for (c, r) in res? {
            st.raw_rows += 1;
            if let Some(cand) = c {
                cands.push(cand);
            } else if let Some(rej) = r {
                st.reject(rej);
            }
        }
        Ok((cands, st))
    };

    for line in reader.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        batch.push(line);
        if batch.len() >= 4096 {
            let (c, s) = process_batch(&batch)?;
            all.extend(c);
            tot.merge(s);
            batch.clear();
        }
    }
    if !batch.is_empty() {
        let (c, s) = process_batch(&batch)?;
        all.extend(c);
        tot.merge(s);
    }
    Ok((all, tot))
}

fn process_codeio(
    jsonl_path: &Path,
    ctx: &DedupCtx,
) -> Result<(Vec<CleanCandidate>, SourceStats)> {
    let fname = jsonl_path
        .file_name()
        .unwrap()
        .to_string_lossy()
        .to_string();
    let f = File::open(jsonl_path).with_context(|| format!("open {:?}", jsonl_path))?;
    let reader = BufReader::with_capacity(8 * 1024 * 1024, f);
    let mut all = Vec::new();
    let mut tot = SourceStats::default();
    let mut batch: Vec<(usize, String)> = Vec::with_capacity(4096);

    let is_pass_fb = |fb: &str| -> bool {
        let t = fb.trim();
        !t.contains("[Mismatch]")
            && (t == "Feasible input!"
                || t == "Correct output!"
                || t.starts_with("Feasible input!")
                || t.starts_with("Correct output!"))
    };

    let process_batch = |lines: &[(usize, String)]| -> Result<(Vec<CleanCandidate>, SourceStats)> {
        let res: Result<Vec<(Option<CleanCandidate>, Option<&'static str>)>> = lines
            .par_iter()
            .map(|(lno, line)| -> Result<_> {
                let v: Value = match serde_json::from_str(line) {
                    Ok(x) => x,
                    Err(_) => return Ok((None, Some("json_err"))),
                };
                let prompt = v.get("prompt").and_then(|x| x.as_str()).unwrap_or("").trim();
                let t1 = v.get("turn_1").and_then(|x| x.as_str()).unwrap_or("").trim();
                let fb1 = v.get("feedback_1").and_then(|x| x.as_str()).unwrap_or("").trim();
                let t2 = v.get("turn_2").and_then(|x| x.as_str()).unwrap_or("").trim();
                let fb2 = v.get("feedback_2").and_then(|x| x.as_str()).unwrap_or("").trim();
                if prompt.len() < 40 || t1.len() < 30 {
                    return Ok((None, Some("empty_turn")));
                }
                let t1_ok = is_pass_fb(fb1);
                let t2_ok = !t1_ok && is_pass_fb(fb2) && t2.len() >= 30;
                if !t1_ok && !t2_ok {
                    return Ok((None, Some("verification_failed")));
                }
                let pkeys = prompt_keys(prompt);
                if let Some(r) = ctx.check_keys(&pkeys) {
                    return Ok((None, Some(r)));
                }
                if ctx.holdouts.is_contaminated(prompt, None, None) {
                    return Ok((None, Some("holdout_hit")));
                }
                let (lane, raw_doc) = if t1_ok {
                    (
                        "v3_codeio_exec",
                        format!("### Problem\n{prompt}\n\n### Execution Trace\n{t1}"),
                    )
                } else {
                    (
                        "v3_codeio_selfcorr",
                        format!(
                            "### Problem\n{prompt}\n\n### Initial Attempt\n{t1}\n\n### Verification Feedback\n{fb1}\n\n### Corrected Execution Trace\n{t2}"
                        ),
                    )
                };
                let text = normalize_headers(&raw_doc, false);
                if let Some(r) = common_reject_reason(&text, true, false) {
                    return Ok((None, Some(r)));
                }
                if ctx.holdouts.is_contaminated(&text, None, None) {
                    return Ok((None, Some("holdout_hit_full")));
                }
                let tok = count_v3_tokens(&text)?;
                if !(128..=4096).contains(&tok) {
                    return Ok((None, Some("token_bounds")));
                }
                let doc_u128 = fp128(text.trim().as_bytes());
                if let Some(r) = ctx.check_keys(&[doc_u128]) {
                    return Ok((None, Some(r)));
                }
                Ok((
                    Some(CleanCandidate {
                        lane,
                        text_id: fp128_hex(&text),
                        doc_u128,
                        prob_keys: pkeys,
                        text,
                        token_count: tok,
                        language: "py",
                        license: "apache-2.0",
                        source: "hkust-nlp/CodeIO-PyEdu-Reasoning",
                        source_id: format!("pyedur:{lno}"),
                        upstream_shard: fname.clone(),
                    }),
                    None,
                ))
            })
            .collect();
        let mut cands = Vec::new();
        let mut st = SourceStats::default();
        for (c, r) in res? {
            st.raw_rows += 1;
            if let Some(cand) = c {
                cands.push(cand);
            } else if let Some(rej) = r {
                st.reject(rej);
            }
        }
        Ok((cands, st))
    };

    for (lno, line) in reader.lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        batch.push((lno, line));
        if batch.len() >= 4096 {
            let (c, s) = process_batch(&batch)?;
            all.extend(c);
            tot.merge(s);
            batch.clear();
        }
    }
    if !batch.is_empty() {
        let (c, s) = process_batch(&batch)?;
        all.extend(c);
        tot.merge(s);
    }
    Ok((all, tot))
}

fn strip_acecode_answer_prefix(s: &str) -> &str {
    let t = s.trim();
    for pref in [
        "Below is a Python script with a self-contained function that solves the problem and passes corresponding tests:",
        "Here is a Python script with a self-contained function that solves the problem:",
    ] {
        if let Some(rest) = t.strip_prefix(pref) {
            return rest.trim();
        }
    }
    t
}

fn process_acecode_pair(
    raw_dir: &Path,
    ctx: &DedupCtx,
) -> Result<(Vec<CleanCandidate>, SourceStats)> {
    let files = list_parquets(raw_dir)?;
    let seen_local: Mutex<HashSet<u128>> = Mutex::new(HashSet::with_capacity(32_000));
    let results: Result<Vec<(Vec<CleanCandidate>, SourceStats)>> = files
        .par_iter()
        .map(|p| -> Result<_> {
            let fname = p.file_name().unwrap().to_string_lossy().to_string();
            let b = ParquetRecordBatchReaderBuilder::try_new(File::open(p)?)?;
            let reader = b.with_batch_size(1024).build()?;
            let mut out = Vec::new();
            let mut st = SourceStats::default();
            for batch in reader {
                let batch = batch?;
                let c_inst = batch.column_by_name("instruction").context("instruction")?;
                let c_chosen = batch.column_by_name("chosen").context("chosen")?;
                let c_rej = batch.column_by_name("rejected").context("rejected")?;
                let c_id = batch.column_by_name("id").context("id")?;

                for i in 0..batch.num_rows() {
                    st.raw_rows += 1;
                    let inst_raw = col_str(c_inst.as_ref(), i).unwrap_or("").trim();
                    let chosen_raw = col_str(c_chosen.as_ref(), i).unwrap_or("").trim();
                    let rej_raw = col_str(c_rej.as_ref(), i).unwrap_or("").trim();
                    let id = col_id_string(c_id.as_ref(), i);

                    if inst_raw.len() < 40 || chosen_raw.len() < 30 || rej_raw.len() < 30 {
                        st.reject("empty_field");
                        continue;
                    }
                    let chosen = strip_acecode_answer_prefix(chosen_raw);
                    let rejected = strip_acecode_answer_prefix(rej_raw);
                    if chosen == rejected || !chosen.contains("def ") || !rejected.contains("def ") {
                        st.reject("identical_or_no_def");
                        continue;
                    }
                    let pkeys = prompt_keys(inst_raw);
                    {
                        let mut g = seen_local.lock().unwrap();
                        if pkeys.iter().any(|k| g.contains(k)) {
                            st.reject("dup_within_or_cross_verified");
                            continue;
                        }
                        for k in &pkeys {
                            g.insert(*k);
                        }
                    }
                    if let Some(r) = ctx.check_keys(&pkeys) {
                        st.reject(r);
                        continue;
                    }
                    if ctx.holdouts.is_contaminated(inst_raw, None, None) {
                        st.reject("holdout_hit");
                        continue;
                    }
                    let inst_clean = strip_prompt_wrappers(inst_raw);
                    if inst_clean.len() < 30 {
                        st.reject("empty_clean_inst");
                        continue;
                    }
                    let raw_doc = format!(
                        "### Problem\n{inst_clean}\n\n### Buggy Attempt\n{rejected}\n\n### Fixed Solution\n{chosen}"
                    );
                    let text = normalize_headers(&raw_doc, false);
                    if let Some(r) = common_reject_reason(&text, true, false) {
                        st.reject(r);
                        continue;
                    }
                    if ctx.holdouts.is_contaminated(&text, None, None) {
                        st.reject("holdout_hit_full");
                        continue;
                    }
                    let tok = count_v3_tokens(&text)?;
                    if !(128..=4096).contains(&tok) {
                        st.reject("token_bounds");
                        continue;
                    }
                    let doc_u128 = fp128(text.trim().as_bytes());
                    if let Some(r) = ctx.check_keys(&[doc_u128]) {
                        st.reject(r);
                        continue;
                    }
                    out.push(CleanCandidate {
                        lane: "v3_acecode_repair",
                        text_id: fp128_hex(&text),
                        doc_u128,
                        prob_keys: pkeys,
                        text,
                        token_count: tok,
                        language: "py",
                        license: "apache-2.0",
                        source: "TIGER-Lab/AceCodePair-300K",
                        source_id: id,
                        upstream_shard: fname.clone(),
                    });
                }
            }
            Ok((out, st))
        })
        .collect();
    let mut all = Vec::new();
    let mut tot = SourceStats::default();
    for (c, s) in results? {
        all.extend(c);
        tot.merge(s);
    }
    Ok((all, tot))
}

fn process_opencodeinstruct(
    raw_dir: &Path,
    ctx: &DedupCtx,
) -> Result<(Vec<CleanCandidate>, SourceStats)> {
    let files = list_parquets(raw_dir)?;
    let seen_local: Mutex<HashSet<u128>> = Mutex::new(HashSet::with_capacity(1_100_000));
    let results: Result<Vec<(Vec<CleanCandidate>, SourceStats)>> = files
        .par_iter()
        .map(|p| -> Result<_> {
            let fname = p.file_name().unwrap().to_string_lossy().to_string();
            let b = ParquetRecordBatchReaderBuilder::try_new(File::open(p)?)?;
            let reader = b.with_batch_size(1024).build()?;
            let mut out = Vec::new();
            let mut st = SourceStats::default();
            for batch in reader {
                let batch = batch?;
                let c_id = batch.column_by_name("id").context("id")?;
                let c_in = batch.column_by_name("input").context("input")?;
                let c_out = batch.column_by_name("output").context("output")?;
                let c_dom = batch.column_by_name("domain").context("domain")?;
                let c_score = batch
                    .column_by_name("average_test_score")
                    .context("average_test_score")?;

                for i in 0..batch.num_rows() {
                    st.raw_rows += 1;
                    let score = col_f64(c_score.as_ref(), i).unwrap_or(0.0);
                    if score < 0.999999 {
                        st.reject("score_lt_1");
                        continue;
                    }
                    let id = col_id_string(c_id.as_ref(), i);
                    let inp = col_str(c_in.as_ref(), i).unwrap_or("").trim();
                    let outp = col_str(c_out.as_ref(), i).unwrap_or("").trim();
                    let dom = col_str(c_dom.as_ref(), i).unwrap_or("generic").trim();

                    if inp.len() < 30 || outp.len() < 30 {
                        st.reject("empty_field");
                        continue;
                    }
                    let pkeys = prompt_keys(inp);
                    {
                        let mut g = seen_local.lock().unwrap();
                        if pkeys.iter().any(|k| g.contains(k)) {
                            st.reject("dup_within_or_cross_verified");
                            continue;
                        }
                        for k in &pkeys {
                            g.insert(*k);
                        }
                    }
                    if let Some(r) = ctx.check_keys(&pkeys) {
                        st.reject(r);
                        continue;
                    }
                    if ctx.holdouts.is_contaminated(inp, None, None) {
                        st.reject("holdout_hit");
                        continue;
                    }

                    let h = (fp128(if id.is_empty() {
                        inp.as_bytes()
                    } else {
                        id.as_bytes()
                    }) % 100) as u64;
                    let pure_code = strip_single_python_fence(outp)
                        .filter(|c| c.contains("def ") && c.contains("\"\"\""));
                    let want_direct = pure_code.is_some()
                        && ((dom == "generic" && h < 58) || (dom == "algorithmic" && h < 30));

                    let (lane, text) = if want_direct {
                        let code = pure_code.unwrap();
                        if has_unsolicited_raise_in_fn(code) {
                            // Fall back to Problem+Solution format when spec explains error behavior
                            let ps = normalize_headers(
                                &format!("### Problem\n{inp}\n\n### Solution\n{outp}"),
                                false,
                            );
                            let ln = if dom == "algorithmic" {
                                "v3_oci_algo_ps"
                            } else {
                                "v3_oci_gen_ps"
                            };
                            (ln, ps)
                        } else {
                            let mut body = normalize_headers(code, true);
                            // 25% single-quote docstring diversity (AST-equivalent, matches Stage 2 sanitize.rs)
                            if (h % 4) == 0 {
                                let (sq, n_conv) = sanitize::convert_docstrings_to_single_quotes(&body);
                                if n_conv > 0 {
                                    body = sq;
                                }
                            }
                            ("v3_oci_direct_fn", body)
                        }
                    } else if dom == "algorithmic" {
                        (
                            "v3_oci_algo_ps",
                            normalize_headers(
                                &format!("### Problem\n{inp}\n\n### Solution\n{outp}"),
                                false,
                            ),
                        )
                    } else {
                        (
                            "v3_oci_gen_ps",
                            normalize_headers(
                                &format!("### Problem\n{inp}\n\n### Solution\n{outp}"),
                                false,
                            ),
                        )
                    };

                    if let Some(r) = common_reject_reason(&text, true, false) {
                        st.reject(r);
                        continue;
                    }
                    if ctx.holdouts.is_contaminated(&text, None, None) {
                        st.reject("holdout_hit_full");
                        continue;
                    }
                    let tok = count_v3_tokens(&text)?;
                    let min_tok = if lane == "v3_oci_direct_fn" { 64 } else { 128 };
                    if !(min_tok..=4096).contains(&tok) {
                        st.reject("token_bounds");
                        continue;
                    }
                    let doc_u128 = fp128(text.trim().as_bytes());
                    if let Some(r) = ctx.check_keys(&[doc_u128]) {
                        st.reject(r);
                        continue;
                    }
                    out.push(CleanCandidate {
                        lane,
                        text_id: fp128_hex(&text),
                        doc_u128,
                        prob_keys: pkeys,
                        text,
                        token_count: tok,
                        language: "py",
                        license: "cc-by-4.0",
                        source: "nvidia/OpenCodeInstruct",
                        source_id: id,
                        upstream_shard: fname.clone(),
                    });
                }
            }
            Ok((out, st))
        })
        .collect();
    let mut all = Vec::new();
    let mut tot = SourceStats::default();
    for (c, s) in results? {
        all.extend(c);
        tot.merge(s);
    }
    Ok((all, tot))
}

// ── CLI ─────────────────────────────────────────────────────────────────────

#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    CleanVerified {
        #[arg(long)]
        root: PathBuf,
        #[arg(long)]
        work_dir: PathBuf,
        #[arg(long)]
        raw_root: PathBuf,
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long)]
        tokenizer: PathBuf,
        #[arg(long)]
        holdouts: Vec<PathBuf>,
    },
    FilterExisting {
        #[arg(long)]
        root: PathBuf,
        #[arg(long)]
        work_dir: PathBuf,
        #[arg(long)]
        holdouts: Vec<PathBuf>,
        #[arg(long)]
        out_json: PathBuf,
    },
    AuditJsonl {
        #[arg(long)]
        input_jsonl: PathBuf,
        #[arg(long)]
        holdouts: Vec<PathBuf>,
        #[arg(long)]
        out_json: PathBuf,
    },
    CheckSelection {
        #[arg(long)]
        root: PathBuf,
        #[arg(long)]
        work_dir: PathBuf,
        #[arg(long)]
        selection_tsv: PathBuf,
        #[arg(long)]
        holdouts: Vec<PathBuf>,
        #[arg(long)]
        out_json: PathBuf,
    },
}

fn cmd_clean_verified(
    root: &Path,
    work_dir: &Path,
    raw_root: &Path,
    out_dir: &Path,
    tokenizer: &Path,
    holdout_paths: &[PathBuf],
) -> Result<()> {
    let t0 = Instant::now();
    init_tok(tokenizer)?;
    fs::create_dir_all(out_dir)?;

    let pool_val: Value = serde_json::from_reader(File::open(work_dir.join("pool.json"))?)?;
    let protected_paths: Vec<PathBuf> = pool_val["protected"]
        .as_array()
        .context("pool.protected")?
        .iter()
        .map(|v| PathBuf::from(v.as_str().unwrap()))
        .collect();
    let bank_path = PathBuf::from(pool_val["question_bank"].as_str().context("question_bank")?);

    eprintln!("Loading dedup indices (s1, decay, old, bank, protected, holdouts)...");
    let s1 = read_idx_u128(&work_dir.join("s1.idx"))?;
    let s2 = read_idx_u128(&work_dir.join("decay.idx"))?;
    let old = read_idx_u128(&work_dir.join("old.idx"))?;
    let bank = load_protected_prompts(&[bank_path], root)?;
    let protected = load_protected_prompts(&protected_paths, root)?;
    let holdouts = MultiHoldout::load(holdout_paths)?;
    eprintln!(
        "Loaded keys in {:.1}s: s1={} s2={} old={} bank={} protected={} holdout_ids={}",
        t0.elapsed().as_secs_f32(),
        s1.len(),
        s2.len(),
        old.len(),
        bank.len(),
        protected.len(),
        holdouts.ids.len()
    );

    let ctx = DedupCtx {
        s1,
        s2,
        old,
        bank,
        protected,
        holdouts,
    };

    // Process all 6 verified sources in priority order for global cross-source problem dedup.
    let mut seen_global: HashSet<u128> = HashSet::with_capacity(2_500_000);
    let mut lane_writers: BTreeMap<String, (PathBuf, zstd::stream::write::Encoder<'static, BufWriter<File>>, u64, u64)> = BTreeMap::new();
    let mut cap_rows: Vec<(String, u64, u64, String, String)> = Vec::new();
    let mut report_sources: BTreeMap<String, SourceStats> = BTreeMap::new();

    let sources: Vec<(&str, (Vec<CleanCandidate>, SourceStats))> = vec![
        {
            let ts = Instant::now();
            eprintln!("[1/6] Processing HardTests...");
            let r = process_hardtests(&raw_root.join("hardtests/raw"), &ctx)?;
            eprintln!("  HardTests done in {:.1}s: {} cands", ts.elapsed().as_secs_f32(), r.0.len());
            ("hardtests", r)
        },
        {
            let ts = Instant::now();
            eprintln!("[2/6] Processing SYNTHETIC-2-SFT-verified...");
            let r = process_synthetic2(&raw_root.join("synthetic2_verified/raw"), &ctx)?;
            eprintln!("  SYNTHETIC-2 done in {:.1}s: {} cands", ts.elapsed().as_secs_f32(), r.0.len());
            ("synthetic2", r)
        },
        {
            let ts = Instant::now();
            eprintln!("[3/6] Processing InfiniByte (5 GiB)...");
            let r = process_infinibyte(&raw_root.join("infinibyte/raw/infinibyte_part00_5gib.jsonl"), &ctx)?;
            eprintln!("  InfiniByte done in {:.1}s: {} cands", ts.elapsed().as_secs_f32(), r.0.len());
            ("infinibyte", r)
        },
        {
            let ts = Instant::now();
            eprintln!("[4/6] Processing CodeIO (3 GiB)...");
            let r = process_codeio(&raw_root.join("codeio/raw/pyedur_3gib.jsonl"), &ctx)?;
            eprintln!("  CodeIO done in {:.1}s: {} cands", ts.elapsed().as_secs_f32(), r.0.len());
            ("codeio", r)
        },
        {
            let ts = Instant::now();
            eprintln!("[5/6] Processing AceCodePair-300K...");
            let r = process_acecode_pair(&raw_root.join("acecode_pair/raw"), &ctx)?;
            eprintln!("  AceCodePair done in {:.1}s: {} cands", ts.elapsed().as_secs_f32(), r.0.len());
            ("acecode_pair", r)
        },
        {
            let ts = Instant::now();
            eprintln!("[6/6] Processing OpenCodeInstruct (30 shards)...");
            let r = process_opencodeinstruct(&raw_root.join("opencodeinstruct/raw"), &ctx)?;
            eprintln!("  OpenCodeInstruct done in {:.1}s: {} cands", ts.elapsed().as_secs_f32(), r.0.len());
            ("opencodeinstruct", r)
        },
    ];

    // Write deduplicated records into per-lane `.jsonl.zst` shards.
    for (src_name, (cands, mut st)) in sources {
        for c in cands {
            if seen_global.contains(&c.doc_u128) || c.prob_keys.iter().any(|k| seen_global.contains(k)) {
                st.reject("dup_within_or_cross_verified");
                continue;
            }
            seen_global.insert(c.doc_u128);
            for k in &c.prob_keys {
                seen_global.insert(*k);
            }
            let lane_key = c.lane.to_string();
            if !lane_writers.contains_key(&lane_key) {
                let p = out_dir.join(format!("{lane_key}.jsonl.zst"));
                let bw = BufWriter::with_capacity(2 << 20, File::create(&p)?);
                let enc = zstd::stream::write::Encoder::new(bw, 1)?;
                lane_writers.insert(lane_key.clone(), (p, enc, 0, 0));
            }
            let (_, enc, line_idx, lane_tok) = lane_writers.get_mut(&lane_key).unwrap();
            let rec = json!({
                "text": c.text,
                "text_id": c.text_id,
                "token_count": c.token_count,
                "stage": "cpt_v3_verified",
                "domain": c.lane,
                "component_id": c.lane,
                "language": c.language,
                "license": c.license,
                "source": c.source,
                "source_revision": "main",
                "source_id": c.source_id,
                "upstream_shard": c.upstream_shard,
                "upstream_component": c.lane,
                "upstream_domain": c.lane,
                "upstream_stage": "cpt_v3_verified",
            });
            serde_json::to_writer(&mut *enc, &rec)?;
            enc.write_all(b"\n")?;

            let prob_hex = format!("{:032x}", c.prob_keys.first().copied().unwrap_or(c.doc_u128));
            cap_rows.push((lane_key.clone(), *line_idx, c.token_count, prob_hex, c.text_id));
            *line_idx += 1;
            *lane_tok += c.token_count;

            st.kept_rows += 1;
            st.kept_tokens += c.token_count;
            *st.by_lane_rows.entry(lane_key.clone()).or_default() += 1;
            *st.by_lane_tokens.entry(lane_key).or_default() += c.token_count;
        }
        report_sources.insert(src_name.to_string(), st);
    }

    let mut lane_summary = BTreeMap::new();
    for (lane, (path, enc, rows, tokens)) in lane_writers {
        enc.finish()?.flush()?;
        lane_summary.insert(
            lane,
            json!({
                "path": path.display().to_string(),
                "rows": rows,
                "tokens": tokens,
                "M_tokens": (tokens as f64) / 1e6,
            }),
        );
    }

    // Write verified_capacity.tsv
    let mut cap_w = BufWriter::with_capacity(2 << 20, File::create(out_dir.join("verified_capacity.tsv"))?);
    writeln!(cap_w, "lane\tline\ttokens\tproblem\ttext_id")?;
    for (lane, line, tok, prob, tid) in &cap_rows {
        writeln!(cap_w, "{lane}\t{line}\t{tok}\t{prob}\t{tid}")?;
    }
    cap_w.flush()?;

    let total_rows: u64 = report_sources.values().map(|s| s.kept_rows).sum();
    let total_tokens: u64 = report_sources.values().map(|s| s.kept_tokens).sum();
    let report = json!({
        "elapsed_secs": t0.elapsed().as_secs_f64(),
        "total_kept_rows": total_rows,
        "total_kept_tokens": total_tokens,
        "lanes": lane_summary,
        "sources": report_sources,
        "protected_keys": ctx.protected.len(),
        "bank_keys": ctx.bank.len(),
        "s1_keys": ctx.s1.len(),
        "s2_keys": ctx.s2.len(),
    });
    serde_json::to_writer_pretty(File::create(out_dir.join("clean_report.json"))?, &report)?;
    eprintln!(
        "\nCLEAN VERIFIED COMPLETE in {:.1}s: {} rows, {:.2}M tokens across {} lanes",
        t0.elapsed().as_secs_f32(),
        total_rows,
        total_tokens as f64 / 1e6,
        lane_summary.len()
    );
    for (ln, v) in &lane_summary {
        eprintln!(
            "  {:24}: {:>8} rows | {:>7.2}M tok",
            ln,
            v["rows"].as_u64().unwrap(),
            v["M_tokens"].as_f64().unwrap()
        );
    }
    Ok(())
}

fn cmd_filter_existing(
    root: &Path,
    work_dir: &Path,
    holdout_paths: &[PathBuf],
    out_json: &Path,
) -> Result<()> {
    let t0 = Instant::now();
    let holdouts = MultiHoldout::load(holdout_paths)?;
    let pool_val: Value = serde_json::from_reader(File::open(work_dir.join("pool.json"))?)?;
    let paths: Vec<String> = pool_val["paths"]
        .as_array()
        .context("paths")?
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();

    // Group target candidate lines by shard file index.
    let mut by_file: HashMap<usize, Vec<(usize, String, String)>> = HashMap::new();
    let mut scanned_cap = 0u64;
    let f = File::open(work_dir.join("capacity.tsv"))?;
    let mut lines = BufReader::with_capacity(4 << 20, f).lines();
    let _hdr = lines.next().context("empty capacity.tsv")??;
    for raw in lines {
        let raw = raw?;
        let cols: Vec<&str> = raw.split('\t').collect();
        if cols.len() < 9 {
            continue;
        }
        // file line tokens lane old reserved bank problem text_id keyed parent
        let old = cols[4] == "1";
        let reserved = cols[5] == "1";
        let bank = cols[6] == "1";
        if old || reserved || bank {
            continue;
        }
        let file: usize = cols[0].parse()?;
        let sh = &paths[file];
        if sh.contains("l2__py") || sh.contains("long_non_cot_16k") {
            continue;
        }
        let tok: u64 = cols[2].parse()?;
        let mut lane = cols[3];
        if lane == "english" && tok > 4096 {
            lane = "english_long";
        } else if lane == "chinese" && tok > 4096 {
            lane = "chinese_long";
        }
        let is_long = lane.ends_with("_long");
        if (!is_long && !(256..=4096).contains(&tok)) || (is_long && !(4097..=16384).contains(&tok)) {
            continue;
        }
        // Only need to inspect lanes we actually use in CPT v3!
        let keep_lane = matches!(
            lane,
            "python_long"
                | "python_algo"
                | "python_function"
                | "python_test"
                | "math_long"
                | "math_discrete"
                | "math_exercise"
                | "math_numina"
                | "english"
                | "english_long"
                | "wikipedia"
                | "cosmopedia"
                | "chinese"
                | "chinese_long"
        );
        if !keep_lane {
            continue;
        }
        if lane == "math_discrete" && !sh.contains("ultradata") && !sh.contains("numina") {
            continue;
        }
        if lane == "math_long" && !sh.contains("ultradata") && !sh.contains("finemath4") {
            continue;
        }
        // Skip scanning non-L3 short math/prose except for python_* and math_long (we audit final selection for all lanes anyway;
        // scanning python_* + math_long + english_long + chinese_long catches all CoT leaks and holdouts up-front!).
        let need_deep_scan = matches!(
            lane,
            "python_long"
                | "python_algo"
                | "python_function"
                | "python_test"
                | "math_long"
                | "english_long"
                | "chinese_long"
        );
        if !need_deep_scan {
            continue;
        }
        scanned_cap += 1;
        by_file
            .entry(file)
            .or_default()
            .push((cols[1].parse()?, lane.to_string(), cols[8].to_string()));
    }
    eprintln!(
        "Queued {} eligible existing rows across {} shards for parallel Rust deep-filter...",
        scanned_cap,
        by_file.len()
    );

    let tasks: Vec<(usize, Vec<(usize, String, String)>)> = by_file
        .into_iter()
        .map(|(fidx, mut v)| {
            v.sort_by_key(|x| x.0);
            (fidx, v)
        })
        .collect();

    let results: Result<Vec<(Vec<(String, String, String)>, BTreeMap<String, u64>)>> = tasks
        .par_iter()
        .map(|(fidx, picks)| -> Result<_> {
            let p = root.join(&paths[*fidx]);
            let rd = BufReader::with_capacity(
                1 << 20,
                zstd::stream::read::Decoder::new(File::open(&p)?)?,
            );
            let mut it = picks.iter().peekable();
            let mut bad = Vec::new();
            let mut counts: BTreeMap<String, u64> = BTreeMap::new();
            for (lno, raw) in rd.lines().enumerate() {
                let raw = raw?;
                let Some((want_ln, lane, tid)) = it.peek() else {
                    break;
                };
                if lno != *want_ln {
                    continue;
                }
                let rec: Value = serde_json::from_str(&raw)?;
                let text = rec["text"].as_str().unwrap_or("");
                let is_py = lane.starts_with("python_");
                let check_leak = is_py || (lane == "math_long" && paths[*fidx].contains("ultradata"));
                let mut reason: Option<&str> = None;
                if let Some(r) = common_reject_reason(text, is_py, check_leak) {
                    reason = Some(r);
                } else if lane == "python_long" && has_unbalanced_triple_quotes(text) {
                    reason = Some("unbalanced_triple_quotes");
                } else if holdouts.is_contaminated(text, None, None) {
                    reason = Some("holdout_v3_or_sft");
                }
                if let Some(r) = reason {
                    let key = format!("{lane}:{r}");
                    *counts.entry(key.clone()).or_default() += 1;
                    bad.push((tid.clone(), lane.clone(), r.to_string()));
                }
                it.next();
            }
            Ok((bad, counts))
        })
        .collect();

    let mut excl_ids: Vec<String> = Vec::new();
    let mut by_reason: BTreeMap<String, u64> = BTreeMap::new();
    for (bad, counts) in results? {
        for (tid, _, _) in bad {
            excl_ids.push(tid);
        }
        for (k, v) in counts {
            *by_reason.entry(k).or_default() += v;
        }
    }
    excl_ids.sort();
    excl_ids.dedup();

    let report = json!({
        "elapsed_secs": t0.elapsed().as_secs_f64(),
        "scanned_rows": scanned_cap,
        "excluded_count": excl_ids.len(),
        "excluded_by_lane_reason": by_reason,
        "exclude_text_ids": excl_ids,
    });
    if let Some(parent) = out_json.parent() {
        fs::create_dir_all(parent)?;
    }
    serde_json::to_writer_pretty(File::create(out_json)?, &report)?;
    eprintln!(
        "FILTER EXISTING COMPLETE in {:.1}s: scanned={} excluded={}",
        t0.elapsed().as_secs_f32(),
        scanned_cap,
        excl_ids.len()
    );
    for (k, v) in &by_reason {
        eprintln!("  {:42}: {}", k, v);
    }
    Ok(())
}

fn cmd_audit_jsonl(
    input_jsonl: &Path,
    holdout_paths: &[PathBuf],
    out_json: &Path,
) -> Result<()> {
    let t0 = Instant::now();
    let holdouts = MultiHoldout::load(holdout_paths)?;
    let f = File::open(input_jsonl).with_context(|| format!("open {:?}", input_jsonl))?;
    let reader = BufReader::with_capacity(8 << 20, f);

    let mut total_rows = 0u64;
    let mut total_tokens = 0u64;
    let mut holdout_hits = 0u64;
    let mut h4_prose_hits = 0u64;
    let mut h4_py_hits = 0u64;
    let mut identity_hits = 0u64;
    let mut scaffold_hits = 0u64;
    let mut cot_leak_l3_hits = 0u64;
    let mut l2_hits = 0u64;
    let mut long_non_cot_hits = 0u64;
    let mut sample_issues: Vec<Value> = Vec::new();
    let mut lane_rows: BTreeMap<String, u64> = BTreeMap::new();
    let mut lane_tokens: BTreeMap<String, u64> = BTreeMap::new();
    let mut len_buckets: BTreeMap<String, u64> = BTreeMap::new();

    let mut batch: Vec<String> = Vec::with_capacity(4096);
    let mut flush = |buf: &mut Vec<String>| -> Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        let issues_mu = Mutex::new(Vec::<Value>::new());
        let rows_out: Result<Vec<_>> = buf
            .par_iter()
            .map(|line| -> Result<_> {
                let rec: Value = serde_json::from_str(line)?;
                let text = rec["text"].as_str().unwrap_or("");
                let lane = rec["component_id"].as_str().unwrap_or("");
                let up_comp = rec["upstream_component"].as_str().unwrap_or("");
                let up_sh = rec["upstream_shard"].as_str().unwrap_or("");
                let tok = rec["token_count"].as_u64().unwrap_or(0);
                let tid = rec["text_id"].as_str().unwrap_or("");

                let is_pure_py = lane.starts_with("python_") || lane == "v3_oci_direct_fn";
                let h_hit = holdouts.is_contaminated(text, None, None);
                let h4_p = !is_pure_py && rx_h4_h6_prose().is_match(text);
                let h4_c = is_pure_py && rx_h4_py().is_match(text);
                let id_hit = rx_foreign_identity().is_match(text)
                    || quality::check_text_quality(text, is_pure_py) == Some("foreign_identity_claim");
                let sc_hit = rx_scaffold_or_bad_code().is_match(text);
                let leak_hit = (lane.starts_with("python_") || (lane == "math_long" && up_sh.contains("ultradata")))
                    && rx_teacher_cot_leak().is_match(text);
                let l2 = lane.starts_with("source_")
                    || lane == "python_source"
                    || up_comp.contains(":l2:")
                    || up_sh.contains("l2__py");
                let lnc = up_comp.contains("long_non_cot") || up_sh.contains("long_non_cot");

                if h_hit || h4_p || h4_c || id_hit || sc_hit || leak_hit || l2 || lnc {
                    let mut g = issues_mu.lock().unwrap();
                    if g.len() < 20 {
                        g.push(json!({
                            "text_id": tid, "lane": lane,
                            "holdout": h_hit, "h4_prose": h4_p, "h4_py": h4_c,
                            "identity": id_hit, "scaffold": sc_hit, "cot_leak": leak_hit,
                            "l2": l2, "long_non_cot": lnc
                        }));
                    }
                }
                let bucket = if tok <= 4096 {
                    "0-4k"
                } else if tok <= 8192 {
                    "4k-8k"
                } else if tok <= 12288 {
                    "8k-12k"
                } else {
                    "12k-16k"
                };
                Ok((
                    lane.to_string(),
                    tok,
                    bucket,
                    h_hit,
                    h4_p,
                    h4_c,
                    id_hit,
                    sc_hit,
                    leak_hit,
                    l2,
                    lnc,
                ))
            })
            .collect();
        for (lane, tok, bucket, h_hit, h4_p, h4_c, id_hit, sc_hit, leak_hit, l2, lnc) in rows_out? {
            total_rows += 1;
            total_tokens += tok;
            *lane_rows.entry(lane.clone()).or_default() += 1;
            *lane_tokens.entry(lane).or_default() += tok;
            *len_buckets.entry(bucket.to_string()).or_default() += tok;
            holdout_hits += u64::from(h_hit);
            h4_prose_hits += u64::from(h4_p);
            h4_py_hits += u64::from(h4_c);
            identity_hits += u64::from(id_hit);
            scaffold_hits += u64::from(sc_hit);
            cot_leak_l3_hits += u64::from(leak_hit);
            l2_hits += u64::from(l2);
            long_non_cot_hits += u64::from(lnc);
        }
        let extra = issues_mu.into_inner().unwrap();
        for x in extra {
            if sample_issues.len() < 20 {
                sample_issues.push(x);
            }
        }
        buf.clear();
        Ok(())
    };

    for line in reader.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        batch.push(line);
        if batch.len() >= 4096 {
            flush(&mut batch)?;
        }
    }
    flush(&mut batch)?;

    let report = json!({
        "elapsed_secs": t0.elapsed().as_secs_f64(),
        "total_rows": total_rows,
        "total_tokens": total_tokens,
        "holdout_v3_and_sft_hits": holdout_hits,
        "h4_h6_prose_hits": h4_prose_hits,
        "h4_py_hits": h4_py_hits,
        "identity_hits": identity_hits,
        "scaffold_or_think_hits": scaffold_hits,
        "cot_leak_l3_hits": cot_leak_l3_hits,
        "raw_l2_hits": l2_hits,
        "long_non_cot_16k_hits": long_non_cot_hits,
        "length_bucket_tokens": len_buckets,
        "lane_rows": lane_rows,
        "lane_tokens": lane_tokens,
        "sample_issues": sample_issues,
    });
    serde_json::to_writer_pretty(File::create(out_json)?, &report)?;
    eprintln!(
        "AUDIT COMPLETE in {:.1}s: rows={} tokens={} holdouts={} h4_prose={} h4_py={} id={} scaffold={} leak={} l2={} lnc={}",
        t0.elapsed().as_secs_f32(),
        total_rows,
        total_tokens,
        holdout_hits,
        h4_prose_hits,
        h4_py_hits,
        identity_hits,
        scaffold_hits,
        cot_leak_l3_hits,
        l2_hits,
        long_non_cot_hits
    );
    Ok(())
}

fn cmd_check_selection(
    root: &Path,
    work_dir: &Path,
    selection_tsv: &Path,
    holdout_paths: &[PathBuf],
    out_json: &Path,
) -> Result<()> {
    let t0 = Instant::now();
    let holdouts = MultiHoldout::load(holdout_paths)?;
    let pool_val: Value = serde_json::from_reader(File::open(work_dir.join("pool.json"))?)?;
    let paths: Vec<String> = pool_val["paths"]
        .as_array()
        .context("paths")?
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    let rx_qwen_math = Regex::new(r"(?i)\bqwen\b|通义千问|通义万相|通义听悟").unwrap();

    let mut by_file: HashMap<usize, Vec<(usize, u64, String, String)>> = HashMap::new();
    let mut total_rows = 0u64;
    let mut total_tokens = 0u64;
    let f = File::open(selection_tsv).with_context(|| format!("open {:?}", selection_tsv))?;
    let mut lines = BufReader::new(f).lines();
    let _hdr = lines.next().context("empty selection_tsv")??;
    for raw in lines {
        let raw = raw?;
        if raw.trim().is_empty() {
            continue;
        }
        let cols: Vec<&str> = raw.split('\t').collect();
        ensure!(cols.len() >= 6, "bad selection row: {raw}");
        let fi: usize = cols[0].parse()?;
        let li: usize = cols[1].parse()?;
        let tok: u64 = cols[2].parse()?;
        let lane = cols[3].to_string();
        let tid = cols[5].to_string();
        total_rows += 1;
        total_tokens += tok;
        by_file.entry(fi).or_default().push((li, tok, lane, tid));
    }

    let tasks: Vec<(usize, Vec<(usize, u64, String, String)>)> = by_file
        .into_iter()
        .map(|(fi, mut v)| {
            v.sort_by_key(|x| x.0);
            (fi, v)
        })
        .collect();

    let results: Result<Vec<(Vec<(String, String, String)>, BTreeMap<String, u64>)>> = tasks
        .par_iter()
        .map(|(fi, picks)| -> Result<_> {
            let sh = &paths[*fi];
            let p = root.join(sh);
            let rd = BufReader::with_capacity(
                1 << 20,
                zstd::stream::read::Decoder::new(File::open(&p)?)?,
            );
            let mut it = picks.iter().peekable();
            let mut bad = Vec::new();
            let mut counts: BTreeMap<String, u64> = BTreeMap::new();
            for (lno, raw) in rd.lines().enumerate() {
                let raw = raw?;
                let Some((want_ln, want_tok, lane, want_tid)) = it.peek() else {
                    break;
                };
                if lno != *want_ln {
                    continue;
                }
                let rec: Value = serde_json::from_str(&raw)?;
                ensure!(
                    rec["text_id"].as_str() == Some(want_tid.as_str())
                        && rec["token_count"].as_u64() == Some(*want_tok),
                    "selection mismatch at {sh}:{lno}"
                );
                let text = rec["text"].as_str().unwrap_or("");
                let is_py = lane.starts_with("python_");
                let check_leak = is_py || (lane == "math_long" && sh.contains("ultradata"));
                let mut reason: Option<&str> = None;
                if let Some(r) = common_reject_reason(text, is_py, check_leak) {
                    reason = Some(r);
                } else if lane.starts_with("math_") && rx_qwen_math.is_match(text) {
                    reason = Some("qwen_math");
                } else if holdouts.is_contaminated(text, None, None) {
                    reason = Some("holdout_v3_or_sft");
                }
                if let Some(r) = reason {
                    *counts.entry(format!("{lane}:{r}")).or_default() += 1;
                    bad.push((want_tid.clone(), lane.clone(), r.to_string()));
                }
                it.next();
            }
            ensure!(it.peek().is_none(), "missing pick in {sh}");
            Ok((bad, counts))
        })
        .collect();

    let mut bad_ids = Vec::new();
    let mut by_reason: BTreeMap<String, u64> = BTreeMap::new();
    for (b, c) in results? {
        for (tid, _, _) in b {
            bad_ids.push(tid);
        }
        for (k, v) in c {
            *by_reason.entry(k).or_default() += v;
        }
    }
    bad_ids.sort();
    bad_ids.dedup();

    let report = json!({
        "elapsed_secs": t0.elapsed().as_secs_f64(),
        "checked_rows": total_rows,
        "checked_tokens": total_tokens,
        "bad_count": bad_ids.len(),
        "bad_by_lane_reason": by_reason,
        "bad_text_ids": bad_ids,
    });
    serde_json::to_writer_pretty(File::create(out_json)?, &report)?;
    eprintln!(
        "CHECK SELECTION COMPLETE in {:.1}s: rows={} tokens={} bad={}",
        t0.elapsed().as_secs_f32(),
        total_rows,
        total_tokens,
        bad_ids.len()
    );
    for (k, v) in &by_reason {
        eprintln!("  {:42}: {}", k, v);
    }
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::CleanVerified {
            root,
            work_dir,
            raw_root,
            out_dir,
            tokenizer,
            holdouts,
        } => cmd_clean_verified(&root, &work_dir, &raw_root, &out_dir, &tokenizer, &holdouts),
        Cmd::FilterExisting {
            root,
            work_dir,
            holdouts,
            out_json,
        } => cmd_filter_existing(&root, &work_dir, &holdouts, &out_json),
        Cmd::AuditJsonl {
            input_jsonl,
            holdouts,
            out_json,
        } => cmd_audit_jsonl(&input_jsonl, &holdouts, &out_json),
        Cmd::CheckSelection {
            root,
            work_dir,
            selection_tsv,
            holdouts,
            out_json,
        } => cmd_check_selection(&root, &work_dir, &selection_tsv, &holdouts, &out_json),
    }
}
