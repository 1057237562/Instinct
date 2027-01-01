#![recursion_limit = "256"]
//! Multithreaded 24-core Rust Fixed Stage 2 (`32K`) SSP SFT builder (`sft_ssp_v8`):
//! Remakes Stage 2 at full scale with all Stage 2 audit defects fixed:
//!   - Joins all 6 external difficulty oracles (exact full_match): bans CF>=2500 / very_hard,
//!     bans Easy in >4.5K, bans unmatched ud_think:rStar-Coder & unverified OCR-1 in >8.5K/>14.5K,
//!     bans r1_0528:opc-sft-stage2 in >4.5K.
//!   - True verification-tiered priority (0=WASI/onpolicy, 1=rStar seed_sft verified + synthetic2 + OCR-2,
//!     2=TACO/AM-Thinking/CF-CoTs, 3=filtered OCR-1/ud_rStar/opc in short/deep/rated-hard).
//!   - Expanded 28-phrase restart caps (<=4/6/8/10), digit-norm u5_tail >= 0.85 across ALL thinking lanes,
//!     rc <= 26K (<=2.5K anchors), global cross-solution sibling bloat cap (<=1.5x, no >8.5K if <=4.5K exists).
//!   - Interactive/flush ban + 24-worker Python AST+stdlib-only filter (zero numpy/qiskit/scipy/pandas/torch).
//!   - Exact SHA-256 Stage 1 replay tracking (incl. anchors) with hard global <=30% replay cap,
//!     strict Stage 1 + Stage 2 <= 6 cross-stage per-problem cap, cached WASI fail/timeout exclusion,
//!     and deduplicated RlvrValIndex + 18,299/18,299 holdout self-test.

#[allow(dead_code, unused_attributes)]
#[path = "audit_stage2_ssp.rs"]
mod audit;

mod v3 {
    #[path = "../../src/v3/decontam.rs"]
    pub mod decontam;
    #[path = "../../src/v3/quality.rs"]
    pub mod quality;
}

// Note: global MiMalloc allocator is inherited from `mod audit` (`audit_stage2_ssp.rs`).

use aho_corasick::{AhoCorasick, AhoCorasickBuilder};
use anyhow::{Context, Result};
use arrow_array::{
    Array, BooleanArray, Float64Array, LargeStringArray, ListArray, StringArray, StructArray,
};
use clap::Parser;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use rayon::prelude::*;
use regex::Regex;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;
use tokenizers::Tokenizer;

use v3::decontam::{FlatWords, V3DecontamIndex};
use v3::quality::{
    check_lcb_interface, check_reasoning_quality, detect_fn_starter,
    extract_fenced_blocks_with_lang, has_code_stub_placeholder, has_content_repetition,
    has_editorial_leak, has_give_up_trace, has_image_or_diagram_dep, has_malformed_think_tag,
    has_non_python_fence, has_nothink_dangling_ref, has_refusal_or_missing_ctx,
    has_special_token_or_corrupt, has_unclosed_code_fence, has_unrequested_cjk_leak,
    is_valid_python_solution, sanitize_crlf, sanitize_ultradata_turn, strip_leading_empty_think,
    IdentityFilter,
};

const LCB_SYSTEM_PROMPT: &str = "You are an expert Python programmer. You will be given a question (problem specification) and will generate a correct Python program that matches the specification and passes all tests.";
const LCB_FMT_STARTER: &str = "You will use the following starter code to write the solution to the problem and enclose your code within delimiters.";
const LCB_FMT_STDIO: &str = "Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on the sample inputs). Enclose your code within delimiters as follows. Ensure that when the python program runs, it reads the inputs, runs the algorithm and writes output to STDOUT.";

#[derive(Parser, Debug)]
struct Args {
    #[arg(long, default_value = "32k")]
    stage: String, // "32k"
    #[arg(long, default_value = "D:/AI/Instinct")]
    root: PathBuf,
    #[arg(long)]
    out_dir: Option<PathBuf>,
    #[arg(long, default_value = "D:/AI/Instinct/dataset/instinctv3_sft_ssp_v6_16k")]
    stage1_dir: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/dataset/v3_sft_sources/rstar_coder")]
    rstar_coder_dir: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/dataset/v3_sft_sources/synthetic_2_sft_verified")]
    synthetic2_dir: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/dataset/v3_sft_sources/open_code_reasoning_2_python")]
    ocr2_dir: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/dataset/v3_sft_sources/nemotron_cascade_sft2_code")]
    nemotron_sft2_dir: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/dataset/v3_sft_sources/codeforces_cots")]
    codeforces_cots_dir: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/dataset/v3_sft_sources/am_thinking_code/code.jsonl")]
    am_thinking: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/dataset/v3_sft_sources/holdouts_v3_sft.jsonl")]
    holdouts: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/dataset/instinctv3_rlvr_v4/code_val_verified.jsonl")]
    rlvr_val: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/model_v3/tokenizer.json")]
    tokenizer: PathBuf,
    /// Comma-separated paths to certified 0/0/0/0 WASI-verified RLVR + audited SDPO JSONL files (ZERO Muse synthetic)
    #[arg(long, default_value = "D:/AI/Instinct/out/ssp32_s2final_v2_P1/verified_passing_traces.jsonl,D:/AI/Instinct/out/ssp32_s2final_v2_P0/verified_passing_traces.jsonl,D:/AI/Instinct/out/rlvr_ssp_v6_16k_mh/verified_passing_traces.jsonl,D:/AI/Instinct/out/rlvr_ssp_v6_16k/verified_passing_traces.jsonl,D:/AI/Instinct/eval/rlvr_fp32_s4c_v2_backup/verified_passing_traces.jsonl,D:/AI/Instinct/eval/rlvr_fp32_s4c_backup/verified_passing_traces.jsonl,D:/AI/Instinct/eval/rlvr_fp32_p3_backup/verified_passing_traces.jsonl,D:/AI/Instinct/eval/rlvr_v1_backup/verified_passing_traces.jsonl,D:/AI/Instinct/eval/rlvr_v2_stage3a_backup/verified_passing_traces.jsonl,D:/AI/Instinct/eval/rlvr_v2_stage3b_backup/verified_passing_traces.jsonl,D:/AI/Instinct/eval/rlvr_v3_stage4a_backup/verified_passing_traces.jsonl,D:/AI/Instinct/eval/opd_v1_stage4b_backup/verified_passing_traces.jsonl,D:/AI/Instinct/eval/rlvr_v3_stage4c_v1_backup/verified_passing_traces.jsonl,D:/AI/Instinct/eval/rlvr_v3_stage4c_v2_backup/verified_passing_traces.jsonl,D:/AI/Instinct/eval/opd_v2_cycle2_backup/verified_passing_traces.jsonl,D:/AI/Instinct/dataset/instinctv3_sdpo_v1/sdpo_audited_clean.jsonl")]
    onpolicy_files: String,
    /// Comma-separated cached WASI verdict JSONL files (from verify_ssp_v7.py) to immediately exclude failures/timeouts and promote passes
    #[arg(long, default_value = "D:/AI/Instinct/tmp/ssp_v7_0101/orig4/verdicts.jsonl,D:/AI/Instinct/tmp/ssp_v7_0101/fresh4/verdicts.jsonl")]
    wasi_verdicts: String,
    /// Global per-problem cap across Stage 1 + Stage 2
    #[arg(long, default_value_t = 6)]
    global_max_per_prob: usize,
    /// Hard upper bound on exact Stage 1 SHA-256 payload replay share across the entire corpus
    #[arg(long, default_value_t = 0.30)]
    max_replay_share: f64,
    /// Optional comma-separated extra validation/holdout JSONL paths to exclude alongside --rlvr-val
    #[arg(long, default_value = "D:/AI/Instinct/dataset/ssp_repair_sources/clean.jsonl")]
    extra_val_files: String,
    #[arg(long, default_value_t = 24)]
    threads: usize,
    #[arg(long, default_value_t = 20270101)]
    seed: u64,
    #[arg(long, default_value_t = 96)]
    num_shards: usize,
    /// Multiply all lane token targets by this scale (1.0 = 1.50B for fixed Stage 2 32K)
    #[arg(long, default_value_t = 1.0)]
    target_scale: f64,
    #[arg(long, default_value_t = false)]
    skip_ast: bool,
    #[arg(long, default_value_t = false)]
    dry_run: bool,
}

static TOKENIZER_BYTES: OnceLock<Vec<u8>> = OnceLock::new();
thread_local! {
    static TL_TOK: RefCell<Option<Tokenizer>> = const { RefCell::new(None) };
}

fn count_toks(s: &str) -> usize {
    if s.is_empty() {
        return 0;
    }
    TL_TOK.with(|cell| {
        let mut b = cell.borrow_mut();
        if b.is_none() {
            let bytes = TOKENIZER_BYTES.get().unwrap();
            *b = Some(Tokenizer::from_bytes(bytes).expect("load tokenizer from bytes"));
        }
        b.as_ref().unwrap().encode(s, false).map(|e| e.len()).unwrap_or(0)
    })
}

fn count_conv_tokens(convs: &[Value]) -> (usize, usize) {
    let mut total = 0usize;
    let mut rc_toks = 0usize;
    for m in convs {
        total += 12;
        if let Some(c) = m.get("content").and_then(|v| v.as_str()) {
            total += count_toks(c);
        }
        if let Some(rc) = m.get("reasoning_content").and_then(|v| v.as_str()) {
            let rt = count_toks(rc);
            rc_toks += rt;
            total += rt;
        }
        if let Some(t) = m.get("tools").and_then(|v| v.as_str()) {
            total += count_toks(t) + 48;
        }
        if let Some(tc) = m.get("tool_calls").and_then(|v| v.as_str()) {
            total += count_toks(tc) + 12;
        }
    }
    (total, rc_toks)
}

fn str_val<'a>(col: &'a dyn Array, row: usize) -> Option<&'a str> {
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

fn hesit_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)\b(?:wait|hmm|actually|hold on|let me re-?read|mistake|contradiction|confused)\b")
            .unwrap()
    })
}

fn hesit_x100(rc: &str) -> u32 {
    let cnt = hesit_re().find_iter(rc).count();
    let kch = (rc.len() as f64 / 1000.0).max(0.25);
    ((cnt as f64 / kch) * 100.0).round().min(9999.0) as u32
}

fn pivot_ac() -> &'static AhoCorasick {
    static AC: OnceLock<AhoCorasick> = OnceLock::new();
    AC.get_or_init(|| {
        AhoCorasickBuilder::new()
            .ascii_case_insensitive(true)
            .build([
                "but wait",
                "wait,",
                "wait a second",
                "actually, wait",
                "hold on,",
                "hmm,",
                "let me check again",
                "let me double check",
                "let me reconsider",
                "let's reconsider",
                "no, wait",
                "wait no",
                "oh wait",
                "sorry, wait",
            ])
            .unwrap()
    })
}

fn normalize_prose_indent(rc: &str) -> String {
    let mut out = String::with_capacity(rc.len());
    let mut in_fence = false;
    for (idx, ln) in rc.lines().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        let t = ln.trim();
        if t.starts_with("```") {
            in_fence = !in_fence;
            out.push_str(ln.trim_end());
            continue;
        }
        if in_fence {
            out.push_str(ln.trim_end());
        } else if ln.starts_with("    ") {
            out.push_str("  ");
            out.push_str(ln.trim());
        } else {
            out.push_str(ln.trim_end());
        }
    }
    out
}

fn has_heavy_prose_indent_bloat(rc: &str) -> bool {
    let mut non_code_lines = 0usize;
    let mut bloated = 0usize;
    let mut in_fence = false;
    for ln in rc.lines() {
        let t = ln.trim();
        if t.starts_with("```") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence || t.is_empty() {
            continue;
        }
        non_code_lines += 1;
        if ln.starts_with("      ") {
            bloated += 1;
        }
    }
    non_code_lines >= 10 && (bloated * 100) > (non_code_lines * 15)
}

fn word_u5(text: &str) -> f64 {
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.len() < 12 {
        return 1.0;
    }
    let total = words.len() - 4;
    let mut seen: HashSet<u64> = HashSet::with_capacity(total.min(8192));
    for i in 0..total {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for j in 0..5 {
            for &b in words[i + j].as_bytes() {
                h ^= b.to_ascii_lowercase() as u64;
                h = h.wrapping_mul(0x100_0000_01b3);
            }
            h ^= 0xff;
            h = h.wrapping_mul(0x100_0000_01b3);
        }
        seen.insert(h);
    }
    seen.len() as f64 / total as f64
}

fn tail_slice(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut idx = s.len() - max_bytes;
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    &s[idx..]
}

fn has_extra_cot_loop(rc: &str, max_pivots: usize) -> Option<&'static str> {
    if has_heavy_prose_indent_bloat(rc) {
        return Some("heavy_indent_bloat");
    }
    if max_pivots < usize::MAX && pivot_ac().find_iter(rc).count() > max_pivots {
        return Some("pivot_gt_cap");
    }
    let mut fence_blocks = 0usize;
    let mut in_b = false;
    let mut cur = String::new();
    let mut seen_blocks: HashSet<String> = HashSet::new();
    for ln in rc.lines() {
        let t = ln.trim();
        if t.starts_with("```") {
            if in_b {
                let norm: String = cur
                    .lines()
                    .map(|l| l.trim())
                    .filter(|l| !l.is_empty())
                    .collect::<Vec<_>>()
                    .join("\n");
                if norm.len() >= 120 && !seen_blocks.insert(norm) {
                    return Some("dup_code_block_in_rc");
                }
                fence_blocks += 1;
                if fence_blocks >= 4 {
                    return Some("code_rewrite_loop_ge4");
                }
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
    let mut sent_counts: HashMap<String, usize> = HashMap::new();
    for line in rc.lines() {
        for seg in line.split(['.', '!', '?']) {
            let norm: String = seg
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .to_lowercase();
            if norm.len() >= 48 {
                let c = sent_counts.entry(norm).or_insert(0);
                *c += 1;
                if *c >= 4 {
                    return Some("sent_rep_ge4");
                }
            }
        }
    }
    None
}

fn non_py_prompt_ac() -> &'static AhoCorasick {
    static AC: OnceLock<AhoCorasick> = OnceLock::new();
    AC.get_or_init(|| {
        AhoCorasickBuilder::new()
            .ascii_case_insensitive(true)
            .build([
                "in c++",
                "using c++",
                "c++ program",
                "in java",
                "using java",
                "java program",
                "in javascript",
                "using javascript",
                "in typescript",
                "in rust",
                "using rust",
                "in golang",
                "in c#",
                "in ruby",
                "in php",
                "in swift",
                "in kotlin",
                "sql query",
                "write a sql",
                "mysql",
                "postgresql",
            ])
            .unwrap()
    })
}

fn cheat_table_ac() -> &'static AhoCorasick {
    static AC: OnceLock<AhoCorasick> = OnceLock::new();
    AC.get_or_init(|| {
        AhoCorasickBuilder::new()
            .ascii_case_insensitive(true)
            .build([
                "precomputed values",
                "obtained from an external computation",
                "precomputed from offline",
            ])
            .unwrap()
    })
}

fn sha64(bytes: &[u8]) -> u64 {
    let mut h = Sha256::new();
    h.update(bytes);
    let out = h.finalize();
    u64::from_le_bytes(out[0..8].try_into().unwrap())
}

fn prob_hash_from_text(text: &str) -> u64 {
    let fw = FlatWords::from_text(text);
    if fw.is_empty() {
        return sha64(text.as_bytes());
    }
    fw.hash_range(0, fw.len())
}

fn seeded_pri(seed: u64, ph: u64, payh: u64) -> u64 {
    let mut h = Sha256::new();
    h.update(seed.to_le_bytes());
    h.update(ph.to_le_bytes());
    h.update(payh.to_le_bytes());
    let out = h.finalize();
    u64::from_le_bytes(out[0..8].try_into().unwrap())
}

fn format_lcb_user(question: &str, starter_code: Option<&str>) -> String {
    let mut prompt = format!("### Question:\n{}\n\n", question.trim());
    if let Some(sc) = starter_code {
        if !sc.trim().is_empty() {
            prompt.push_str(&format!(
                "### Format: {}\n```python\n{}\n```\n\n",
                LCB_FMT_STARTER,
                sc.trim_end()
            ));
        } else {
            prompt.push_str(&format!(
                "### Format: {}\n```python\n# YOUR CODE HERE\n```\n\n",
                LCB_FMT_STDIO
            ));
        }
    } else {
        prompt.push_str(&format!(
            "### Format: {}\n```python\n# YOUR CODE HERE\n```\n\n",
            LCB_FMT_STDIO
        ));
    }
    prompt.push_str("### Answer: (use the provided format with backticks)\n\n");
    prompt
}

fn make_simple_payload(
    system: Option<&str>,
    user: &str,
    answer: &str,
    reasoning: Option<&str>,
) -> (Vec<Value>, String) {
    let mut convs = Vec::with_capacity(3);
    if let Some(sys) = system {
        if !sys.trim().is_empty() {
            convs.push(json!({"role": "system", "content": sys.trim()}));
        }
    }
    convs.push(json!({"role": "user", "content": user}));
    if let Some(rc) = reasoning {
        convs.push(json!({
            "role": "assistant",
            "content": answer,
            "reasoning_content": rc,
        }));
    } else {
        convs.push(json!({
            "role": "assistant",
            "content": answer,
        }));
    }
    let payload = serde_json::to_string(&json!({"conversations": convs})).unwrap();
    (convs, payload)
}

fn collect_def_header(lines: &[&str], start: usize) -> Option<String> {
    let mut out = Vec::new();
    let mut paren_depth: i32 = 0;
    for &raw in &lines[start..lines.len().min(start + 12)] {
        let line = raw.trim_end();
        out.push(line);
        for ch in line.chars() {
            match ch {
                '(' | '[' => paren_depth += 1,
                ')' | ']' => paren_depth -= 1,
                _ => {}
            }
        }
        let code_part = line.split('#').next().unwrap_or("").trim_end();
        if paren_depth <= 0 && code_part.ends_with(':') {
            return Some(out.join("\n"));
        }
    }
    None
}

fn extract_fn_starter_from_code(last_code: &str) -> Option<(bool, String, String)> {
    let lines: Vec<&str> = last_code.lines().collect();
    for (i, &ln) in lines.iter().enumerate() {
        let t = ln.trim();
        if t.starts_with("class Solution") && t.ends_with(':') {
            let mut fallback: Option<(String, String)> = None;
            for j in (i + 1)..lines.len() {
                let raw = lines[j];
                if raw.trim().is_empty() || raw.trim_start().starts_with('#') {
                    continue;
                }
                let indent = raw.len() - raw.trim_start_matches([' ', '\t']).len();
                if indent == 0 {
                    break;
                }
                let tr = raw.trim_start();
                if let Some(rest) = tr.strip_prefix("def ") {
                    let fname: String = rest
                        .chars()
                        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                        .collect();
                    if fname.is_empty() {
                        continue;
                    }
                    if let Some(hdr) = collect_def_header(&lines, j) {
                        let stub = format!("class Solution:\n{}", hdr);
                        if !fname.starts_with('_') {
                            return Some((true, stub, fname));
                        }
                        if fallback.is_none() {
                            fallback = Some((stub, fname));
                        }
                    }
                }
            }
            if let Some((stub, fname)) = fallback {
                return Some((true, stub, fname));
            }
        }
    }

    for (i, &ln) in lines.iter().enumerate() {
        if ln.starts_with("def ") {
            let rest = &ln["def ".len()..];
            let fname: String = rest
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if fname.is_empty() || fname == "main" || fname == "solve" || fname.starts_with('_') {
                continue;
            }
            if let Some(hdr) = collect_def_header(&lines, i) {
                return Some((false, hdr, fname));
            }
        }
    }
    None
}

fn classify_and_format_compcode_with_starter(
    u: &str,
    ans: &str,
    explicit_starter: Option<&str>,
    problem_hash: u64,
    allow_general_fallback: bool,
) -> Option<(bool, Option<&'static str>, String, String, bool)> {
    let (blocks, unclosed) = extract_fenced_blocks_with_lang(ans);
    if unclosed || blocks.is_empty() {
        return None;
    }
    let (last_lang, last_code) = &blocks[blocks.len() - 1];
    if !matches!(last_lang.as_str(), "python" | "py" | "python3" | "") {
        return None;
    }
    let bare_py = format!("```python\n{}\n```", last_code.trim_end());

    // Priority 1: explicit starter_code (e.g., rStar-Coder seed_sft LeetCode / fn-call tasks)
    if let Some(sc_raw) = explicit_starter {
        let sc = sc_raw.trim_end();
        if !sc.trim().is_empty() && check_lcb_interface(ans, Some(sc), false) {
            return Some((true, Some(LCB_SYSTEM_PROMPT), format_lcb_user(u, Some(sc)), bare_py, true));
        }
    }

    let uses_stdio = last_code.contains("input(")
        || last_code.contains("sys.stdin")
        || last_code.contains("stdin")
        || last_code.contains("open(0");

    if last_code.contains("class Solution") {
        let (_, stub, fname) = extract_fn_starter_from_code(last_code)?;
        if !check_lcb_interface(ans, Some(&stub), false) {
            return None;
        }
        let u_has_sig = u.contains("class Solution") && u.contains(&format!("def {fname}"));
        let (sys, user, final_ans) = if !u_has_sig || problem_hash % 4 != 0 {
            (Some(LCB_SYSTEM_PROMPT), format_lcb_user(u, Some(&stub)), bare_py)
        } else {
            (None, u.to_string(), ans.to_string())
        };
        return Some((true, sys, user, final_ans, true));
    }

    if uses_stdio {
        if !check_lcb_interface(ans, None, true) {
            return None;
        }
        let (sys, user, final_ans) = if problem_hash % 4 != 0 {
            (Some(LCB_SYSTEM_PROMPT), format_lcb_user(u, None), bare_py)
        } else {
            (None, u.to_string(), ans.to_string())
        };
        return Some((false, sys, user, final_ans, true));
    }

    if let Some((_, stub, fname)) = extract_fn_starter_from_code(last_code) {
        if !check_lcb_interface(ans, Some(&stub), false) {
            return None;
        }
        let u_has_sig = u.contains(&format!("def {fname}(")) || u.contains(&format!("def {fname} ("));
        let (sys, user, final_ans) = if !u_has_sig || problem_hash % 4 != 0 {
            (Some(LCB_SYSTEM_PROMPT), format_lcb_user(u, Some(&stub)), bare_py)
        } else {
            (None, u.to_string(), ans.to_string())
        };
        return Some((true, sys, user, final_ans, true));
    }

    if allow_general_fallback && check_lcb_interface(ans, None, false) {
        return Some((false, None, u.to_string(), ans.to_string(), false));
    }
    None
}

fn classify_and_format_compcode(
    u: &str,
    ans: &str,
    problem_hash: u64,
    allow_general_fallback: bool,
) -> Option<(bool, Option<&'static str>, String, String, bool)> {
    classify_and_format_compcode_with_starter(u, ans, None, problem_hash, allow_general_fallback)
}

struct RlvrValIndex {
    exact: HashSet<u64>,
    ng13: HashSet<u64>,
}

fn strip_lcb_wrapper(s: &str) -> &str {
    let s = s.trim();
    let s = s.strip_prefix("### Question:").unwrap_or(s).trim_start();
    for marker in ["\n### Format:", "\n### Answer:", "\n### Starter Code:", "### Format:"] {
        if let Some(pos) = s.find(marker) {
            let head = s[..pos].trim();
            if head.len() >= 40 {
                return head;
            }
        }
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

impl RlvrValIndex {
    fn from_files(paths: &[PathBuf]) -> Result<Self> {
        let mut exact = HashSet::new();
        let mut seen_cores = HashSet::new();
        let mut df: HashMap<u64, usize> = HashMap::new();
        for path in paths {
            if !path.is_file() {
                continue;
            }
            for line in BufReader::new(File::open(path)?).lines() {
                let line = line?;
                if line.trim().is_empty() {
                    continue;
                }
                if let Ok(v) = serde_json::from_str::<Value>(&line) {
                    for key in ["prompt", "user_prompt", "question", "question_content", "text"] {
                        if let Some(raw_s) = v.get(key).and_then(|x| x.as_str()) {
                            let s = strip_lcb_wrapper(raw_s);
                            let fw_full = FlatWords::from_text(s);
                            if fw_full.len() >= 6 {
                                exact.insert(fw_full.hash_range(0, fw_full.len()));
                            }
                            let core = strip_io_boilerplate(s);
                            let fw = FlatWords::from_text(core);
                            if fw.len() >= 13 && seen_cores.insert(fw.hash_range(0, fw.len())) {
                                let mut doc_grams: HashSet<u64> = HashSet::new();
                                for i in 0..=fw.len() - 13 {
                                    doc_grams.insert(fw.hash_range(i, i + 13));
                                }
                                for g in doc_grams {
                                    *df.entry(g).or_insert(0) += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        let ng13: HashSet<u64> = df
            .into_iter()
            .filter_map(|(g, c)| if c == 1 { Some(g) } else { None })
            .collect();
        Ok(Self { exact, ng13 })
    }

    fn hits(&self, text: &str) -> bool {
        if self.exact.is_empty() && self.ng13.is_empty() {
            return false;
        }
        let s = strip_lcb_wrapper(text);
        let fw_full = FlatWords::from_text(s);
        if fw_full.len() >= 6 && self.exact.contains(&fw_full.hash_range(0, fw_full.len())) {
            return true;
        }
        let core = strip_io_boilerplate(s);
        let fw = FlatWords::from_text(core);
        if fw.len() >= 13 {
            for i in 0..=fw.len() - 13 {
                if self.ng13.contains(&fw.hash_range(i, i + 13)) {
                    return true;
                }
            }
        }
        false
    }
}

fn list_files_with_ext(dir: &Path, ext: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if !dir.exists() {
        return out;
    }
    if let Ok(rd) = fs::read_dir(dir) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some(ext) {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

fn list_parquet_recursive(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if !dir.exists() {
        return out;
    }
    fn walk(d: &Path, out: &mut Vec<PathBuf>) {
        if let Ok(rd) = fs::read_dir(d) {
            for entry in rd.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    if let Some(name) = p.file_name().and_then(|x| x.to_str()) {
                        if name.starts_with('.') {
                            continue;
                        }
                    }
                    walk(&p, out);
                } else if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("parquet") {
                    out.push(p);
                }
            }
        }
    }
    walk(dir, &mut out);
    out.sort();
    out
}

struct SpillStore {
    pay_w: Mutex<(BufWriter<File>, u64)>,
    ast_w: Mutex<BufWriter<File>>,
    next_id: AtomicUsize,
}

impl SpillStore {
    fn new(pay_path: &Path, ast_path: &Path) -> Result<Self> {
        let pf = File::create(pay_path)?;
        let af = File::create(ast_path)?;
        Ok(Self {
            pay_w: Mutex::new((BufWriter::with_capacity(8 << 20, pf), 0u64)),
            ast_w: Mutex::new(BufWriter::with_capacity(8 << 20, af)),
            next_id: AtomicUsize::new(0),
        })
    }

    fn store(&self, payload: &str, needs_ast: bool, strict_ast_last: bool, ast_content: &str) -> (usize, u64, u32) {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let bytes = payload.as_bytes();
        let (off, len) = {
            let mut g = self.pay_w.lock().unwrap();
            let off = g.1;
            g.0.write_all(bytes).expect("write payload spill");
            g.1 += bytes.len() as u64;
            (off, bytes.len() as u32)
        };
        if needs_ast {
            let line = serde_json::to_string(&json!({
                "idx": id,
                "strict_last": strict_ast_last,
                "content": ast_content,
            }))
            .unwrap();
            let mut g = self.ast_w.lock().unwrap();
            g.write_all(line.as_bytes()).expect("write ast spill");
            g.write_all(b"\n").expect("write ast nl");
        }
        (id, off, len)
    }

    fn flush(&self) -> Result<()> {
        self.pay_w.lock().unwrap().0.flush()?;
        self.ast_w.lock().unwrap().flush()?;
        Ok(())
    }
}

#[derive(Clone)]
struct Item {
    id: usize,
    lane: String,
    source: String,
    // teacher: 0=onpolicy, 1=am_thinking, 2=ultradata, 3=s1_anchors, 4=r1_0528_or_cf,
    //          5=rstar_coder, 6=synthetic2_verified, 7=ocr2_pass1
    teacher: u8,
    thinking: bool,
    is_fn: bool,
    is_anchor: bool,
    needs_ast: bool,
    tokens: usize,
    reasoning_tokens: usize,
    hesit_x100: u32,
    quality_tier: u8,
    seen_tier: u8,
    diff_tier: u8,
    cf_rating: i32,
    restarts: u16,
    u5_tail_x10000: u16,
    wasi_verified: bool,
    prior_s1: usize,
    sha256: [u8; 32],
    problem_hash: u64,
    payload_hash: u64,
    priority: u64,
    payload_off: u64,
    payload_len: u32,
}

struct V8Context {
    oracle: audit::ExternalOracle,
    s1_sha256: HashSet<[u8; 32]>,
    s1_prob_counts: HashMap<u64, usize>,
    s1_shortest_rc: HashMap<u64, usize>,
    wasi_pass: HashSet<[u8; 32]>,
    wasi_fail: HashSet<[u8; 32]>,
    global_max_per_prob: usize,
}

fn sha256_bytes(b: &[u8]) -> [u8; 32] {
    let d = Sha256::digest(b);
    let mut out = [0u8; 32];
    out.copy_from_slice(&d);
    out
}

fn hex_to_sha256(s: &str) -> Option<[u8; 32]> {
    let b = s.trim().as_bytes();
    if b.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for i in 0..32 {
        let hi = (b[2 * i] as char).to_digit(16)? as u8;
        let lo = (b[2 * i + 1] as char).to_digit(16)? as u8;
        out[i] = (hi << 4) | lo;
    }
    Some(out)
}

fn sha256_to_hex(a: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for b in a {
        use std::fmt::Write as _;
        let _ = write!(s, "{:02x}", b);
    }
    s
}

fn hygiene_ok(u: &str, code: &str) -> bool {
    static R: OnceLock<Regex> = OnceLock::new();
    let interactive = R.get_or_init(|| {
        Regex::new(r"(?i)\binteractive (task|problem|challenge|question)|\b(problem|task) is interactive|interaction protocol|interactor|flush (the |your )?output|after (each|every) query.{0,50}flush")
            .unwrap()
    });
    !interactive.is_match(u) && !code.contains("flush=True") && !code.contains("stdout.flush(")
}

fn restart_limit(rc: usize) -> usize {
    match rc {
        0..=2_200 => 8,
        2_201..=4_500 => 12,
        4_501..=8_500 => 18,
        8_501..=14_500 => 24,
        _ => 30,
    }
}

fn sibling_ok(rc: usize, min_rc: usize) -> bool {
    rc * 2 <= min_rc * 3 && !(rc > 8_500 && min_rc <= 4_500)
}

fn body_v8(s: &str) -> &str {
    let t = audit::extract_question_body(s.trim());
    let t = t
        .strip_suffix("Now solve the problem by providing the code.")
        .unwrap_or(t)
        .trim();
    let t = t
        .strip_suffix("The input will be given via stdin and the output should be printed to stdout by your code.")
        .unwrap_or(t)
        .trim();
    let mut t = t;
    for marker in [
        "Please place the solution code in the following format:",
        "Write Python code to solve the problem.",
        "Your solution should implemented in the function ",
        "Now solve the problem and return the code.",
        "Use the provided function signature.",
    ] {
        if let Some((a, b)) = t.rsplit_once(marker) {
            if b.len() < 240 && a.len() > 60 {
                t = a.trim();
            }
        }
    }
    t
}

fn source_quality_tier(src: &str, wasi_verified: bool) -> u8 {
    if wasi_verified || src.starts_with("onpolicy:") || src.starts_with("sdpo_onpolicy:") {
        0
    } else if matches!(
        src,
        "rstar:seed_passed"
            | "synthetic2:prime_rl_code"
            | "ud_think:OpenCodeReasoning-2"
            | "ud_nothink:OpenCodeReasoning-2"
    ) {
        1
    } else if src == "r1_0528:TACO"
        || src == "am_thinking:code"
        || src == "ud_think:AM-Thinking-v1"
        || src == "ud_think:OpenCodeInstruct-Reasoning"
        || src == "ud_nothink:AM-Thinking-v1"
        || src == "ud_nothink:KodCode-V1-SFT"
        || src == "ud_nothink:rStar-Coder"
        || src == "ud_nothink:OpenCodeInstruct"
        || src.starts_with("rstar:synth:")
        || src.starts_with("cf_py:")
        || src.starts_with("cf_ed:")
    {
        2
    } else {
        3
    }
}

fn route_think_lane(rc_toks: usize, total_toks: usize, stage_is_32k: bool) -> Option<&'static str> {
    let max_rc = if stage_is_32k { 26_000 } else { 14_500 };
    let max_total = if stage_is_32k { 32_300 } else { 16_150 };
    if rc_toks < 120 || rc_toks > max_rc || total_toks > max_total {
        return None;
    }
    if rc_toks <= 2_200 {
        if total_toks > 4_500 {
            return None;
        }
        Some("compcode_think_crisp_2k")
    } else if rc_toks <= 4_500 {
        if total_toks > 7_200 {
            return None;
        }
        Some("compcode_think_med_4k")
    } else if rc_toks <= 8_500 {
        if total_toks > 11_800 {
            return None;
        }
        Some("compcode_think_deep_8k")
    } else if rc_toks <= 14_500 {
        if total_toks > 16_150 {
            return None;
        }
        Some("compcode_think_hard_14k")
    } else {
        Some("compcode_think_extreme_30k")
    }
}

fn strip_answer_tags(s: &str) -> String {
    let t = s.trim();
    let t = t.strip_prefix("<answer>").unwrap_or(t);
    let t = t.strip_suffix("</answer>").unwrap_or(t);
    t.trim().to_string()
}

/// Shared strict quality + decontamination + oracle + hygiene + formatting + token routing gate for think compcode traces.
#[allow(clippy::too_many_arguments)]
fn process_think_compcode_candidate(
    raw_u: &str,
    extra_seed_q: Option<&str>,
    explicit_starter: Option<&str>,
    raw_rc: &str,
    raw_ans: &str,
    source_tag: String,
    teacher: u8,
    _quality_tier_hint: u8,
    max_hesit: u32,
    max_pivots: usize,
    stage_is_32k: bool,
    seed_salt: u64,
    decontam: &V3DecontamIndex,
    rlvr_val: &RlvrValIndex,
    id_filter: &IdentityFilter,
    ctx: &V8Context,
    spill: &SpillStore,
    bump: &mut impl FnMut(&str),
) -> Option<Item> {
    let u = sanitize_ultradata_turn(raw_u);
    let rc = normalize_prose_indent(&sanitize_crlf(raw_rc));
    let ans = strip_leading_empty_think(raw_ans);

    let max_rc_chars = if stage_is_32k { 140_000 } else { 82_000 };
    if u.len() < 40 || ans.len() < 20 || rc.len() < 250 {
        bump("too_short");
        return None;
    }
    if rc.len() > max_rc_chars || ans.len() > 36_000 {
        bump("char_too_long");
        return None;
    }
    // Fast cross-stage problem cap check BEFORE expensive regex/BPE work!
    let problem_hash = prob_hash_from_text(&u);
    let prior_s1 = ctx.s1_prob_counts.get(&problem_hash).copied().unwrap_or(0);
    if prior_s1 >= ctx.global_max_per_prob {
        bump("prior_s1_cap");
        return None;
    }
    if has_malformed_think_tag(&rc)
        || has_malformed_think_tag(&ans)
        || has_special_token_or_corrupt(&u)
        || has_special_token_or_corrupt(&rc)
        || has_special_token_or_corrupt(&ans)
    {
        bump("corrupt_or_leaked_think");
        return None;
    }
    if non_py_prompt_ac().is_match(&u) {
        bump("non_py_prompt");
        return None;
    }
    if !is_valid_python_solution(&ans)
        || has_non_python_fence(&ans, true)
        || has_code_stub_placeholder(&ans)
        || cheat_table_ac().is_match(&ans)
    {
        bump("non_py_or_bad_code");
        return None;
    }
    let code_blk = audit::extract_last_python_code(&ans);
    if code_blk.trim().is_empty() {
        bump("non_py_or_bad_code");
        return None;
    }
    if !hygiene_ok(&u, &code_blk) {
        bump("interactive");
        return None;
    }
    if has_image_or_diagram_dep(&u, false)
        || has_editorial_leak(&rc)
        || has_editorial_leak(&ans)
        || has_give_up_trace(&rc)
        || has_refusal_or_missing_ctx(&ans)
        || has_unrequested_cjk_leak(&u, &rc)
        || has_unrequested_cjk_leak(&u, &ans)
        || has_content_repetition(&ans)
    {
        bump("noise");
        return None;
    }
    if id_filter.is_contaminated(&u, false)
        || id_filter.is_contaminated(&rc, false)
        || id_filter.is_contaminated(&ans, false)
    {
        bump("identity");
        return None;
    }
    if has_heavy_prose_indent_bloat(&rc) {
        bump("heavy_indent_bloat");
        return None;
    }
    if rc.chars().filter(|&c| ('\u{0400}'..='\u{04FF}').contains(&c)).count() >= 20 {
        bump("cyrillic_cot");
        return None;
    }
    let hx = hesit_x100(&rc);
    if hx > max_hesit {
        bump("hesit_gt_cap");
        return None;
    }
    if max_pivots < usize::MAX && pivot_ac().find_iter(&rc).count() > max_pivots {
        bump("pivot_gt_cap");
        return None;
    }
    let restarts = audit::restart_pivot_ac().find_iter(&rc).count();
    if restarts > 30 {
        bump("restart_gt_limit");
        return None;
    }
    let words = audit::tokenize_digit_norm_words(&rc);
    let u5_tail_f = audit::digit_norm_u5(&words[words.len().saturating_sub(1024)..]);
    let u5_tail_x10000 = (10000.0 * u5_tail_f).floor().clamp(0.0, 10000.0) as u16;
    if u5_tail_x10000 < 7500 {
        bump("tail_u5_lt_075");
        return None;
    }
    if check_reasoning_quality(&rc, true).is_err() {
        bump("rep_loop");
        return None;
    }
    if let Some(reason) = has_extra_cot_loop(&rc, max_pivots) {
        bump(reason);
        return None;
    }
    if decontam.is_contaminated(&u, None)
        || decontam.is_contaminated(&rc, None)
        || decontam.is_contaminated(&ans, None)
        || rlvr_val.hits(&u)
    {
        bump("holdout_decontam");
        return None;
    }
    if let Some(sq) = extra_seed_q {
        if !sq.trim().is_empty() && (decontam.is_contaminated(sq, None) || rlvr_val.hits(sq)) {
            bump("seed_holdout_decontam");
            return None;
        }
    }

    let Some((is_fn, sys_opt, final_user, final_ans, _)) =
        classify_and_format_compcode_with_starter(&u, &ans, explicit_starter, problem_hash, false)
    else {
        bump("not_compcode_iface");
        return None;
    };
    if decontam.is_contaminated(&final_user, None)
        || decontam.is_contaminated(&final_ans, None)
        || rlvr_val.hits(&final_user)
    {
        bump("holdout_decontam");
        return None;
    }
    let ph_hex = format!("{:016x}", problem_hash);
    let (diff_tier, cf_rating, _) = ctx.oracle.full_match(body_v8(&final_user), &ph_hex);
    if cf_rating >= 2500 || diff_tier == 5 {
        bump("too_hard_cf2500_or_vh");
        return None;
    }

    let (out_convs, payload) = make_simple_payload(sys_opt, &final_user, &final_ans, Some(&rc));
    let sha256 = sha256_bytes(payload.as_bytes());
    if ctx.wasi_fail.contains(&sha256) {
        bump("wasi_cached_fail");
        return None;
    }
    let wasi_verified = ctx.wasi_pass.contains(&sha256);

    let (tokens, rc_toks) = count_conv_tokens(&out_convs);
    let Some(lane) = route_think_lane(rc_toks, tokens, stage_is_32k) else {
        bump("tok_bounds");
        return None;
    };
    if restarts > restart_limit(rc_toks) {
        bump("restart_gt_limit");
        return None;
    }
    if rc_toks > 4_500 && diff_tier == 1 {
        bump("long_easy");
        return None;
    }
    if rc_toks > 4_500 && source_tag == "r1_0528:opc-sft-stage2" {
        bump("long_opc");
        return None;
    }
    if rc_toks > 8_500 && source_tag == "ud_think:rStar-Coder" && !(2..=4).contains(&diff_tier) {
        bump("long_unmatched_ud_rstar");
        return None;
    }
    let is_ocr1 = matches!(
        source_tag.as_str(),
        "r1_0528:OpenCodeReasoning" | "ud_think:OpenCodeReasoning"
    );
    if rc_toks > 14_500 && is_ocr1 && !wasi_verified {
        bump("extreme_unverified_ocr1");
        return None;
    }
    if rc_toks > 8_500 && is_ocr1 && !(2..=4).contains(&diff_tier) && !wasi_verified {
        bump("long_unmatched_ocr1");
        return None;
    }
    if rc_toks > 8_500 && source_tag == "ud_think:OpenCodeInstruct-Reasoning" && !(2..=4).contains(&diff_tier) {
        bump("long_unmatched_oci");
        return None;
    }
    if rc_toks > 8_500
        && matches!(
            source_tag.as_str(),
            "r1_0528:apps" | "r1_0528:synthetic" | "ud_think:KodCode-V1-SFT"
        )
        && !wasi_verified
    {
        bump("long_low_trust");
        return None;
    }

    let quality_tier = source_quality_tier(&source_tag, wasi_verified);
    let seen_tier = if ctx.s1_sha256.contains(&sha256) { 1 } else { 0 };
    let payload_hash = sha64(payload.as_bytes());
    let priority = seeded_pri(seed_salt, problem_hash, payload_hash);
    let (id, payload_off, payload_len) = spill.store(&payload, true, true, &final_ans);
    Some(Item {
        id,
        lane: lane.into(),
        source: source_tag,
        teacher,
        thinking: true,
        is_fn,
        is_anchor: false,
        needs_ast: true,
        tokens,
        reasoning_tokens: rc_toks,
        hesit_x100: hx,
        quality_tier,
        seen_tier,
        diff_tier,
        cf_rating,
        restarts: restarts.min(u16::MAX as usize) as u16,
        u5_tail_x10000,
        wasi_verified,
        prior_s1,
        sha256,
        problem_hash,
        payload_hash,
        priority,
        payload_off,
        payload_len,
    })
}

/// 1. 24-core scanner for `microsoft/rStar-Coder` (`seed_sft` + `synthetic_sft`, 35 Parquet shards).
/// - `seed_sft`: strictly `is_passed == true`, preserves explicit `starter_code` (LeetCode/fn-call!).
/// - `synthetic_sft`: execution-verified by rStar-Coder suite; decontaminates BOTH `question` AND `seed_question`!
fn scan_rstar_coder(
    dir: &Path,
    stage_is_32k: bool,
    seed: u64,
    decontam: &V3DecontamIndex,
    rlvr_val: &RlvrValIndex,
    id_filter: &IdentityFilter,
    ctx: &V8Context,
    spill: &SpillStore,
) -> Result<(Vec<Item>, BTreeMap<String, usize>)> {
    if !dir.is_dir() {
        eprintln!("[ssp-v8] rstar_coder dir not found at {:?}; skipping.", dir);
        return Ok((Vec::new(), BTreeMap::new()));
    }
    let mut files: Vec<(bool, PathBuf)> = Vec::new();
    for p in list_files_with_ext(&dir.join("seed_sft"), "parquet") {
        files.push((true, p));
    }
    for p in list_files_with_ext(&dir.join("synthetic_sft"), "parquet") {
        files.push((false, p));
    }
    eprintln!(
        "[ssp-v8] scanning rStar-Coder seed_sft + synthetic_sft ({} parquet shards, code==last_block verified)...",
        files.len()
    );
    let scanned = AtomicUsize::new(0);
    let kept = AtomicUsize::new(0);
    let kept_fn = AtomicUsize::new(0);

    let per_file: Vec<(Vec<Item>, BTreeMap<String, usize>)> = files
        .par_iter()
        .map(|(is_seed, path)| {
            let mut local = Vec::new();
            let mut drops: BTreeMap<String, usize> = BTreeMap::new();
            let mut bump = |k: &str| *drops.entry(k.to_string()).or_insert(0) += 1;

            let f = match File::open(path) {
                Ok(x) => x,
                Err(_) => return (local, drops),
            };
            let builder = match ParquetRecordBatchReaderBuilder::try_new(f) {
                Ok(b) => b,
                Err(_) => {
                    bump("parquet_err");
                    return (local, drops);
                }
            };
            let reader = match builder.with_batch_size(512).build() {
                Ok(r) => r,
                Err(_) => {
                    bump("reader_err");
                    return (local, drops);
                }
            };

            for batch_res in reader {
                let Ok(batch) = batch_res else {
                    bump("batch_err");
                    continue;
                };
                let q_col = batch.column_by_name("question");
                let r_col = batch.column_by_name("response");
                let (Some(q_a), Some(r_a)) = (q_col, r_col) else {
                    bump("missing_cols");
                    continue;
                };

                if *is_seed {
                    let sc_col = batch.column_by_name("starter_code");
                    let pass_col = batch
                        .column_by_name("is_passed")
                        .and_then(|c| c.as_any().downcast_ref::<BooleanArray>());
                    let Some(pass_a) = pass_col else {
                        bump("missing_is_passed");
                        continue;
                    };
                    for row in 0..batch.num_rows() {
                        let sc_n = scanned.fetch_add(1, Ordering::Relaxed) + 1;
                        if sc_n % 100_000 == 0 {
                            eprintln!(
                                "  [rstar-coder] scanned={}k kept={} fn={}",
                                sc_n / 1000,
                                kept.load(Ordering::Relaxed),
                                kept_fn.load(Ordering::Relaxed)
                            );
                        }
                        if pass_a.is_null(row) || !pass_a.value(row) {
                            bump("seed_not_passed");
                            continue;
                        }
                        let (Some(raw_u), Some(raw_a)) = (str_val(q_a.as_ref(), row), str_val(r_a.as_ref(), row)) else {
                            bump("null_text");
                            continue;
                        };
                        let Some(close_idx) = raw_a.find("</think>") else {
                            bump("no_close_think");
                            continue;
                        };
                        let raw_rc = raw_a[..close_idx].trim_start();
                        let raw_rc = raw_rc.strip_prefix("<think>").unwrap_or(raw_rc);
                        let raw_ans = strip_answer_tags(&raw_a[close_idx + "</think>".len()..]);
                        let starter = sc_col.and_then(|c| str_val(c.as_ref(), row)).filter(|s| !s.trim().is_empty());
                        let verified = batch.column_by_name("verified")
                            .and_then(|a| a.as_any().downcast_ref::<BooleanArray>())
                            .is_some_and(|a| !a.is_null(row) && a.value(row));
                        let expected = batch.column_by_name("code")
                            .and_then(|a| str_val(a.as_ref(), row)).unwrap_or("").trim();
                        let (blocks, _) = extract_fenced_blocks_with_lang(&raw_ans);
                        if !verified || expected.is_empty() ||
                            !blocks.last().is_some_and(|(_, code)| code.trim() == expected) {
                            bump("missing_attestation_or_code_mismatch");
                            continue;
                        }

                        if let Some(it) = process_think_compcode_candidate(
                            raw_u,
                            None,
                            starter,
                            raw_rc,
                            &raw_ans,
                            "rstar:seed_passed".into(),
                            5,
                            1,
                            u32::MAX,
                            usize::MAX,
                            stage_is_32k,
                            seed ^ 0x57a4_5eed,
                            decontam,
                            rlvr_val,
                            id_filter,
                            ctx,
                            spill,
                            &mut bump,
                        ) {
                            kept.fetch_add(1, Ordering::Relaxed);
                            if it.is_fn {
                                kept_fn.fetch_add(1, Ordering::Relaxed);
                            }
                            local.push(it);
                        }
                    }
                } else {
                    let sq_col = batch.column_by_name("seed_question");
                    let ss_col = batch.column_by_name("seed_source");
                    for row in 0..batch.num_rows() {
                        let sc_n = scanned.fetch_add(1, Ordering::Relaxed) + 1;
                        if sc_n % 100_000 == 0 {
                            eprintln!(
                                "  [rstar-coder] scanned={}k kept={} fn={}",
                                sc_n / 1000,
                                kept.load(Ordering::Relaxed),
                                kept_fn.load(Ordering::Relaxed)
                            );
                        }
                        let (Some(raw_u), Some(raw_a)) = (str_val(q_a.as_ref(), row), str_val(r_a.as_ref(), row)) else {
                            bump("null_text");
                            continue;
                        };
                        let Some(close_idx) = raw_a.find("</think>") else {
                            bump("no_close_think");
                            continue;
                        };
                        let raw_rc = raw_a[..close_idx].trim_start();
                        let raw_rc = raw_rc.strip_prefix("<think>").unwrap_or(raw_rc);
                        let raw_ans = strip_answer_tags(&raw_a[close_idx + "</think>".len()..]);
                        let seed_q = sq_col.and_then(|c| str_val(c.as_ref(), row));
                        let seed_src = ss_col
                            .and_then(|c| str_val(c.as_ref(), row))
                            .unwrap_or("synth");
                        let expected = batch.column_by_name("code")
                            .and_then(|a| str_val(a.as_ref(), row)).unwrap_or("").trim();
                        let (blocks, _) = extract_fenced_blocks_with_lang(&raw_ans);
                        if expected.is_empty() || !blocks.last().is_some_and(|(_, code)| code.trim() == expected) {
                            bump("synth_code_mismatch");
                            continue;
                        }

                        if let Some(it) = process_think_compcode_candidate(
                            raw_u,
                            seed_q,
                            None,
                            raw_rc,
                            &raw_ans,
                            format!("rstar:synth:{seed_src}"),
                            5,
                            2,
                            u32::MAX,
                            usize::MAX,
                            stage_is_32k,
                            seed ^ 0x57a4_59a7,
                            decontam,
                            rlvr_val,
                            id_filter,
                            ctx,
                            spill,
                            &mut bump,
                        ) {
                            kept.fetch_add(1, Ordering::Relaxed);
                            if it.is_fn {
                                kept_fn.fetch_add(1, Ordering::Relaxed);
                            }
                            local.push(it);
                        }
                    }
                }
            }
            (local, drops)
        })
        .collect();

    let mut out = Vec::new();
    let mut total_drops = BTreeMap::new();
    for (v, d) in per_file {
        out.extend(v);
        for (k, c) in d {
            *total_drops.entry(k).or_insert(0) += c;
        }
    }
    eprintln!(
        "[ssp-v6] finished rStar-Coder: scanned={} kept={} (fn={}) | drops={:?}",
        scanned.load(Ordering::Relaxed),
        out.len(),
        kept_fn.load(Ordering::Relaxed),
        total_drops
    );
    Ok((out, total_drops))
}

/// 2. 24-core scanner for `PrimeIntellect/SYNTHETIC-2-SFT-verified` (`prime_rl_code`, `reward >= 0.99`).
fn scan_synthetic_2_verified(
    dir: &Path,
    stage_is_32k: bool,
    seed: u64,
    decontam: &V3DecontamIndex,
    rlvr_val: &RlvrValIndex,
    id_filter: &IdentityFilter,
    ctx: &V8Context,
    spill: &SpillStore,
) -> Result<(Vec<Item>, BTreeMap<String, usize>)> {
    let files = list_parquet_recursive(dir);
    if files.is_empty() {
        eprintln!("[ssp-v6] synthetic_2_sft_verified empty/missing at {:?}; skipping.", dir);
        return Ok((Vec::new(), BTreeMap::new()));
    }
    eprintln!("[ssp-v6] scanning SYNTHETIC-2-SFT-verified ({} parquet shards)...", files.len());
    let scanned = AtomicUsize::new(0);
    let kept = AtomicUsize::new(0);

    let per_file: Vec<(Vec<Item>, BTreeMap<String, usize>)> = files
        .par_iter()
        .map(|path| {
            let mut local = Vec::new();
            let mut drops: BTreeMap<String, usize> = BTreeMap::new();
            let mut bump = |k: &str| *drops.entry(k.to_string()).or_insert(0) += 1;

            let f = match File::open(path) {
                Ok(x) => x,
                Err(_) => return (local, drops),
            };
            let builder = match ParquetRecordBatchReaderBuilder::try_new(f) {
                Ok(b) => b,
                Err(_) => {
                    bump("parquet_err");
                    return (local, drops);
                }
            };
            let reader = match builder.with_batch_size(512).build() {
                Ok(r) => r,
                Err(_) => {
                    bump("reader_err");
                    return (local, drops);
                }
            };
            for batch_res in reader {
                let Ok(batch) = batch_res else {
                    bump("batch_err");
                    continue;
                };
                let tt_col = batch.column_by_name("task_type");
                let rw_col = batch
                    .column_by_name("reward")
                    .and_then(|c| c.as_any().downcast_ref::<Float64Array>());
                let msg_col = batch
                    .column_by_name("messages")
                    .and_then(|c| c.as_any().downcast_ref::<ListArray>());
                let (Some(tt_a), Some(rw_a), Some(msg_a)) = (tt_col, rw_col, msg_col) else {
                    bump("missing_cols");
                    continue;
                };
                for row in 0..batch.num_rows() {
                    scanned.fetch_add(1, Ordering::Relaxed);
                    let tt = str_val(tt_a.as_ref(), row).unwrap_or("");
                    if tt != "prime_rl_code" {
                        bump("non_code_task");
                        continue;
                    }
                    if rw_a.is_null(row) || rw_a.value(row) < 0.99 {
                        bump("reward_lt_1");
                        continue;
                    }
                    if msg_a.is_null(row) {
                        bump("null_msgs");
                        continue;
                    }
                    let elem = msg_a.value(row);
                    let Some(sa) = elem.as_any().downcast_ref::<StructArray>() else {
                        bump("bad_struct");
                        continue;
                    };
                    let (Some(role_col), Some(cont_col)) =
                        (sa.column_by_name("role"), sa.column_by_name("content"))
                    else {
                        bump("missing_msg_fields");
                        continue;
                    };
                    let mut raw_u_opt: Option<&str> = None;
                    let mut raw_a_opt: Option<&str> = None;
                    let mut turns = 0usize;
                    for j in 0..sa.len() {
                        let role = str_val(role_col.as_ref(), j).unwrap_or("");
                        let cont = str_val(cont_col.as_ref(), j).unwrap_or("");
                        if role == "user" {
                            raw_u_opt = Some(cont);
                            turns += 1;
                        } else if role == "assistant" {
                            raw_a_opt = Some(cont);
                            turns += 1;
                        }
                    }
                    if turns != 2 {
                        bump("not_2turn");
                        continue;
                    }
                    let (Some(raw_u), Some(raw_a)) = (raw_u_opt, raw_a_opt) else {
                        bump("missing_ua");
                        continue;
                    };
                    let Some(close_idx) = raw_a.find("</think>") else {
                        bump("no_close_think");
                        continue;
                    };
                    let raw_rc = raw_a[..close_idx].trim_start();
                    let raw_rc = raw_rc.strip_prefix("<think>").unwrap_or(raw_rc);
                    let raw_ans = strip_answer_tags(&raw_a[close_idx + "</think>".len()..]);

                    if let Some(it) = process_think_compcode_candidate(
                        raw_u,
                        None,
                        None,
                        raw_rc,
                        &raw_ans,
                        "synthetic2:prime_rl_code".into(),
                        6,
                        1,
                        u32::MAX,
                        usize::MAX,
                        stage_is_32k,
                        seed ^ 0x5200_c0de,
                        decontam,
                        rlvr_val,
                        id_filter,
                        ctx,
                        spill,
                        &mut bump,
                    ) {
                        kept.fetch_add(1, Ordering::Relaxed);
                        local.push(it);
                    }
                }
            }
            (local, drops)
        })
        .collect();

    let mut out = Vec::new();
    let mut total_drops = BTreeMap::new();
    for (v, d) in per_file {
        out.extend(v);
        for (k, c) in d {
            *total_drops.entry(k).or_insert(0) += c;
        }
    }
    eprintln!(
        "[ssp-v6] finished SYNTHETIC-2-SFT-verified: scanned={} kept={} | drops={:?}",
        scanned.load(Ordering::Relaxed),
        out.len(),
        total_drops
    );
    Ok((out, total_drops))
}

/// 3. 24-core scanner for `nvidia/OpenCodeReasoning-2` Python (10 complete `.parquet` shards).
/// Keeps strictly `pass_rate == "1.0"` AND `judgement == "right"`.
fn scan_ocr2_python(
    dir: &Path,
    stage_is_32k: bool,
    seed: u64,
    decontam: &V3DecontamIndex,
    rlvr_val: &RlvrValIndex,
    id_filter: &IdentityFilter,
    ctx: &V8Context,
    spill: &SpillStore,
) -> Result<(Vec<Item>, BTreeMap<String, usize>)> {
    let files = list_files_with_ext(dir, "parquet");
    if files.is_empty() {
        eprintln!("[ssp-v6] open_code_reasoning_2_python empty/missing at {:?}; skipping.", dir);
        return Ok((Vec::new(), BTreeMap::new()));
    }
    eprintln!("[ssp-v6] scanning OpenCodeReasoning-2 Python ({} parquet shards, pass_rate==1.0 & right)...", files.len());
    let scanned = AtomicUsize::new(0);
    let kept = AtomicUsize::new(0);

    let per_file: Vec<(Vec<Item>, BTreeMap<String, usize>)> = files
        .par_iter()
        .map(|path| {
            let mut local = Vec::new();
            let mut drops: BTreeMap<String, usize> = BTreeMap::new();
            let mut bump = |k: &str| *drops.entry(k.to_string()).or_insert(0) += 1;

            let f = match File::open(path) {
                Ok(x) => x,
                Err(_) => return (local, drops),
            };
            let builder = match ParquetRecordBatchReaderBuilder::try_new(f) {
                Ok(b) => b,
                Err(_) => {
                    bump("parquet_err");
                    return (local, drops);
                }
            };
            let reader = match builder.with_batch_size(512).build() {
                Ok(r) => r,
                Err(_) => {
                    bump("reader_err");
                    return (local, drops);
                }
            };
            for batch_res in reader {
                let Ok(batch) = batch_res else {
                    bump("batch_err");
                    continue;
                };
                let q_col = batch.column_by_name("question");
                let g_col = batch.column_by_name("r1_generation");
                let j_col = batch.column_by_name("judgement");
                let pr_col = batch.column_by_name("pass_rate");
                let ds_col = batch.column_by_name("dataset");
                let (Some(q_a), Some(g_a), Some(j_a), Some(pr_a)) = (q_col, g_col, j_col, pr_col) else {
                    bump("missing_cols");
                    continue;
                };
                for row in 0..batch.num_rows() {
                    scanned.fetch_add(1, Ordering::Relaxed);
                    let judge = str_val(j_a.as_ref(), row).unwrap_or("");
                    let pr = str_val(pr_a.as_ref(), row).unwrap_or("");
                    if judge != "right" || pr != "1.0" {
                        bump("not_pass1_right");
                        continue;
                    }
                    let (Some(raw_u), Some(raw_a)) = (str_val(q_a.as_ref(), row), str_val(g_a.as_ref(), row)) else {
                        bump("null_text");
                        continue;
                    };
                    let Some(close_idx) = raw_a.find("</think>") else {
                        bump("no_close_think");
                        continue;
                    };
                    let raw_rc = raw_a[..close_idx].trim_start();
                    let raw_rc = raw_rc.strip_prefix("<think>").unwrap_or(raw_rc);
                    let raw_ans = strip_answer_tags(&raw_a[close_idx + "</think>".len()..]);
                    let ds_name = ds_col
                        .and_then(|c| str_val(c.as_ref(), row))
                        .unwrap_or("ocr2");

                    if let Some(it) = process_think_compcode_candidate(
                        raw_u,
                        None,
                        None,
                        raw_rc,
                        &raw_ans,
                        format!("ocr2_pass1:{ds_name}"),
                        7,
                        1,
                        135,
                        14,
                        stage_is_32k,
                        seed ^ 0x0c82_1001,
                        decontam,
                        rlvr_val,
                        id_filter,
                        ctx,
                        spill,
                        &mut bump,
                    ) {
                        kept.fetch_add(1, Ordering::Relaxed);
                        local.push(it);
                    }
                }
            }
            (local, drops)
        })
        .collect();

    let mut out = Vec::new();
    let mut total_drops = BTreeMap::new();
    for (v, d) in per_file {
        out.extend(v);
        for (k, c) in d {
            *total_drops.entry(k).or_insert(0) += c;
        }
    }
    eprintln!(
        "[ssp-v6] finished OpenCodeReasoning-2 Python: scanned={} kept={} | drops={:?}",
        scanned.load(Ordering::Relaxed),
        out.len(),
        total_drops
    );
    Ok((out, total_drops))
}

/// 4. Byte-range parallel scanner for `nvidia/Nemotron-Cascade-SFT-Stage-2/code/code_*.jsonl`.
fn scan_nemotron_cascade_sft2(
    dir: &Path,
    stage_is_32k: bool,
    seed: u64,
    decontam: &V3DecontamIndex,
    rlvr_val: &RlvrValIndex,
    id_filter: &IdentityFilter,
    ctx: &V8Context,
    spill: &SpillStore,
) -> Result<(Vec<Item>, BTreeMap<String, usize>)> {
    let files = list_files_with_ext(dir, "jsonl");
    if files.is_empty() {
        eprintln!("[ssp-v6] Nemotron-Cascade-SFT2 dir empty/missing at {:?}; skipping.", dir);
        return Ok((Vec::new(), BTreeMap::new()));
    }
    let chunk_bytes: u64 = 256 * 1024 * 1024;
    let mut tasks: Vec<(PathBuf, u64, u64)> = Vec::new();
    let mut total_bytes: u64 = 0;
    for fp in &files {
        let len = fs::metadata(fp)?.len();
        total_bytes += len;
        let mut s = 0u64;
        while s < len {
            let e = (s + chunk_bytes).min(len);
            tasks.push((fp.clone(), s, e));
            s = e;
        }
    }
    eprintln!(
        "[ssp-v6] scanning Nemotron-Cascade-SFT2/code (DeepSeek-R1-0528): {} shards ({:.2} GiB across {} chunks)...",
        files.len(),
        total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        tasks.len()
    );
    let scanned = AtomicUsize::new(0);
    let kept = AtomicUsize::new(0);

    let per_chunk: Vec<(Vec<Item>, BTreeMap<String, usize>)> = tasks
        .par_iter()
        .map(|(path, start, end)| {
            let mut local = Vec::new();
            let mut drops: BTreeMap<String, usize> = BTreeMap::new();
            let mut bump = |k: &str| *drops.entry(k.to_string()).or_insert(0) += 1;

            let f = match File::open(path) {
                Ok(x) => x,
                Err(_) => return (local, drops),
            };
            let mut reader = BufReader::with_capacity(4 << 20, f);
            let mut pos = *start;
            if *start > 0 {
                if reader.seek(SeekFrom::Start(*start)).is_err() {
                    return (local, drops);
                }
                let mut skip_buf = Vec::new();
                match reader.read_until(b'\n', &mut skip_buf) {
                    Ok(n) if n > 0 => pos += n as u64,
                    _ => return (local, drops),
                }
            }

            let mut line_buf = Vec::with_capacity(96 * 1024);
            while pos < *end {
                line_buf.clear();
                let n = match reader.read_until(b'\n', &mut line_buf) {
                    Ok(0) => break,
                    Ok(n) => n,
                    Err(_) => {
                        bump("io_err");
                        break;
                    }
                };
                pos += n as u64;
                let line = match std::str::from_utf8(&line_buf) {
                    Ok(s) => s.trim(),
                    Err(_) => {
                        bump("utf8_err");
                        continue;
                    }
                };
                if line.is_empty() {
                    continue;
                }
                let sc = scanned.fetch_add(1, Ordering::Relaxed) + 1;
                if sc % 100_000 == 0 {
                    eprintln!("  [r1-0528] scanned={}k kept={}", sc / 1000, kept.load(Ordering::Relaxed));
                }
                let v: Value = match serde_json::from_str(line) {
                    Ok(x) => x,
                    Err(_) => {
                        bump("json_err");
                        continue;
                    }
                };
                let src_name = v.get("source").and_then(|x| x.as_str()).unwrap_or("unknown");
                let Some(msgs) = v.get("messages").and_then(|x| x.as_array()) else {
                    bump("no_msgs");
                    continue;
                };
                if msgs.len() != 2 {
                    bump("not_2turn");
                    continue;
                }
                if msgs[0].get("role").and_then(|x| x.as_str()) != Some("user")
                    || msgs[1].get("role").and_then(|x| x.as_str()) != Some("assistant")
                {
                    bump("bad_roles");
                    continue;
                }
                let raw_u = msgs[0].get("content").and_then(|x| x.as_str()).unwrap_or("");
                let raw_a = msgs[1].get("content").and_then(|x| x.as_str()).unwrap_or("");

                let Some(close_idx) = raw_a.find("</think>") else {
                    bump("no_close_think");
                    continue;
                };
                let raw_rc = raw_a[..close_idx].trim_start();
                let raw_rc = raw_rc.strip_prefix("<think>").unwrap_or(raw_rc);
                let raw_ans = strip_answer_tags(&raw_a[close_idx + "</think>".len()..]);

                if let Some(it) = process_think_compcode_candidate(
                    raw_u,
                    None,
                    None,
                    raw_rc,
                    &raw_ans,
                    format!("r1_0528:{src_name}"),
                    4,
                    2,
                    250,
                    usize::MAX,
                    stage_is_32k,
                    seed ^ 0x0528_cafe_0001,
                    decontam,
                    rlvr_val,
                    id_filter,
                    ctx,
                    spill,
                    &mut bump,
                ) {
                    kept.fetch_add(1, Ordering::Relaxed);
                    local.push(it);
                }
            }
            (local, drops)
        })
        .collect();

    let mut out = Vec::new();
    let mut total_drops = BTreeMap::new();
    for (v, d) in per_chunk {
        out.extend(v);
        for (k, c) in d {
            *total_drops.entry(k).or_insert(0) += c;
        }
    }
    eprintln!(
        "[ssp-v6] finished Nemotron-Cascade-SFT2 (R1-0528): scanned={} kept={} | drops={:?}",
        scanned.load(Ordering::Relaxed),
        out.len(),
        total_drops
    );
    Ok((out, total_drops))
}

/// 5. 24-core scanner for `open-r1/codeforces-cots`.
/// In `--stage 16k`, keeps A-J; in `--stage 32k`, keeps C-J Hard problems.
fn scan_codeforces_cots(
    dir: &Path,
    stage_is_32k: bool,
    seed: u64,
    decontam: &V3DecontamIndex,
    rlvr_val: &RlvrValIndex,
    id_filter: &IdentityFilter,
    ctx: &V8Context,
    spill: &SpillStore,
) -> Result<(Vec<Item>, BTreeMap<String, usize>)> {
    if !dir.is_dir() {
        eprintln!("[ssp-v6] codeforces_cots dir not found at {:?}; skipping.", dir);
        return Ok((Vec::new(), BTreeMap::new()));
    }
    let mut files: Vec<(String, PathBuf)> = Vec::new();
    for sub in ["solutions_py_decontaminated", "solutions_w_editorials_py_decontaminated"] {
        let sd = dir.join(sub);
        for p in list_files_with_ext(&sd, "parquet") {
            let tag = if sub.contains("editorials") { "cf_ed" } else { "cf_py" };
            files.push((tag.to_string(), p));
        }
    }
    files.sort_by(|a, b| a.1.cmp(&b.1));
    eprintln!("[ssp-v6] scanning codeforces_cots ({} parquet shards, stage_is_32k={})...", files.len(), stage_is_32k);
    let scanned = AtomicUsize::new(0);
    let kept = AtomicUsize::new(0);

    let per_file: Vec<(Vec<Item>, BTreeMap<String, usize>)> = files
        .par_iter()
        .map(|(tag, path)| {
            let mut local = Vec::new();
            let mut drops: BTreeMap<String, usize> = BTreeMap::new();
            let mut bump = |k: &str| *drops.entry(k.to_string()).or_insert(0) += 1;

            let f = match File::open(path) {
                Ok(x) => x,
                Err(_) => return (local, drops),
            };
            let builder = match ParquetRecordBatchReaderBuilder::try_new(f) {
                Ok(b) => b,
                Err(_) => {
                    bump("parquet_err");
                    return (local, drops);
                }
            };
            let reader = match builder.with_batch_size(512).build() {
                Ok(r) => r,
                Err(_) => {
                    bump("reader_err");
                    return (local, drops);
                }
            };
            for batch_res in reader {
                let Ok(batch) = batch_res else {
                    bump("batch_err");
                    continue;
                };
                let idx_col = batch.column_by_name("index");
                let fr_col = batch.column_by_name("finish_reason");
                let pr_col = batch.column_by_name("prompt");
                let gen_col = batch.column_by_name("generation");
                let (Some(idx_a), Some(fr_a), Some(pr_a), Some(gen_a)) = (idx_col, fr_col, pr_col, gen_col) else {
                    bump("missing_cols");
                    continue;
                };
                for r in 0..batch.num_rows() {
                    scanned.fetch_add(1, Ordering::Relaxed);
                    if str_val(fr_a.as_ref(), r) != Some("stop") {
                        bump("not_stop");
                        continue;
                    }
                    let prob_idx = str_val(idx_a.as_ref(), r).unwrap_or("").trim();
                    let first_ch = prob_idx.chars().next().unwrap_or('A').to_ascii_uppercase();
                    if stage_is_32k && !matches!(first_ch, 'C' | 'D' | 'E' | 'F' | 'G' | 'H' | 'I' | 'J') {
                        bump("easy_ab_skip_32k");
                        continue;
                    }
                    let (Some(raw_u), Some(raw_a)) = (str_val(pr_a.as_ref(), r), str_val(gen_a.as_ref(), r)) else {
                        bump("null_text");
                        continue;
                    };
                    let Some(close_idx) = raw_a.find("</think>") else {
                        bump("no_close_think");
                        continue;
                    };
                    let raw_rc = raw_a[..close_idx].trim_start();
                    let raw_rc = raw_rc.strip_prefix("<think>").unwrap_or(raw_rc);
                    let raw_ans = strip_answer_tags(&raw_a[close_idx + "</think>".len()..]);

                    if let Some(it) = process_think_compcode_candidate(
                        raw_u,
                        None,
                        None,
                        raw_rc,
                        &raw_ans,
                        format!("{tag}:{first_ch}"),
                        4,
                        2,
                        250,
                        usize::MAX,
                        stage_is_32k,
                        seed ^ 0xcf00_5123_0001,
                        decontam,
                        rlvr_val,
                        id_filter,
                        ctx,
                        spill,
                        &mut bump,
                    ) {
                        kept.fetch_add(1, Ordering::Relaxed);
                        local.push(it);
                    }
                }
            }
            (local, drops)
        })
        .collect();

    let mut out = Vec::new();
    let mut total_drops = BTreeMap::new();
    for (v, d) in per_file {
        out.extend(v);
        for (k, c) in d {
            *total_drops.entry(k).or_insert(0) += c;
        }
    }
    eprintln!(
        "[ssp-v6] finished codeforces_cots: scanned={} kept={} | drops={:?}",
        scanned.load(Ordering::Relaxed),
        out.len(),
        total_drops
    );
    Ok((out, total_drops))
}

/// 6. 48-chunk byte-range parallel scanner for `AM-Thinking-v1-Distilled/code.jsonl`.
fn scan_am_thinking_code(
    path: &Path,
    num_chunks: usize,
    stage_is_32k: bool,
    seed: u64,
    decontam: &V3DecontamIndex,
    rlvr_val: &RlvrValIndex,
    id_filter: &IdentityFilter,
    ctx: &V8Context,
    spill: &SpillStore,
) -> Result<(Vec<Item>, BTreeMap<String, usize>)> {
    if !path.is_file() {
        eprintln!("[ssp-v6] AM-Thinking file not found at {:?}; skipping.", path);
        return Ok((Vec::new(), BTreeMap::new()));
    }
    let file_len = fs::metadata(path)?.len();
    let n_chunks = num_chunks.max(1);
    let step = (file_len + n_chunks as u64 - 1) / n_chunks as u64;
    let ranges: Vec<(u64, u64)> = (0..n_chunks)
        .map(|i| {
            let s = i as u64 * step;
            let e = ((i as u64 + 1) * step).min(file_len);
            (s, e)
        })
        .filter(|(s, e)| s < e)
        .collect();

    eprintln!(
        "[ssp-v6] scanning AM-Thinking code.jsonl ({:.2} GiB across {} chunks)...",
        file_len as f64 / (1024.0 * 1024.0 * 1024.0),
        ranges.len()
    );
    let scanned = AtomicUsize::new(0);
    let kept = AtomicUsize::new(0);

    let per_chunk: Vec<(Vec<Item>, BTreeMap<String, usize>)> = ranges
        .par_iter()
        .map(|&(start, end)| {
            let mut local = Vec::new();
            let mut drops: BTreeMap<String, usize> = BTreeMap::new();
            let mut bump = |k: &str| *drops.entry(k.to_string()).or_insert(0) += 1;

            let f = match File::open(path) {
                Ok(x) => x,
                Err(_) => return (local, drops),
            };
            let mut reader = BufReader::with_capacity(4 << 20, f);
            let mut pos = start;
            if start > 0 {
                if reader.seek(SeekFrom::Start(start)).is_err() {
                    return (local, drops);
                }
                let mut skip_buf = Vec::new();
                match reader.read_until(b'\n', &mut skip_buf) {
                    Ok(n) if n > 0 => pos += n as u64,
                    _ => return (local, drops),
                }
            }

            let mut line_buf = Vec::with_capacity(64 * 1024);
            while pos < end {
                line_buf.clear();
                let n = match reader.read_until(b'\n', &mut line_buf) {
                    Ok(0) => break,
                    Ok(n) => n,
                    Err(_) => {
                        bump("io_err");
                        break;
                    }
                };
                pos += n as u64;
                let line = match std::str::from_utf8(&line_buf) {
                    Ok(s) => s.trim(),
                    Err(_) => {
                        bump("utf8_err");
                        continue;
                    }
                };
                if line.is_empty() {
                    continue;
                }
                let sc = scanned.fetch_add(1, Ordering::Relaxed) + 1;
                if sc % 100_000 == 0 {
                    eprintln!("  [am-thinking] scanned={}k kept={}", sc / 1000, kept.load(Ordering::Relaxed));
                }
                let v: Value = match serde_json::from_str(line) {
                    Ok(x) => x,
                    Err(_) => {
                        bump("json_err");
                        continue;
                    }
                };
                let Some(convs) = v.get("conversations").and_then(|x| x.as_array()) else {
                    bump("no_convs");
                    continue;
                };
                if convs.len() != 2 {
                    bump("not_2turn");
                    continue;
                }
                let f0 = convs[0].get("from").and_then(|x| x.as_str()).unwrap_or("");
                let f1 = convs[1].get("from").and_then(|x| x.as_str()).unwrap_or("");
                if !(matches!(f0, "human" | "user") && matches!(f1, "assistant" | "gpt")) {
                    bump("bad_roles");
                    continue;
                }
                let raw_u = convs[0].get("value").and_then(|x| x.as_str()).unwrap_or("");
                let raw_a = convs[1].get("value").and_then(|x| x.as_str()).unwrap_or("");

                let Some(close_idx) = raw_a.find("</think>") else {
                    bump("no_close_think");
                    continue;
                };
                let raw_rc = raw_a[..close_idx].trim_start();
                let raw_rc = raw_rc.strip_prefix("<think>").unwrap_or(raw_rc);
                let raw_ans = strip_answer_tags(&raw_a[close_idx + "</think>".len()..]);

                if let Some(it) = process_think_compcode_candidate(
                    raw_u,
                    None,
                    None,
                    raw_rc,
                    &raw_ans,
                    "am_thinking:code".into(),
                    1,
                    2,
                    250,
                    usize::MAX,
                    stage_is_32k,
                    seed ^ 0x414d_5448_0001,
                    decontam,
                    rlvr_val,
                    id_filter,
                    ctx,
                    spill,
                    &mut bump,
                ) {
                    kept.fetch_add(1, Ordering::Relaxed);
                    local.push(it);
                }
            }
            (local, drops)
        })
        .collect();

    let mut out = Vec::new();
    let mut total_drops = BTreeMap::new();
    for (v, d) in per_chunk {
        out.extend(v);
        for (k, c) in d {
            *total_drops.entry(k).or_insert(0) += c;
        }
    }
    eprintln!(
        "[ssp-v6] finished AM-Thinking code.jsonl: scanned={} kept={} | drops={:?}",
        scanned.load(Ordering::Relaxed),
        out.len(),
        total_drops
    );
    Ok((out, total_drops))
}

/// 7a. 24-core scanner for `openbmb/UltraData-SFT-2605` `think/Code`.
fn scan_ultradata_think_code(
    dir: &Path,
    stage_is_32k: bool,
    seed: u64,
    decontam: &V3DecontamIndex,
    rlvr_val: &RlvrValIndex,
    id_filter: &IdentityFilter,
    ctx: &V8Context,
    spill: &SpillStore,
) -> Result<(Vec<Item>, BTreeMap<String, usize>)> {
    let files = list_files_with_ext(dir, "jsonl");
    eprintln!("[ssp-v6] scanning UltraData think/Code: {} shards...", files.len());
    let scanned = AtomicUsize::new(0);
    let kept = AtomicUsize::new(0);

    let per_shard: Vec<(Vec<Item>, BTreeMap<String, usize>)> = files
        .par_iter()
        .map(|path| {
            let mut local = Vec::new();
            let mut drops: BTreeMap<String, usize> = BTreeMap::new();
            let mut bump = |k: &str| *drops.entry(k.to_string()).or_insert(0) += 1;

            let f = match File::open(path) {
                Ok(x) => x,
                Err(_) => return (local, drops),
            };
            let reader = BufReader::with_capacity(4 << 20, f);
            for line_res in reader.lines() {
                let line = match line_res {
                    Ok(l) => l,
                    Err(_) => {
                        bump("io_err");
                        continue;
                    }
                };
                if line.trim().is_empty() {
                    continue;
                }
                let sc = scanned.fetch_add(1, Ordering::Relaxed) + 1;
                if sc % 100_000 == 0 {
                    eprintln!("  [ud-think] scanned={}k kept={}", sc / 1000, kept.load(Ordering::Relaxed));
                }
                let v: Value = match serde_json::from_str(&line) {
                    Ok(x) => x,
                    Err(_) => {
                        bump("json_err");
                        continue;
                    }
                };
                let src_name = v.get("source").and_then(|x| x.as_str()).unwrap_or("unknown");
                if !matches!(
                    src_name,
                    "OpenCodeReasoning"
                        | "OpenCodeReasoning-2"
                        | "rStar-Coder"
                        | "KodCode-V1-SFT"
                        | "AM-Thinking-v1"
                        | "OpenCodeInstruct-Reasoning"
                ) {
                    bump("non_compcode_source");
                    continue;
                }
                let Some(msgs) = v.get("messages").and_then(|x| x.as_array()) else {
                    bump("no_msgs");
                    continue;
                };
                if msgs.len() != 2 {
                    bump("not_2turn");
                    continue;
                }
                if msgs[0].get("role").and_then(|x| x.as_str()) != Some("user")
                    || msgs[1].get("role").and_then(|x| x.as_str()) != Some("assistant")
                {
                    bump("bad_roles");
                    continue;
                }
                let raw_u = msgs[0].get("content").and_then(|x| x.as_str()).unwrap_or("");
                let raw_a = msgs[1].get("content").and_then(|x| x.as_str()).unwrap_or("");
                let raw_rc = msgs[1].get("reasoning_content").and_then(|x| x.as_str()).unwrap_or("");

                if let Some(it) = process_think_compcode_candidate(
                    raw_u,
                    None,
                    None,
                    raw_rc,
                    raw_a,
                    format!("ud_think:{src_name}"),
                    2,
                    2,
                    250,
                    usize::MAX,
                    stage_is_32k,
                    seed,
                    decontam,
                    rlvr_val,
                    id_filter,
                    ctx,
                    spill,
                    &mut bump,
                ) {
                    kept.fetch_add(1, Ordering::Relaxed);
                    local.push(it);
                }
            }
            (local, drops)
        })
        .collect();

    let mut out = Vec::new();
    let mut total_drops = BTreeMap::new();
    for (v, d) in per_shard {
        out.extend(v);
        for (k, c) in d {
            *total_drops.entry(k).or_insert(0) += c;
        }
    }
    eprintln!(
        "[ssp-v6] finished UltraData think/Code: scanned={} kept={} | drops={:?}",
        scanned.load(Ordering::Relaxed),
        out.len(),
        total_drops
    );
    Ok((out, total_drops))
}

/// 7b. 24-core scanner for `openbmb/UltraData-SFT-2605` `no_think/Code`.
fn scan_ultradata_nothink_code(
    dir: &Path,
    seed: u64,
    decontam: &V3DecontamIndex,
    rlvr_val: &RlvrValIndex,
    id_filter: &IdentityFilter,
    ctx: &V8Context,
    spill: &SpillStore,
) -> Result<(Vec<Item>, BTreeMap<String, usize>)> {
    let files = list_files_with_ext(dir, "jsonl");
    eprintln!("[ssp-v6] scanning UltraData no_think/Code: {} shards...", files.len());
    let per_shard: Vec<(Vec<Item>, BTreeMap<String, usize>)> = files
        .par_iter()
        .map(|path| {
            let mut local = Vec::new();
            let mut drops: BTreeMap<String, usize> = BTreeMap::new();
            let mut bump = |k: &str| *drops.entry(k.to_string()).or_insert(0) += 1;
            let f = match File::open(path) {
                Ok(x) => x,
                Err(_) => return (local, drops),
            };
            let reader = BufReader::with_capacity(2 << 20, f);
            for line_res in reader.lines() {
                let Ok(line) = line_res else { bump("io_err"); continue; };
                if line.trim().is_empty() { continue; }
                let Ok(v) = serde_json::from_str::<Value>(&line) else { bump("json_err"); continue; };
                let src_name = v.get("source").and_then(|x| x.as_str()).unwrap_or("unknown");
                let is_core = matches!(
                    src_name,
                    "OpenCodeReasoning" | "OpenCodeReasoning-2" | "rStar-Coder" | "KodCode-V1-SFT" | "AM-Thinking-v1"
                );
                let Some(msgs) = v.get("messages").and_then(|x| x.as_array()) else { bump("no_msgs"); continue; };
                if msgs.len() != 2 { continue; }
                if msgs[0].get("role").and_then(|x| x.as_str()) != Some("user")
                    || msgs[1].get("role").and_then(|x| x.as_str()) != Some("assistant")
                {
                    continue;
                }
                let u = sanitize_ultradata_turn(msgs[0].get("content").and_then(|x| x.as_str()).unwrap_or(""));
                let ans = strip_leading_empty_think(msgs[1].get("content").and_then(|x| x.as_str()).unwrap_or(""));
                if u.len() < 32 || ans.len() < 20 || ans.len() > 20_000 { bump("len_bounds"); continue; }
                if has_malformed_think_tag(&ans)
                    || has_special_token_or_corrupt(&u)
                    || has_special_token_or_corrupt(&ans)
                    || has_nothink_dangling_ref(&ans)
                {
                    bump("corrupt"); continue;
                }
                if non_py_prompt_ac().is_match(&u) { bump("non_py_prompt"); continue; }
                if !is_valid_python_solution(&ans)
                    || has_non_python_fence(&ans, true)
                    || has_code_stub_placeholder(&ans)
                    || cheat_table_ac().is_match(&ans)
                {
                    bump("bad_code"); continue;
                }
                if has_image_or_diagram_dep(&u, false)
                    || has_editorial_leak(&ans)
                    || has_refusal_or_missing_ctx(&ans)
                    || has_unrequested_cjk_leak(&u, &ans)
                    || has_content_repetition(&ans)
                {
                    bump("noise"); continue;
                }
                if id_filter.is_contaminated(&u, false) || id_filter.is_contaminated(&ans, false) {
                    bump("identity"); continue;
                }
                if decontam.is_contaminated(&u, None) || decontam.is_contaminated(&ans, None) || rlvr_val.hits(&u) {
                    bump("holdout_decontam"); continue;
                }
                let problem_hash = prob_hash_from_text(&u);
                let prior_s1 = ctx.s1_prob_counts.get(&problem_hash).copied().unwrap_or(0);
                if prior_s1 >= ctx.global_max_per_prob { bump("prior_s1_cap"); continue; }
                let code_blk = audit::extract_last_python_code(&ans);
                if code_blk.trim().is_empty() { bump("bad_code"); continue; }
                if !hygiene_ok(&u, &code_blk) { bump("interactive"); continue; }
                let Some((is_fn, sys_opt, final_user, final_ans, is_strict_cc)) =
                    classify_and_format_compcode(&u, &ans, problem_hash, !is_core)
                else {
                    bump("not_compcode_iface"); continue;
                };
                if decontam.is_contaminated(&final_user, None)
                    || decontam.is_contaminated(&final_ans, None)
                    || rlvr_val.hits(&final_user)
                {
                    bump("holdout_decontam"); continue;
                }
                let ph_hex = format!("{:016x}", problem_hash);
                let (diff_tier, cf_rating, _) = ctx.oracle.full_match(body_v8(&final_user), &ph_hex);
                if cf_rating >= 2500 || diff_tier == 5 { bump("too_hard_cf2500_or_vh"); continue; }
                let (convs, payload) = make_simple_payload(sys_opt, &final_user, &final_ans, None);
                let sha256 = sha256_bytes(payload.as_bytes());
                if ctx.wasi_fail.contains(&sha256) { bump("wasi_cached_fail"); continue; }
                let wasi_verified = ctx.wasi_pass.contains(&sha256);
                // Empirical WASI audit showed unverified ud_nothink:OpenCodeReasoning(-2) passes only 38-39%!
                if matches!(src_name, "OpenCodeReasoning" | "OpenCodeReasoning-2") && !wasi_verified {
                    bump("unverified_nothink_ocr");
                    continue;
                }
                let (tokens, _) = count_conv_tokens(&convs);
                if tokens < 48 || tokens > 4_096 { bump("tok_bounds"); continue; }
                let is_good_nothink = matches!(
                    src_name,
                    "rStar-Coder" | "KodCode-V1-SFT" | "AM-Thinking-v1" | "OpenCodeInstruct"
                ) || wasi_verified;
                let lane = if is_good_nothink && is_strict_cc {
                    if is_fn { "compcode_nothink_fn" } else { "compcode_nothink_stdio" }
                } else {
                    "python_general_code"
                };
                let src_tag = format!("ud_nothink:{src_name}");
                let quality_tier = source_quality_tier(&src_tag, wasi_verified);
                let seen_tier = if ctx.s1_sha256.contains(&sha256) { 1 } else { 0 };
                let payload_hash = sha64(payload.as_bytes());
                let priority = seeded_pri(seed, problem_hash, payload_hash);
                let (id, payload_off, payload_len) = spill.store(&payload, true, is_core && is_strict_cc, &final_ans);
                local.push(Item {
                    id,
                    lane: lane.into(),
                    source: src_tag,
                    teacher: 2,
                    thinking: false,
                    is_fn,
                    is_anchor: false,
                    needs_ast: true,
                    tokens,
                    reasoning_tokens: 0,
                    hesit_x100: 0,
                    quality_tier,
                    seen_tier,
                    diff_tier,
                    cf_rating,
                    restarts: 0,
                    u5_tail_x10000: 10000,
                    wasi_verified,
                    prior_s1,
                    sha256,
                    problem_hash,
                    payload_hash,
                    priority,
                    payload_off,
                    payload_len,
                });
            }
            (local, drops)
        })
        .collect();

    let mut out = Vec::new();
    let mut total_drops = BTreeMap::new();
    for (v, d) in per_shard {
        out.extend(v);
        for (k, c) in d {
            *total_drops.entry(k).or_insert(0) += c;
        }
    }
    eprintln!("[ssp-v6] finished UltraData no_think/Code: kept={} | drops={:?}", out.len(), total_drops);
    Ok((out, total_drops))
}

/// 8. Certified 0/0/0/0 WASI-verified RLVR + audited SDPO traces (ZERO Muse synthetic).
fn scan_onpolicy_verified(
    paths: &[PathBuf],
    stage_is_32k: bool,
    seed: u64,
    decontam: &V3DecontamIndex,
    rlvr_val: &RlvrValIndex,
    id_filter: &IdentityFilter,
    ctx: &V8Context,
    spill: &SpillStore,
) -> Result<(Vec<Item>, BTreeMap<String, usize>)> {
    let mut lines_all: Vec<(String, String)> = Vec::new();
    for p in paths {
        if !p.is_file() {
            eprintln!("[ssp-v6] on-policy file not present (skipping): {:?}", p);
            continue;
        }
        let p_low = p.to_string_lossy().to_lowercase();
        if p_low.contains("muse_glimmer") {
            eprintln!("[ssp-v6] RED LINE GUARD: refusing synthetic file {:?}", p);
            continue;
        }
        let tag = p
            .parent()
            .and_then(|x| x.file_name())
            .and_then(|x| x.to_str())
            .unwrap_or("onpolicy")
            .to_string();
        let f = File::open(p)?;
        for ln in BufReader::with_capacity(4 << 20, f).lines() {
            let ln = ln?;
            if !ln.trim().is_empty() {
                lines_all.push((tag.clone(), ln));
            }
        }
    }
    eprintln!("[ssp-v6] scanning {} certified WASI-verified RLVR/SDPO traces...", lines_all.len());

    let max_toks = if stage_is_32k { 32_300 } else { 16_150 };
    let results: Vec<(Option<Item>, Option<&'static str>)> = lines_all
        .par_iter()
        .map(|(tag, ln)| {
            let Ok(v) = serde_json::from_str::<Value>(ln) else { return (None, Some("json_err")); };
            let Some(convs) = v.get("conversations").and_then(|x| x.as_array()) else {
                return (None, Some("no_convs"));
            };
            let mut sys_s = String::new();
            let mut u_s = String::new();
            let mut a_s = String::new();
            let mut rc_s = String::new();
            for m in convs {
                match m.get("role").and_then(|x| x.as_str()).unwrap_or("") {
                    "system" => if let Some(c) = m.get("content").and_then(|x| x.as_str()) { sys_s = c.to_string(); },
                    "user" => if let Some(c) = m.get("content").and_then(|x| x.as_str()) { u_s = c.to_string(); },
                    "assistant" => {
                        if let Some(c) = m.get("content").and_then(|x| x.as_str()) { a_s = c.to_string(); }
                        if let Some(rc) = m.get("reasoning_content").and_then(|x| x.as_str()) { rc_s = rc.to_string(); }
                    }
                    _ => {}
                }
            }
            let u = sanitize_crlf(&u_s);
            let ans = strip_leading_empty_think(&a_s);
            let rc = sanitize_crlf(&rc_s);
            let thinking = !rc.trim().is_empty();
            if u.len() < 40 || ans.len() < 20 { return (None, Some("too_short")); }
            if has_malformed_think_tag(&rc)
                || has_malformed_think_tag(&ans)
                || has_special_token_or_corrupt(&u)
                || has_special_token_or_corrupt(&rc)
                || has_special_token_or_corrupt(&ans)
            {
                return (None, Some("corrupt"));
            }
            if has_non_python_fence(&ans, true)
                || has_unclosed_code_fence(&ans)
                || has_code_stub_placeholder(&ans)
            {
                return (None, Some("bad_code"));
            }
            if id_filter.is_contaminated(&u, false)
                || id_filter.is_contaminated(&rc, false)
                || id_filter.is_contaminated(&ans, false)
            {
                return (None, Some("identity"));
            }
            if decontam.is_contaminated(&u, None)
                || decontam.is_contaminated(&rc, None)
                || decontam.is_contaminated(&ans, None)
                || rlvr_val.hits(&u)
            {
                return (None, Some("holdout_decontam"));
            }
            let problem_hash = prob_hash_from_text(&u);
            let prior_s1 = ctx.s1_prob_counts.get(&problem_hash).copied().unwrap_or(0);
            if prior_s1 >= ctx.global_max_per_prob { return (None, Some("prior_s1_cap")); }
            let code_blk = audit::extract_last_python_code(&ans);
            if code_blk.trim().is_empty() { return (None, Some("bad_code")); }
            if !hygiene_ok(&u, &code_blk) { return (None, Some("interactive")); }
            let mut hx = 0u32;
            let mut restarts = 0usize;
            let mut u5_tail_x10000 = 10000u16;
            if thinking {
                if rc.len() < 120 { return (None, Some("short_rc")); }
                hx = hesit_x100(&rc);
                if hx > 250 { return (None, Some("hesit_gt_250")); }
                restarts = audit::restart_pivot_ac().find_iter(&rc).count();
                if restarts > 30 { return (None, Some("restart_gt_limit")); }
                let words = audit::tokenize_digit_norm_words(&rc);
                let u5_f = audit::digit_norm_u5(&words[words.len().saturating_sub(1024)..]);
                u5_tail_x10000 = (10000.0 * u5_f).floor().clamp(0.0, 10000.0) as u16;
                if u5_tail_x10000 < 7500 { return (None, Some("tail_u5_lt_075")); }
                if check_reasoning_quality(&rc, true).is_err() { return (None, Some("rep_loop")); }
                if let Some(reason) = has_extra_cot_loop(&rc, usize::MAX) { return (None, Some(reason)); }
            }
            let ph_hex = format!("{:016x}", problem_hash);
            let (diff_tier, cf_rating, _) = ctx.oracle.full_match(body_v8(&u), &ph_hex);
            if cf_rating >= 2500 || diff_tier == 5 { return (None, Some("too_hard_cf2500_or_vh")); }
            let sys_opt = if sys_s.trim().is_empty() { None } else { Some(sys_s.as_str()) };
            let (out_convs, payload) = make_simple_payload(sys_opt, &u, &ans, if thinking { Some(&rc) } else { None });
            let sha256 = sha256_bytes(payload.as_bytes());
            if ctx.wasi_fail.contains(&sha256) { return (None, Some("wasi_cached_fail")); }
            let (tokens, rc_toks) = count_conv_tokens(&out_convs);
            if tokens < 48 || tokens > max_toks || rc_toks > 26_000 {
                return (None, Some("tok_bounds"));
            }
            if thinking && restarts > restart_limit(rc_toks) { return (None, Some("restart_gt_limit")); }
            if thinking && rc_toks > 4_500 && diff_tier == 1 { return (None, Some("long_easy")); }
            let diff = v.get("difficulty").and_then(|x| x.as_str()).unwrap_or("unknown");
            if thinking && stage_is_32k && (diff == "easy" || (diff != "hard" && diff != "medium" && rc_toks < 250)) {
                return (None, Some("easy_skip_32k"));
            }
            let is_fn = v.get("is_fn_call").and_then(|x| x.as_bool()).unwrap_or_else(|| {
                detect_fn_starter(&u, None, &ans) || u.contains("class Solution")
            });
            let src = v
                .get("source")
                .and_then(|x| x.as_str())
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("onpolicy:{tag}:{diff}"));
            let seen_tier = if ctx.s1_sha256.contains(&sha256) { 1 } else { 0 };
            let payload_hash = sha64(payload.as_bytes());
            let priority = seeded_pri(seed ^ 0x0901_cafe, problem_hash, payload_hash);
            let (id, payload_off, payload_len) = spill.store(&payload, true, true, &ans);
            let out_lane = if thinking {
                "onpolicy_verified_rlvr_sdpo"
            } else if is_fn {
                "compcode_nothink_fn"
            } else {
                "compcode_nothink_stdio"
            };
            (
                Some(Item {
                    id,
                    lane: out_lane.into(),
                    source: src,
                    teacher: 0,
                    thinking,
                    is_fn,
                    is_anchor: false,
                    needs_ast: true,
                    tokens,
                    reasoning_tokens: rc_toks,
                    hesit_x100: hx,
                    quality_tier: 0,
                    seen_tier,
                    diff_tier,
                    cf_rating,
                    restarts: restarts.min(u16::MAX as usize) as u16,
                    u5_tail_x10000,
                    wasi_verified: true,
                    prior_s1,
                    sha256,
                    problem_hash,
                    payload_hash,
                    priority,
                    payload_off,
                    payload_len,
                }),
                None,
            )
        })
        .collect();

    let mut out = Vec::new();
    let mut drops = BTreeMap::new();
    for (it_opt, d_opt) in results {
        if let Some(it) = it_opt { out.push(it); }
        if let Some(d) = d_opt { *drops.entry(d.to_string()).or_insert(0) += 1; }
    }
    eprintln!("[ssp-v6] finished certified on-policy RLVR/SDPO: kept={} | drops={:?}", out.len(), drops);
    Ok((out, drops))
}

/// 8b. 100%-WASI-preverified reference solutions from `instinctv3_rlvr_v4/code_train_preverified.jsonl`
/// as verified `compcode_nothink` (`fn` + `stdio`) rows (quality_tier=0, 100% unseen in Stage 1).
fn scan_rlvr_preverified_nothink(
    path: &Path,
    seed: u64,
    decontam: &V3DecontamIndex,
    rlvr_val: &RlvrValIndex,
    id_filter: &IdentityFilter,
    ctx: &V8Context,
    spill: &SpillStore,
) -> Result<(Vec<Item>, BTreeMap<String, usize>)> {
    if !path.is_file() {
        eprintln!("[ssp-v8] rlvr_v4 preverified not found at {:?}; skipping.", path);
        return Ok((Vec::new(), BTreeMap::new()));
    }
    let lines: Vec<String> = BufReader::with_capacity(4 << 20, File::open(path)?)
        .lines()
        .collect::<std::io::Result<Vec<_>>>()?;
    eprintln!("[ssp-v8] scanning {} WASI-preverified RLVR v4 ref_solutions for nothink...", lines.len());

    let results: Vec<(Option<Item>, Option<&'static str>)> = lines
        .par_iter()
        .map(|ln| {
            if ln.trim().is_empty() {
                return (None, None);
            }
            let Ok(v) = serde_json::from_str::<Value>(ln) else {
                return (None, Some("json_err"));
            };
            if v.get("wasi_preverified").and_then(|x| x.as_bool()) != Some(true) {
                return (None, Some("not_preverified"));
            }
            let raw_u = v.get("user_prompt").and_then(|x| x.as_str()).unwrap_or("");
            let sys_s = v.get("system_prompt").and_then(|x| x.as_str()).unwrap_or("");
            let ref_sol = v.get("ref_solution").and_then(|x| x.as_str()).unwrap_or("").trim();
            if raw_u.len() < 40 || ref_sol.len() < 15 || ref_sol.len() > 20_000 {
                return (None, Some("len_bounds"));
            }
            let u = sanitize_crlf(raw_u);
            let ans = format!("```python\n{}\n```", sanitize_crlf(ref_sol));
            if has_malformed_think_tag(&ans)
                || has_special_token_or_corrupt(&u)
                || has_special_token_or_corrupt(&ans)
            {
                return (None, Some("corrupt"));
            }
            if !hygiene_ok(&u, ref_sol) {
                return (None, Some("interactive"));
            }
            if id_filter.is_contaminated(&u, false) || id_filter.is_contaminated(&ans, false) {
                return (None, Some("identity"));
            }
            if decontam.is_contaminated(&u, None)
                || decontam.is_contaminated(&ans, None)
                || rlvr_val.hits(&u)
            {
                return (None, Some("holdout_decontam"));
            }
            let problem_hash = prob_hash_from_text(&u);
            let prior_s1 = ctx.s1_prob_counts.get(&problem_hash).copied().unwrap_or(0);
            if prior_s1 >= ctx.global_max_per_prob {
                return (None, Some("prior_s1_cap"));
            }
            let ph_hex = format!("{:016x}", problem_hash);
            let (diff_tier, cf_rating, _) = ctx.oracle.full_match(body_v8(&u), &ph_hex);
            if cf_rating >= 2500 || diff_tier == 5 {
                return (None, Some("too_hard_cf2500_or_vh"));
            }
            let sys_opt = if sys_s.trim().is_empty() { Some(LCB_SYSTEM_PROMPT) } else { Some(sys_s) };
            let (convs, payload) = make_simple_payload(sys_opt, &u, &ans, None);
            let sha256 = sha256_bytes(payload.as_bytes());
            if ctx.wasi_fail.contains(&sha256) {
                return (None, Some("wasi_cached_fail"));
            }
            let (tokens, _) = count_conv_tokens(&convs);
            if tokens < 48 || tokens > 4_096 {
                return (None, Some("tok_bounds"));
            }
            let is_fn = v.get("is_fn_call").and_then(|x| x.as_bool()).unwrap_or(false);
            let lane = if is_fn { "compcode_nothink_fn" } else { "compcode_nothink_stdio" };
            let plat = v.get("platform").and_then(|x| x.as_str()).unwrap_or("rlvr");
            let seen_tier = if ctx.s1_sha256.contains(&sha256) { 1 } else { 0 };
            let payload_hash = sha64(payload.as_bytes());
            let priority = seeded_pri(seed ^ 0x41a4_0004, problem_hash, payload_hash);
            let (id, payload_off, payload_len) = spill.store(&payload, true, true, &ans);
            (
                Some(Item {
                    id,
                    lane: lane.into(),
                    source: format!("rlvr_v4_preverified:{plat}"),
                    teacher: 0,
                    thinking: false,
                    is_fn,
                    is_anchor: false,
                    needs_ast: true,
                    tokens,
                    reasoning_tokens: 0,
                    hesit_x100: 0,
                    quality_tier: 0,
                    seen_tier,
                    diff_tier,
                    cf_rating,
                    restarts: 0,
                    u5_tail_x10000: 10000,
                    wasi_verified: true,
                    prior_s1,
                    sha256,
                    problem_hash,
                    payload_hash,
                    priority,
                    payload_off,
                    payload_len,
                }),
                None,
            )
        })
        .collect();

    let mut out = Vec::new();
    let mut drops = BTreeMap::new();
    for (it_opt, d_opt) in results {
        if let Some(it) = it_opt { out.push(it); }
        if let Some(d) = d_opt { *drops.entry(d.to_string()).or_insert(0) += 1; }
    }
    eprintln!("[ssp-v8] finished RLVR v4 preverified nothink: kept={} | drops={:?}", out.len(), drops);
    Ok((out, drops))
}

/// 9. Lean general/math/tool/ZH/EN/debug/V3-identity anchors from `instinctv3_sft_s1`.
fn scan_s1_anchors(
    dir: &Path,
    seed: u64,
    decontam: &V3DecontamIndex,
    rlvr_val: &RlvrValIndex,
    id_filter: &IdentityFilter,
    ctx: &V8Context,
    spill: &SpillStore,
) -> Result<(Vec<Item>, BTreeMap<String, usize>)> {
    let jdir = dir.join("train_jsonl");
    let pdir = dir.join("provenance");
    if !jdir.exists() || !pdir.exists() {
        return Ok((Vec::new(), BTreeMap::new()));
    }
    let jfiles = list_files_with_ext(&jdir, "jsonl");
    let pairs: Vec<(PathBuf, PathBuf)> = jfiles
        .into_iter()
        .filter_map(|jp| {
            let pp = pdir.join(jp.file_name()?);
            if pp.is_file() { Some((jp, pp)) } else { None }
        })
        .collect();
    eprintln!("[ssp-v6] scanning s1 lean anchors ({} paired shards)...", pairs.len());

    let per_shard: Vec<(Vec<Item>, BTreeMap<String, usize>)> = pairs
        .par_iter()
        .map(|(jp, pp)| {
            let mut items = Vec::new();
            let mut drops: BTreeMap<String, usize> = BTreeMap::new();
            let mut bump = |k: &str| *drops.entry(k.to_string()).or_insert(0) += 1;
            let Ok(jf) = File::open(jp) else { return (items, drops); };
            let Ok(pf) = File::open(pp) else { return (items, drops); };
            let mut jlines = BufReader::with_capacity(2 << 20, jf).lines();
            let mut plines = BufReader::with_capacity(2 << 20, pf).lines();

            while let (Some(Ok(jl)), Some(Ok(pl))) = (jlines.next(), plines.next()) {
                let Ok(pv) = serde_json::from_str::<Value>(&pl) else { continue; };
                let raw_lane = pv.get("lane").and_then(|x| x.as_str()).unwrap_or("");
                let raw_src = pv.get("source").and_then(|x| x.as_str()).unwrap_or("");
                let keep = matches!(
                    raw_lane,
                    "identity_instinct"
                        | "compcode_debug_and_trace"
                        | "python_general_code"
                        | "python_code_replay"
                        | "math_reasoning_combo"
                        | "math_think"
                        | "en_stem_and_if"
                        | "zh_bilingual"
                        | "tool_calling"
                );
                if !keep {
                    bump("excluded_old_compcode_lane");
                    continue;
                }
                let Ok(jv) = serde_json::from_str::<Value>(&jl) else { continue; };
                let Some(convs) = jv.get("conversations").and_then(|x| x.as_array()) else { continue; };
                let mut u_txt = String::new();
                let mut a_txt = String::new();
                let mut rc_txt = String::new();
                for m in convs {
                    let r = m.get("role").and_then(|x| x.as_str()).unwrap_or("");
                    if r == "user" {
                        if let Some(c) = m.get("content").and_then(|x| x.as_str()) { u_txt.push_str(c); u_txt.push('\n'); }
                    } else if r == "assistant" {
                        if let Some(c) = m.get("content").and_then(|x| x.as_str()) { a_txt.push_str(c); a_txt.push('\n'); }
                        if let Some(rc) = m.get("reasoning_content").and_then(|x| x.as_str()) { rc_txt.push_str(rc); rc_txt.push('\n'); }
                    }
                }
                let is_anchor = raw_lane == "identity_instinct";
                if !is_anchor {
                    if decontam.is_contaminated(&u_txt, None)
                        || decontam.is_contaminated(&a_txt, None)
                        || decontam.is_contaminated(&rc_txt, None)
                        || rlvr_val.hits(&u_txt)
                    {
                        bump("decontam");
                        continue;
                    }
                    if id_filter.is_contaminated(&u_txt, false)
                        || id_filter.is_contaminated(&a_txt, false)
                        || id_filter.is_contaminated(&rc_txt, false)
                    {
                        bump("identity");
                        continue;
                    }
                }
                let rc_trim = rc_txt.trim();
                let thinking = !rc_trim.is_empty();
                let tokens = pv.get("tokens").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                let reasoning_tokens = pv.get("reasoning_tokens").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                if tokens == 0 || tokens > 15_800 { continue; }
                let mut hx = 0u32;
                let mut restarts = 0usize;
                let mut u5_tail_x10000 = 10000u16;
                if thinking {
                    if !is_anchor && reasoning_tokens > 2_500 { bump("anchor_overlength"); continue; }
                    hx = hesit_x100(rc_trim);
                    if hx > 200 { bump("hesit"); continue; }
                    restarts = audit::restart_pivot_ac().find_iter(rc_trim).count();
                    if restarts > 8 { bump("anchor_restarts"); continue; }
                    let words = audit::tokenize_digit_norm_words(rc_trim);
                    let u5_f = audit::digit_norm_u5(&words[words.len().saturating_sub(1024)..]);
                    u5_tail_x10000 = (10000.0 * u5_f).floor().clamp(0.0, 10000.0) as u16;
                    if u5_tail_x10000 < 7500 { bump("anchor_tail"); continue; }
                    if !is_anchor {
                        if check_reasoning_quality(rc_trim, true).is_err() { bump("rep"); continue; }
                        if let Some(r) = has_extra_cot_loop(rc_trim, usize::MAX) { bump(r); continue; }
                    }
                }
                let mapped_lane = match raw_lane {
                    "identity_instinct" => "identity_instinct",
                    "compcode_debug_and_trace" => "compcode_debug_and_trace",
                    "python_general_code" | "python_code_replay" => "python_general_code",
                    "math_reasoning_combo" | "math_think" => "math_reasoning_combo",
                    "en_stem_and_if" => "en_stem_and_if",
                    "zh_bilingual" => "zh_bilingual",
                    "tool_calling" => {
                        if thinking && reasoning_tokens > 2_048 { bump("tool_trim"); continue; }
                        "tool_calling"
                    }
                    _ => continue,
                };
                let is_debug = mapped_lane == "compcode_debug_and_trace";
                if is_debug {
                    let code_blk = audit::extract_last_python_code(&a_txt);
                    if code_blk.trim().is_empty() || !hygiene_ok(&u_txt, &code_blk) {
                        bump("debug_hygiene");
                        continue;
                    }
                }
                let is_fn = pv.get("is_fn").and_then(|x| x.as_bool()).unwrap_or(false);
                let payload = jl.trim().to_string();
                let sha256 = sha256_bytes(payload.as_bytes());
                let seen_tier = if ctx.s1_sha256.contains(&sha256) { 1 } else { 0 };
                let payload_hash = sha64(payload.as_bytes());
                let problem_hash = prob_hash_from_text(&u_txt);
                let prior_s1 = ctx.s1_prob_counts.get(&problem_hash).copied().unwrap_or(0);
                if is_debug && prior_s1 >= ctx.global_max_per_prob {
                    bump("prior_s1_cap");
                    continue;
                }
                let priority = seeded_pri(seed, problem_hash, payload_hash);
                let (id, payload_off, payload_len) = spill.store(&payload, is_debug, is_debug, if is_debug { &a_txt } else { "" });
                items.push(Item {
                    id,
                    lane: mapped_lane.into(),
                    source: format!("s1:{raw_src}"),
                    teacher: 3,
                    thinking,
                    is_fn,
                    is_anchor,
                    needs_ast: is_debug,
                    tokens,
                    reasoning_tokens,
                    hesit_x100: hx,
                    quality_tier: 0,
                    seen_tier,
                    diff_tier: 0,
                    cf_rating: 0,
                    restarts: restarts.min(u16::MAX as usize) as u16,
                    u5_tail_x10000,
                    wasi_verified: false,
                    prior_s1,
                    sha256,
                    problem_hash,
                    payload_hash,
                    priority,
                    payload_off,
                    payload_len,
                });
            }
            (items, drops)
        })
        .collect();

    let mut out = Vec::new();
    let mut total_drops = BTreeMap::new();
    for (v, d) in per_shard {
        out.extend(v);
        for (k, c) in d {
            *total_drops.entry(k).or_insert(0) += c;
        }
    }
    eprintln!("[ssp-v6] finished s1 anchors: kept={}", out.len());
    Ok((out, total_drops))
}

fn run_ast_batch_filter(
    root: &Path,
    stage: &str,
    in_path: &Path,
    items: Vec<Item>,
    workers: usize,
) -> Result<(Vec<Item>, usize, usize)> {
    let tmp_dir = root.join("tmp");
    let bad_path = tmp_dir.join(format!("ssp_v6_{stage}_ast_bad.txt"));
    let _ = fs::remove_file(&bad_path);

    let live_ids: HashSet<usize> = items.iter().filter(|x| x.needs_ast).map(|x| x.id).collect();
    let checked = live_ids.len();
    if checked == 0 {
        let _ = fs::remove_file(in_path);
        return Ok((items, 0, 0));
    }
    eprintln!("[ssp-v8] running {}-worker Python AST + stdlib-only check on spilled candidates (live={})...", workers, checked);
    let script = root.join("scripts/data_builder/ast_check_batch.py");
    let status = Command::new("python")
        .arg(&script)
        .arg(in_path)
        .arg(&bad_path)
        .arg("--workers")
        .arg(workers.to_string())
        .arg("--stdlib-only")
        .status()
        .context("launch ast_check_batch.py")?;
    anyhow::ensure!(status.success(), "ast_check_batch.py failed with {:?}", status);

    let mut bad_ids = HashSet::new();
    if bad_path.is_file() {
        for line in BufReader::new(File::open(&bad_path)?).lines() {
            if let Ok(i) = line?.trim().parse::<usize>() {
                if live_ids.contains(&i) {
                    bad_ids.insert(i);
                }
            }
        }
    }
    let bad_cnt = bad_ids.len();
    let mut kept = Vec::with_capacity(items.len().saturating_sub(bad_cnt));
    for it in items {
        if it.needs_ast && bad_ids.contains(&it.id) {
            continue;
        }
        kept.push(it);
    }
    let _ = fs::remove_file(in_path);
    let _ = fs::remove_file(&bad_path);
    eprintln!(
        "[ssp-v6] AST check complete: checked={} failed={} pass_rate={:.2}%",
        checked,
        bad_cnt,
        100.0 * (checked.saturating_sub(bad_cnt)) as f64 / checked.max(1) as f64
    );
    Ok((kept, checked, bad_cnt))
}

struct Rule {
    out_lane: &'static str,
    src_lanes: &'static [&'static str],
    target_tokens: usize,
    max_per_prob: usize,
    max_per_prob_teacher: usize,
    target_fn_share: Option<f64>,
    target_think_share: Option<f64>,
    target_r1_cap: Option<f64>,
    lane_max_replay_share: f64,
    allow_repeat: usize,
}

#[allow(clippy::too_many_arguments)]
fn select_subset(
    cands: &[&Item],
    budget: usize,
    max_per_prob: usize,
    max_per_prob_teacher: usize,
    global_max_per_prob: usize,
    lane_pc: &mut HashMap<u64, usize>,
    lane_pt: &mut HashMap<(u64, u8), usize>,
    global_pc: &mut HashMap<u64, usize>,
    used_pay: &mut HashSet<u64>,
    lane_replay_used: &mut usize,
    lane_max_replay_tokens: usize,
    global_replay_used: &mut usize,
    global_max_replay_tokens: usize,
    out: &mut Vec<Item>,
    allow_repeat: usize,
) -> usize {
    let mut toks = 0usize;
    let mut pass0_items: Vec<&Item> = Vec::new();
    for &it in cands {
        if toks >= budget {
            break;
        }
        if it.seen_tier > 0
            && ((*lane_replay_used + it.tokens > lane_max_replay_tokens)
                || (*global_replay_used + it.tokens > global_max_replay_tokens))
        {
            continue;
        }
        if !it.is_anchor {
            if used_pay.contains(&it.payload_hash) {
                continue;
            }
            let lc = lane_pc.get(&it.problem_hash).copied().unwrap_or(0);
            let ltc = lane_pt.get(&(it.problem_hash, it.teacher)).copied().unwrap_or(0);
            let gc = global_pc.get(&it.problem_hash).copied().unwrap_or(0);
            if lc >= max_per_prob || ltc >= max_per_prob_teacher || gc >= global_max_per_prob {
                continue;
            }
            used_pay.insert(it.payload_hash);
            *lane_pc.entry(it.problem_hash).or_insert(0) += 1;
            *lane_pt.entry((it.problem_hash, it.teacher)).or_insert(0) += 1;
            *global_pc.entry(it.problem_hash).or_insert(0) += 1;
        }
        if it.seen_tier > 0 {
            *lane_replay_used += it.tokens;
            *global_replay_used += it.tokens;
        }
        out.push(it.clone());
        pass0_items.push(it);
        toks += it.tokens;
    }
    for _ in 1..allow_repeat.max(1) {
        if toks >= budget || pass0_items.is_empty() {
            break;
        }
        for &it in &pass0_items {
            if toks >= budget {
                break;
            }
            if it.seen_tier > 0
                && ((*lane_replay_used + it.tokens > lane_max_replay_tokens)
                    || (*global_replay_used + it.tokens > global_max_replay_tokens))
            {
                continue;
            }
            if it.seen_tier > 0 {
                *lane_replay_used += it.tokens;
                *global_replay_used += it.tokens;
            }
            out.push(it.clone());
            toks += it.tokens;
        }
    }
    toks
}

#[allow(clippy::too_many_arguments)]
fn select_pool_with_fn(
    pool: &[&Item],
    budget: usize,
    rule: &Rule,
    global_max_per_prob: usize,
    lane_pc: &mut HashMap<u64, usize>,
    lane_pt: &mut HashMap<(u64, u8), usize>,
    global_pc: &mut HashMap<u64, usize>,
    used_pay: &mut HashSet<u64>,
    lane_replay_used: &mut usize,
    lane_max_replay_tokens: usize,
    global_replay_used: &mut usize,
    global_max_replay_tokens: usize,
    out: &mut Vec<Item>,
) -> usize {
    if budget == 0 || pool.is_empty() {
        return 0;
    }
    let mut got = 0usize;
    if let Some(ts) = rule.target_think_share {
        let tb = ((budget as f64) * ts).round() as usize;
        let nb = budget.saturating_sub(tb);
        let tp: Vec<&Item> = pool.iter().copied().filter(|x| x.thinking).collect();
        let np: Vec<&Item> = pool.iter().copied().filter(|x| !x.thinking).collect();
        got += select_subset(&tp, tb, rule.max_per_prob, rule.max_per_prob_teacher, global_max_per_prob, lane_pc, lane_pt, global_pc, used_pay, lane_replay_used, lane_max_replay_tokens, global_replay_used, global_max_replay_tokens, out, rule.allow_repeat);
        got += select_subset(&np, nb, rule.max_per_prob, rule.max_per_prob_teacher, global_max_per_prob, lane_pc, lane_pt, global_pc, used_pay, lane_replay_used, lane_max_replay_tokens, global_replay_used, global_max_replay_tokens, out, rule.allow_repeat);
        if got < budget {
            got += select_subset(pool, budget - got, rule.max_per_prob, rule.max_per_prob_teacher, global_max_per_prob, lane_pc, lane_pt, global_pc, used_pay, lane_replay_used, lane_max_replay_tokens, global_replay_used, global_max_replay_tokens, out, 1);
        }
    } else if let Some(fs) = rule.target_fn_share {
        let fb = ((budget as f64) * fs).round() as usize;
        let sb = budget.saturating_sub(fb);
        let fp: Vec<&Item> = pool.iter().copied().filter(|x| x.is_fn).collect();
        let sp: Vec<&Item> = pool.iter().copied().filter(|x| !x.is_fn).collect();
        got += select_subset(&fp, fb, rule.max_per_prob, rule.max_per_prob_teacher, global_max_per_prob, lane_pc, lane_pt, global_pc, used_pay, lane_replay_used, lane_max_replay_tokens, global_replay_used, global_max_replay_tokens, out, rule.allow_repeat);
        got += select_subset(&sp, sb, rule.max_per_prob, rule.max_per_prob_teacher, global_max_per_prob, lane_pc, lane_pt, global_pc, used_pay, lane_replay_used, lane_max_replay_tokens, global_replay_used, global_max_replay_tokens, out, rule.allow_repeat);
        if got < budget {
            got += select_subset(pool, budget - got, rule.max_per_prob, rule.max_per_prob_teacher, global_max_per_prob, lane_pc, lane_pt, global_pc, used_pay, lane_replay_used, lane_max_replay_tokens, global_replay_used, global_max_replay_tokens, out, 1);
        }
    } else {
        got += select_subset(pool, budget, rule.max_per_prob, rule.max_per_prob_teacher, global_max_per_prob, lane_pc, lane_pt, global_pc, used_pay, lane_replay_used, lane_max_replay_tokens, global_replay_used, global_max_replay_tokens, out, rule.allow_repeat);
    }
    got
}

fn select_all(
    by_lane: &HashMap<String, Vec<&Item>>,
    rules: &[Rule],
    global_max_per_prob: usize,
    prior_global_pc: &HashMap<u64, usize>,
    max_replay_share: f64,
) -> (Vec<Item>, serde_json::Map<String, Value>) {
    let mut global_pc: HashMap<u64, usize> = prior_global_pc.clone();
    let mut used_pay: HashSet<u64> = HashSet::new();
    let mut selected: Vec<Item> = Vec::new();
    let mut report = serde_json::Map::new();
    let total_target: usize = rules.iter().map(|r| r.target_tokens).sum();
    let global_max_replay_tokens = ((total_target as f64) * max_replay_share).floor() as usize;
    let mut global_replay_used = 0usize;

    eprintln!(
        "\n=== INSTINCT V3 SFT SSP v8 SELECTION (VERIFIED-FIRST, UNSEEN-FIRST, GLOBAL REPLAY CAP {:.1}% = {:.1}M) ===",
        max_replay_share * 100.0,
        global_max_replay_tokens as f64 / 1e6
    );
    for rule in rules {
        let mut pool: Vec<&Item> = Vec::new();
        for &ln in rule.src_lanes {
            if let Some(v) = by_lane.get(ln) {
                pool.extend(v.iter().copied());
            }
        }
        // Strictly prioritize: unseen Stage 1 payload first, then verification tier (0=WASI/onpolicy, 1=rStar_seed/synthetic2/OCR2, 2=rStar_synth/TACO/AM/CF, 3=filtered), then rated Med/Hard, then low restarts, then seeded hash.
        pool.sort_unstable_by_key(|x| {
            let diff_rank = if (2..=4).contains(&x.diff_tier) { 0u8 } else { 1u8 };
            (x.seen_tier, x.quality_tier, diff_rank, x.restarts, x.priority)
        });

        let start = selected.len();
        let mut lane_pc: HashMap<u64, usize> = HashMap::new();
        let mut lane_pt: HashMap<(u64, u8), usize> = HashMap::new();
        let mut used_toks = 0usize;
        let mut lane_replay_used = 0usize;
        let lane_max_replay_tokens = ((rule.target_tokens as f64) * rule.lane_max_replay_share).floor() as usize;

        if let Some(r1_cap) = rule.target_r1_cap {
            let non_r1: Vec<&Item> = pool.iter().copied().filter(|x| x.teacher != 4).collect();
            let r1_pool: Vec<&Item> = pool.iter().copied().filter(|x| x.teacher == 4).collect();
            let r1_b = ((rule.target_tokens as f64) * r1_cap).round() as usize;
            let pri_b = rule.target_tokens.saturating_sub(r1_b);
            used_toks += select_pool_with_fn(&non_r1, pri_b, rule, global_max_per_prob, &mut lane_pc, &mut lane_pt, &mut global_pc, &mut used_pay, &mut lane_replay_used, lane_max_replay_tokens, &mut global_replay_used, global_max_replay_tokens, &mut selected);
            used_toks += select_pool_with_fn(&r1_pool, r1_b, rule, global_max_per_prob, &mut lane_pc, &mut lane_pt, &mut global_pc, &mut used_pay, &mut lane_replay_used, lane_max_replay_tokens, &mut global_replay_used, global_max_replay_tokens, &mut selected);
            if used_toks < rule.target_tokens {
                used_toks += select_pool_with_fn(&non_r1, rule.target_tokens - used_toks, rule, global_max_per_prob, &mut lane_pc, &mut lane_pt, &mut global_pc, &mut used_pay, &mut lane_replay_used, lane_max_replay_tokens, &mut global_replay_used, global_max_replay_tokens, &mut selected);
            }
            if used_toks < rule.target_tokens {
                used_toks += select_pool_with_fn(&r1_pool, rule.target_tokens - used_toks, rule, global_max_per_prob, &mut lane_pc, &mut lane_pt, &mut global_pc, &mut used_pay, &mut lane_replay_used, lane_max_replay_tokens, &mut global_replay_used, global_max_replay_tokens, &mut selected);
            }
        } else {
            used_toks += select_pool_with_fn(&pool, rule.target_tokens, rule, global_max_per_prob, &mut lane_pc, &mut lane_pt, &mut global_pc, &mut used_pay, &mut lane_replay_used, lane_max_replay_tokens, &mut global_replay_used, global_max_replay_tokens, &mut selected);
        }

        let slice = &selected[start..];
        let fn_toks: usize = slice.iter().filter(|x| x.is_fn).map(|x| x.tokens).sum();
        let th_toks: usize = slice.iter().filter(|x| x.thinking).map(|x| x.tokens).sum();
        let unseen_toks: usize = slice.iter().filter(|x| x.seen_tier == 0).map(|x| x.tokens).sum();
        let q01_toks: usize = slice.iter().filter(|x| x.quality_tier <= 1).map(|x| x.tokens).sum();
        let mh_toks: usize = slice.iter().filter(|x| (2..=4).contains(&x.diff_tier)).map(|x| x.tokens).sum();
        let rs_toks: usize = slice.iter().filter(|x| x.teacher == 5).map(|x| x.tokens).sum();
        let r1_toks: usize = slice.iter().filter(|x| x.teacher == 4).map(|x| x.tokens).sum();
        let am_toks: usize = slice.iter().filter(|x| x.teacher == 1).map(|x| x.tokens).sum();
        let ud_toks: usize = slice.iter().filter(|x| x.teacher == 2).map(|x| x.tokens).sum();
        let s2_toks: usize = slice.iter().filter(|x| x.teacher == 6).map(|x| x.tokens).sum();
        let oc_toks: usize = slice.iter().filter(|x| x.teacher == 7).map(|x| x.tokens).sum();
        let op_toks: usize = slice.iter().filter(|x| x.teacher == 0).map(|x| x.tokens).sum();
        let mut rts: Vec<usize> = slice.iter().filter(|x| x.thinking).map(|x| x.reasoning_tokens).collect();
        rts.sort_unstable();
        let p50 = if rts.is_empty() { 0 } else { rts[rts.len() / 2] };
        let p90 = if rts.is_empty() { 0 } else { rts[(rts.len() - 1) * 9 / 10] };
        let avg_h = if rts.is_empty() {
            0.0
        } else {
            slice.iter().filter(|x| x.thinking).map(|x| x.hesit_x100 as f64 / 100.0).sum::<f64>() / rts.len() as f64
        };
        let uniq_probs: HashSet<u64> = slice.iter().map(|x| x.problem_hash).collect();
        eprintln!(
            "  {:28} | {:6.1}M / {:6.1}M ({:5.1}%) | rows={:7} | unseen={:4.1}% | q01={:4.1}% mh={:4.1}% | fn={:4.1}% | rs={:4.1}% r1={:4.1}% am={:4.1}% ud={:4.1}% s2={:4.1}% | p50={:5} p90={:5}",
            rule.out_lane,
            used_toks as f64 / 1e6,
            rule.target_tokens as f64 / 1e6,
            100.0 * used_toks as f64 / rule.target_tokens.max(1) as f64,
            slice.len(),
            100.0 * unseen_toks as f64 / used_toks.max(1) as f64,
            100.0 * q01_toks as f64 / used_toks.max(1) as f64,
            100.0 * mh_toks as f64 / used_toks.max(1) as f64,
            100.0 * fn_toks as f64 / used_toks.max(1) as f64,
            100.0 * rs_toks as f64 / used_toks.max(1) as f64,
            100.0 * r1_toks as f64 / used_toks.max(1) as f64,
            100.0 * am_toks as f64 / used_toks.max(1) as f64,
            100.0 * ud_toks as f64 / used_toks.max(1) as f64,
            100.0 * s2_toks as f64 / used_toks.max(1) as f64,
            p50,
            p90,
        );
        report.insert(
            rule.out_lane.to_string(),
            json!({
                "target_tokens": rule.target_tokens,
                "selected_tokens": used_toks,
                "selected_rows": slice.len(),
                "unique_problems": uniq_probs.len(),
                "unseen_tokens": unseen_toks,
                "tier01_verified_tokens": q01_toks,
                "rated_mh_tokens": mh_toks,
                "rstar_coder_tokens": rs_toks,
                "r1_0528_cf_tokens": r1_toks,
                "am_thinking_tokens": am_toks,
                "ultradata_tokens": ud_toks,
                "ocr2_pass1_tokens": oc_toks,
                "synthetic2_tokens": s2_toks,
                "onpolicy_tokens": op_toks,
                "fn_tokens": fn_toks,
                "think_tokens": th_toks,
                "reasoning_tok_p50": p50,
                "reasoning_tok_p90": p90,
                "avg_hesit_per_1kch": (avg_h * 100.0).round() / 100.0,
            }),
        );
    }
    (selected, report)
}

fn load_stage1_state(dir: &Path) -> Result<(HashSet<[u8; 32]>, HashMap<u64, usize>, HashMap<u64, usize>)> {
    let jdir = dir.join("train_jsonl");
    let pdir = dir.join("provenance");
    anyhow::ensure!(jdir.is_dir() && pdir.is_dir(), "Stage 1 dir invalid: {}", dir.display());
    let files = list_files_with_ext(&jdir, "jsonl");
    anyhow::ensure!(!files.is_empty(), "Stage 1 train_jsonl empty");
    let parts: Vec<(Vec<[u8; 32]>, HashMap<u64, usize>, HashMap<u64, usize>)> = files
        .par_iter()
        .map(|jp| -> Result<_> {
            let pp = pdir.join(jp.file_name().unwrap());
            let mut hashes = Vec::new();
            let mut counts: HashMap<u64, usize> = HashMap::new();
            let mut shortest: HashMap<u64, usize> = HashMap::new();
            let mut j_lines = BufReader::with_capacity(2 << 20, File::open(jp)?).lines();
            let mut p_lines = BufReader::with_capacity(1 << 20, File::open(pp)?).lines();
            while let (Some(jl), Some(pl)) = (j_lines.next(), p_lines.next()) {
                let jl = jl?;
                let pl = pl?;
                hashes.push(sha256_bytes(jl.as_bytes()));
                if let Ok(v) = serde_json::from_str::<Value>(&pl) {
                    let lane = v.get("lane").and_then(|x| x.as_str()).unwrap_or("");
                    let src = v.get("source").and_then(|x| x.as_str()).unwrap_or("");
                    let rc = v.get("reasoning_tokens").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                    if let Some(ph_str) = v.get("problem_hash").and_then(|x| x.as_str()) {
                        if let Ok(ph) = u64::from_str_radix(ph_str.trim(), 16) {
                            *counts.entry(ph).or_insert(0) += 1;
                            if rc > 0
                                && (lane.starts_with("onpolicy_")
                                    || matches!(src, "rstar:seed_passed" | "synthetic2:prime_rl_code"))
                            {
                                let e = shortest.entry(ph).or_insert(rc);
                                *e = (*e).min(rc);
                            }
                        }
                    }
                }
            }
            Ok((hashes, counts, shortest))
        })
        .collect::<Result<_>>()?;

    let mut all_hashes = HashSet::with_capacity(1_300_000);
    let mut all_counts: HashMap<u64, usize> = HashMap::with_capacity(900_000);
    let mut all_shortest: HashMap<u64, usize> = HashMap::with_capacity(100_000);
    let mut total_rows = 0usize;
    for (hs, cs, sh) in parts {
        total_rows += hs.len();
        all_hashes.extend(hs);
        for (k, v) in cs {
            *all_counts.entry(k).or_insert(0) += v;
        }
        for (k, v) in sh {
            let e = all_shortest.entry(k).or_insert(v);
            *e = (*e).min(v);
        }
    }
    eprintln!(
        "[ssp-v8] Stage 1 loaded: {} rows, {} distinct SHA256 (incl. anchors), {} unique problems, {} verified shortest siblings",
        total_rows,
        all_hashes.len(),
        all_counts.len(),
        all_shortest.len()
    );
    Ok((all_hashes, all_counts, all_shortest))
}

fn load_wasi_verdicts(csv_paths: &str) -> Result<(HashSet<[u8; 32]>, HashSet<[u8; 32]>)> {
    let mut pass = HashSet::new();
    let mut fail = HashSet::new();
    for raw in csv_paths.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()) {
        let p = Path::new(raw);
        if !p.is_file() {
            continue;
        }
        for line in BufReader::new(File::open(p)?).lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            if let Ok(v) = serde_json::from_str::<Value>(&line) {
                if let Some(sha) = v.get("sha").and_then(|x| x.as_str()).and_then(hex_to_sha256) {
                    let ok = v["passed"] == true
                        && v["status"] == "passed"
                        && v["tests"] == v["tests_passed"]
                        && v["tests"].as_u64().unwrap_or(0) > 0;
                    if ok {
                        pass.insert(sha);
                    } else {
                        fail.insert(sha);
                    }
                }
            }
        }
    }
    // Fail takes precedence if conflicting
    for f in &fail {
        pass.remove(f);
    }
    eprintln!(
        "[ssp-v8] cached WASI verdicts loaded: {} pass, {} fail/timeout (excluded)",
        pass.len(),
        fail.len()
    );
    Ok((pass, fail))
}

fn main() -> Result<()> {
    let args = Args::parse();
    let stage = args.stage.to_lowercase();
    anyhow::ensure!(stage == "32k", "sft_ssp_v8 is specifically for fixed Stage 2 (--stage 32k), got {}", stage);
    let stage_is_32k = true;
    let out_dir = args.out_dir.unwrap_or_else(|| {
        args.root.join("dataset/instinctv3_sft_ssp_v8_32k_fixed")
    });

    let t0 = Instant::now();
    rayon::ThreadPoolBuilder::new().num_threads(args.threads).build_global()?;
    let tok_bytes = fs::read(&args.tokenizer).context("read tokenizer.json")?;
    TOKENIZER_BYTES.set(tok_bytes).unwrap();

    eprintln!("[ssp-v8:{stage}] loading holdouts, deduplicated val index, external oracles, Stage 1 state & WASI cache...");
    let decontam = V3DecontamIndex::from_file(&args.holdouts)?;
    let (h_tot, h_det, _) = decontam.self_test(&args.holdouts)?;
    eprintln!("[ssp-v8:{stage}] holdouts self-test: {}/{}", h_det, h_tot);
    anyhow::ensure!(h_tot > 0 && h_det == h_tot, "holdout self-test failed");
    let mut val_paths: Vec<PathBuf> = vec![args.rlvr_val.clone()];
    for extra in args.extra_val_files.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()) {
        val_paths.push(PathBuf::from(extra));
    }
    let rlvr_val = RlvrValIndex::from_files(&val_paths)?;
    eprintln!(
        "[ssp-v8:{stage}] loaded {} val exclusion file(s) ({} exact, {} unique 13-grams)",
        val_paths.len(),
        rlvr_val.exact.len(),
        rlvr_val.ng13.len()
    );
    let oracle = audit::load_external_oracle(&args.root)?;
    let (s1_sha256, s1_prob_counts, s1_shortest_rc) = load_stage1_state(&args.stage1_dir)?;
    let (wasi_pass, wasi_fail) = load_wasi_verdicts(&args.wasi_verdicts)?;
    let ctx = V8Context {
        oracle,
        s1_sha256,
        s1_prob_counts,
        s1_shortest_rc,
        wasi_pass,
        wasi_fail,
        global_max_per_prob: args.global_max_per_prob,
    };
    let id_filter = IdentityFilter::new();

    let tmp_dir = args.root.join("tmp");
    fs::create_dir_all(&tmp_dir)?;
    let scratch = format!("v8_{}", std::process::id());
    let pay_spill_path = tmp_dir.join(format!("ssp_{scratch}_payloads.bin"));
    let ast_spill_path = tmp_dir.join(format!("ssp_{scratch}_ast_in.jsonl"));
    let spill = SpillStore::new(&pay_spill_path, &ast_spill_path)?;

    let mut all_items: Vec<Item> = Vec::new();
    let mut drop_report = serde_json::Map::new();

    // 1. rStar-Coder seed_sft ONLY (is_passed==true && verified==true && code==last_block)
    let (rs_items, rs_drops) = scan_rstar_coder(
        &args.rstar_coder_dir,
        stage_is_32k, args.seed, &decontam, &rlvr_val, &id_filter, &ctx, &spill,
    )?;
    all_items.extend(rs_items);
    drop_report.insert("rstar_coder_seed_verified".into(), json!(rs_drops));

    // 2. SYNTHETIC-2-SFT-verified (prime_rl_code, reward>=0.99)
    let (s2_items, s2_drops) = scan_synthetic_2_verified(
        &args.synthetic2_dir, stage_is_32k, args.seed, &decontam, &rlvr_val, &id_filter, &ctx, &spill,
    )?;
    all_items.extend(s2_items);
    drop_report.insert("synthetic_2_sft_verified".into(), json!(s2_drops));

    let _ = &args.ocr2_dir;
    let _ = scan_ocr2_python;

    // 4. Nemotron-Cascade-SFT-Stage-2/code (DeepSeek-R1-0528)
    let (r1_items, r1_drops) = scan_nemotron_cascade_sft2(
        &args.nemotron_sft2_dir, stage_is_32k, args.seed, &decontam, &rlvr_val, &id_filter, &ctx, &spill,
    )?;
    all_items.extend(r1_items);
    drop_report.insert("nemotron_r1_0528_code".into(), json!(r1_drops));

    // 5. open-r1/codeforces-cots
    let (cf_items, cf_drops) = scan_codeforces_cots(
        &args.codeforces_cots_dir, stage_is_32k, args.seed, &decontam, &rlvr_val, &id_filter, &ctx, &spill,
    )?;
    all_items.extend(cf_items);
    drop_report.insert("codeforces_cots".into(), json!(cf_drops));

    // 6. AM-Thinking-v1-Distilled/code.jsonl
    let (am_items, am_drops) = scan_am_thinking_code(
        &args.am_thinking, 48, stage_is_32k, args.seed, &decontam, &rlvr_val, &id_filter, &ctx, &spill,
    )?;
    all_items.extend(am_items);
    drop_report.insert("am_thinking_code".into(), json!(am_drops));

    // 7a. UltraData-SFT-2605 think/Code
    let ud_th_dir = args.root.join("dataset/v3_sft_sources/ultradata_sft_2605/data/think/Code");
    let (ud_th_items, ud_th_drops) = scan_ultradata_think_code(
        &ud_th_dir, stage_is_32k, args.seed, &decontam, &rlvr_val, &id_filter, &ctx, &spill,
    )?;
    all_items.extend(ud_th_items);
    drop_report.insert("ultradata_think_code".into(), json!(ud_th_drops));

    // 7b. UltraData-SFT-2605 no_think/Code
    let ud_nt_dir = args.root.join("dataset/v3_sft_sources/ultradata_sft_2605/data/no_think/Code");
    let (ud_nt_items, ud_nt_drops) = scan_ultradata_nothink_code(
        &ud_nt_dir, args.seed, &decontam, &rlvr_val, &id_filter, &ctx, &spill,
    )?;
    all_items.extend(ud_nt_items);
    drop_report.insert("ultradata_nothink_code".into(), json!(ud_nt_drops));

    // 8. Certified 0/0/0/0 WASI-verified RLVR + audited SDPO (incl. 7,534 new SSP 16K/32K RLVR traces!)
    let op_paths: Vec<PathBuf> = args
        .onpolicy_files
        .split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .collect();
    let (op_items, op_drops) = scan_onpolicy_verified(
        &op_paths, stage_is_32k, args.seed, &decontam, &rlvr_val, &id_filter, &ctx, &spill,
    )?;
    all_items.extend(op_items);
    drop_report.insert("onpolicy_verified".into(), json!(op_drops));

    // 8b. 100%-WASI-preverified RLVR v4 ref_solutions for verified compcode_nothink
    let (rv_items, rv_drops) = scan_rlvr_preverified_nothink(
        &args.root.join("dataset/instinctv3_rlvr_v4/code_train_preverified.jsonl"),
        args.seed, &decontam, &rlvr_val, &id_filter, &ctx, &spill,
    )?;
    all_items.extend(rv_items);
    drop_report.insert("rlvr_v4_preverified_nothink".into(), json!(rv_drops));

    // 9. Lean general/math/tool/ZH/EN/debug/identity anchors from s1
    let (s1_items, s1_drops) = scan_s1_anchors(
        &args.root.join("dataset/instinctv3_sft_s1"), args.seed, &decontam, &rlvr_val, &id_filter, &ctx, &spill,
    )?;
    all_items.extend(s1_items);
    drop_report.insert("s1_anchors".into(), json!(s1_drops));

    spill.flush()?;
    drop(spill);

    // Exact SHA-256 payload dedup BEFORE AST check (preferring lowest quality_tier!)
    all_items.sort_unstable_by_key(|x| (x.sha256, x.quality_tier, x.priority));
    let mut deduped: Vec<Item> = Vec::with_capacity(all_items.len());
    let mut last_sha: Option<[u8; 32]> = None;
    for it in all_items {
        if !it.is_anchor && last_sha == Some(it.sha256) {
            continue;
        }
        last_sha = Some(it.sha256);
        deduped.push(it);
    }
    eprintln!("[ssp-v8:{stage}] after exact SHA-256 payload dedup: {} unique items", deduped.len());

    let (deduped, ast_checked, ast_failed) = if args.skip_ast {
        let _ = fs::remove_file(&ast_spill_path);
        (deduped, 0, 0)
    } else {
        run_ast_batch_filter(&args.root, &scratch, &ast_spill_path, deduped, args.threads)?
    };
    let ast_report = json!({
        "skipped": args.skip_ast,
        "stdlib_only": true,
        "checked": ast_checked,
        "failed": ast_failed,
        "passed": ast_checked.saturating_sub(ast_failed),
    });
    let id_report = id_filter.keyword_hit_report();

    // Global cross-solution sibling bloat cap: shortest verified/high-trust sibling across Stage 1 U v8 (quality_tier <= 2)
    let mut shortest_rc = ctx.s1_shortest_rc.clone();
    for it in &deduped {
        if it.thinking && it.reasoning_tokens > 0 && !it.is_anchor && it.quality_tier <= 2 && it.lane.starts_with("compcode_") {
            let e = shortest_rc.entry(it.problem_hash).or_insert(it.reasoning_tokens);
            *e = (*e).min(it.reasoning_tokens);
        }
    }
    let pre_sib = deduped.len();
    let mut sib_dropped = 0usize;
    let deduped: Vec<Item> = deduped
        .into_iter()
        .filter(|it| {
            if it.thinking && it.reasoning_tokens > 0 && !it.is_anchor && (it.lane.starts_with("compcode_") || it.lane == "onpolicy_verified_rlvr_sdpo") {
                if let Some(&min_rc) = shortest_rc.get(&it.problem_hash) {
                    if !sibling_ok(it.reasoning_tokens, min_rc) {
                        sib_dropped += 1;
                        return false;
                    }
                }
            }
            true
        })
        .collect();
    eprintln!(
        "[ssp-v8:{stage}] sibling bloat filter (<=1.5x & no >8.5K when <=4.5K exists): dropped {} / {} ({:.2}%)",
        sib_dropped,
        pre_sib,
        100.0 * sib_dropped as f64 / pre_sib.max(1) as f64
    );

    let mut by_lane: HashMap<String, Vec<&Item>> = HashMap::new();
    for it in &deduped {
        by_lane.entry(it.lane.clone()).or_default().push(it);
    }

    eprintln!("\n=== SSP v8 ({stage}) CLEAN FIXED SUPPLY BY LANE ===");
    let mut supply_json = serde_json::Map::new();
    let mut lane_names: Vec<String> = by_lane.keys().cloned().collect();
    lane_names.sort();
    for ln in &lane_names {
        let list = &by_lane[ln];
        let toks: usize = list.iter().map(|x| x.tokens).sum();
        let unseen_toks: usize = list.iter().filter(|x| x.seen_tier == 0).map(|x| x.tokens).sum();
        let q01_toks: usize = list.iter().filter(|x| x.quality_tier <= 1).map(|x| x.tokens).sum();
        let mh_toks: usize = list.iter().filter(|x| (2..=4).contains(&x.diff_tier)).map(|x| x.tokens).sum();
        let fn_toks: usize = list.iter().filter(|x| x.is_fn).map(|x| x.tokens).sum();
        let rs_toks: usize = list.iter().filter(|x| x.teacher == 5).map(|x| x.tokens).sum();
        let r1_toks: usize = list.iter().filter(|x| x.teacher == 4).map(|x| x.tokens).sum();
        let am_toks: usize = list.iter().filter(|x| x.teacher == 1).map(|x| x.tokens).sum();
        let ud_toks: usize = list.iter().filter(|x| x.teacher == 2).map(|x| x.tokens).sum();
        let s2_toks: usize = list.iter().filter(|x| x.teacher == 6).map(|x| x.tokens).sum();
        let uniq_p: HashSet<u64> = list.iter().map(|x| x.problem_hash).collect();
        let mut rts: Vec<usize> = list.iter().filter(|x| x.thinking).map(|x| x.reasoning_tokens).collect();
        rts.sort_unstable();
        let p50 = if rts.is_empty() { 0 } else { rts[rts.len() / 2] };
        let p90 = if rts.is_empty() { 0 } else { rts[(rts.len() - 1) * 9 / 10] };
        eprintln!(
            "  {:28} | rows={:7} | tok={:7.1}M (unseen={:6.1}M q01={:5.1}M mh={:5.1}M) | fn={:4.1}% | rs={:4.1}% r1={:4.1}% am={:4.1}% ud={:4.1}% s2={:4.1}% | p50={:5} p90={:5}",
            ln, list.len(), toks as f64 / 1e6, unseen_toks as f64 / 1e6, q01_toks as f64 / 1e6, mh_toks as f64 / 1e6,
            100.0 * fn_toks as f64 / toks.max(1) as f64,
            100.0 * rs_toks as f64 / toks.max(1) as f64,
            100.0 * r1_toks as f64 / toks.max(1) as f64,
            100.0 * am_toks as f64 / toks.max(1) as f64,
            100.0 * ud_toks as f64 / toks.max(1) as f64,
            100.0 * s2_toks as f64 / toks.max(1) as f64,
            p50, p90
        );
        supply_json.insert(
            ln.clone(),
            json!({
                "rows": list.len(),
                "unique_problems": uniq_p.len(),
                "tokens": toks,
                "tokens_m": toks as f64 / 1e6,
                "unseen_tokens": unseen_toks,
                "tier01_verified_tokens": q01_toks,
                "rated_mh_tokens": mh_toks,
                "fn_tokens": fn_toks,
                "rstar_coder_tokens": rs_toks,
                "r1_0528_cf_tokens": r1_toks,
                "am_thinking_tokens": am_toks,
                "ultradata_tokens": ud_toks,
                "synthetic2_tokens": s2_toks,
                "reasoning_tok_p50": p50,
                "reasoning_tok_p90": p90,
            }),
        );
    }

    // Fixed Stage 2 32K Balanced Spectrum (~1.17B base at target_scale=1.0; >=78% brand-new unseen tokens, <=22% exact S1 replay incl. retention anchors)
    let sc = |t: usize| -> usize { ((t as f64) * args.target_scale).round() as usize };
    let rules = vec![
        Rule { out_lane: "onpolicy_verified_rlvr_sdpo", src_lanes: &["onpolicy_verified_rlvr_sdpo"], target_tokens: sc(10_000_000),  max_per_prob: 4, max_per_prob_teacher: 4, target_fn_share: Some(0.40), target_think_share: None,        target_r1_cap: None,       lane_max_replay_share: 0.35, allow_repeat: 1 },
        Rule { out_lane: "compcode_think_extreme_30k",  src_lanes: &["compcode_think_extreme_30k"],  target_tokens: sc(150_000_000), max_per_prob: 3, max_per_prob_teacher: 3, target_fn_share: Some(0.25), target_think_share: None,        target_r1_cap: Some(0.45), lane_max_replay_share: 0.05, allow_repeat: 1 },
        Rule { out_lane: "compcode_think_hard_14k",     src_lanes: &["compcode_think_hard_14k"],     target_tokens: sc(250_000_000), max_per_prob: 3, max_per_prob_teacher: 3, target_fn_share: Some(0.28), target_think_share: None,        target_r1_cap: Some(0.45), lane_max_replay_share: 0.15, allow_repeat: 1 },
        Rule { out_lane: "compcode_think_deep_8k",      src_lanes: &["compcode_think_deep_8k"],      target_tokens: sc(280_000_000), max_per_prob: 3, max_per_prob_teacher: 3, target_fn_share: Some(0.35), target_think_share: None,        target_r1_cap: Some(0.40), lane_max_replay_share: 0.15, allow_repeat: 1 },
        Rule { out_lane: "compcode_think_med_4k",       src_lanes: &["compcode_think_med_4k"],       target_tokens: sc(180_000_000), max_per_prob: 3, max_per_prob_teacher: 2, target_fn_share: Some(0.40), target_think_share: None,        target_r1_cap: Some(0.35), lane_max_replay_share: 0.15, allow_repeat: 1 },
        Rule { out_lane: "compcode_think_crisp_2k",     src_lanes: &["compcode_think_crisp_2k"],     target_tokens: sc(120_000_000), max_per_prob: 3, max_per_prob_teacher: 2, target_fn_share: Some(0.42), target_think_share: None,        target_r1_cap: Some(0.35), lane_max_replay_share: 0.15, allow_repeat: 1 },
        Rule { out_lane: "compcode_nothink",            src_lanes: &["compcode_nothink_fn", "compcode_nothink_stdio"], target_tokens: sc(120_000_000), max_per_prob: 3, max_per_prob_teacher: 3, target_fn_share: Some(0.45), target_think_share: None, target_r1_cap: None, lane_max_replay_share: 0.15, allow_repeat: 1 },
        Rule { out_lane: "compcode_debug_and_trace",    src_lanes: &["compcode_debug_and_trace"],    target_tokens: sc(3_000_000),   max_per_prob: 1, max_per_prob_teacher: 1, target_fn_share: None,       target_think_share: None,        target_r1_cap: None,       lane_max_replay_share: 1.00, allow_repeat: 1 },
        Rule { out_lane: "math_reasoning_combo",        src_lanes: &["math_reasoning_combo"],        target_tokens: sc(20_000_000),  max_per_prob: 1, max_per_prob_teacher: 1, target_fn_share: None,       target_think_share: Some(0.50),  target_r1_cap: None,       lane_max_replay_share: 1.00, allow_repeat: 1 },
        Rule { out_lane: "en_stem_and_if",              src_lanes: &["en_stem_and_if"],              target_tokens: sc(15_000_000),  max_per_prob: 1, max_per_prob_teacher: 1, target_fn_share: None,       target_think_share: Some(0.35),  target_r1_cap: None,       lane_max_replay_share: 1.00, allow_repeat: 1 },
        Rule { out_lane: "zh_bilingual",                src_lanes: &["zh_bilingual"],                target_tokens: sc(14_000_000),  max_per_prob: 1, max_per_prob_teacher: 1, target_fn_share: None,       target_think_share: Some(0.35),  target_r1_cap: None,       lane_max_replay_share: 1.00, allow_repeat: 1 },
        Rule { out_lane: "tool_calling",                src_lanes: &["tool_calling"],                target_tokens: sc(11_000_000),  max_per_prob: 2, max_per_prob_teacher: 2, target_fn_share: None,       target_think_share: Some(0.50),  target_r1_cap: None,       lane_max_replay_share: 1.00, allow_repeat: 1 },
        Rule { out_lane: "identity_instinct",           src_lanes: &["identity_instinct"],           target_tokens: sc(2_700_000),   max_per_prob: 4, max_per_prob_teacher: 4, target_fn_share: None,       target_think_share: None,        target_r1_cap: None,       lane_max_replay_share: 1.00, allow_repeat: 4 },
    ];

    let (mut selected, sel_report) = select_all(
        &by_lane,
        &rules,
        args.global_max_per_prob,
        &ctx.s1_prob_counts,
        args.max_replay_share,
    );
    let tot_toks: usize = selected.iter().map(|x| x.tokens).sum();
    let unseen_tot: usize = selected.iter().filter(|x| x.seen_tier == 0).map(|x| x.tokens).sum();
    let q0_tot: usize = selected.iter().filter(|x| x.quality_tier == 0).map(|x| x.tokens).sum();
    let q1_tot: usize = selected.iter().filter(|x| x.quality_tier == 1).map(|x| x.tokens).sum();
    let q2_tot: usize = selected.iter().filter(|x| x.quality_tier == 2).map(|x| x.tokens).sum();
    let q3_tot: usize = selected.iter().filter(|x| x.quality_tier == 3).map(|x| x.tokens).sum();
    let mh_tot: usize = selected.iter().filter(|x| (2..=4).contains(&x.diff_tier)).map(|x| x.tokens).sum();
    let fn_tot: usize = selected.iter().filter(|x| x.is_fn).map(|x| x.tokens).sum();
    let th_toks: usize = selected.iter().filter(|x| x.thinking).map(|x| x.tokens).sum();
    let th_rows = selected.iter().filter(|x| x.thinking).count();
    let rs_toks: usize = selected.iter().filter(|x| x.teacher == 5).map(|x| x.tokens).sum();
    let r1_toks: usize = selected.iter().filter(|x| x.teacher == 4).map(|x| x.tokens).sum();
    let am_toks: usize = selected.iter().filter(|x| x.teacher == 1).map(|x| x.tokens).sum();
    let ud_toks: usize = selected.iter().filter(|x| x.teacher == 2).map(|x| x.tokens).sum();
    let oc_toks: usize = selected.iter().filter(|x| x.teacher == 7).map(|x| x.tokens).sum();
    let s2_toks: usize = selected.iter().filter(|x| x.teacher == 6).map(|x| x.tokens).sum();
    let op_toks: usize = selected.iter().filter(|x| x.teacher == 0).map(|x| x.tokens).sum();
    let avg_h = if th_rows > 0 {
        selected.iter().filter(|x| x.thinking).map(|x| x.hesit_x100 as f64 / 100.0).sum::<f64>() / th_rows as f64
    } else {
        0.0
    };
    let uniq_probs: HashSet<u64> = selected.iter().map(|x| x.problem_hash).collect();
    let mut by_src_toks: BTreeMap<String, usize> = BTreeMap::new();
    for it in &selected {
        *by_src_toks.entry(it.source.clone()).or_insert(0) += it.tokens;
    }
    eprintln!(
        "\n[ssp-v8:{stage}] TOTAL: rows={} uniq_probs={} tokens={:.2}M think={:.1}% unseen={:.1}% fn={:.1}% mh={:.1}% | q0={:.1}% q1={:.1}% q2={:.1}% q3={:.1}% | rs={:.1}% r1={:.1}% am={:.1}% ud={:.1}% s2={:.1}% op={:.1}% | avg_hesit={:.2}/1kch",
        selected.len(),
        uniq_probs.len(),
        tot_toks as f64 / 1e6,
        100.0 * th_toks as f64 / tot_toks.max(1) as f64,
        100.0 * unseen_tot as f64 / tot_toks.max(1) as f64,
        100.0 * fn_tot as f64 / tot_toks.max(1) as f64,
        100.0 * mh_tot as f64 / tot_toks.max(1) as f64,
        100.0 * q0_tot as f64 / tot_toks.max(1) as f64,
        100.0 * q1_tot as f64 / tot_toks.max(1) as f64,
        100.0 * q2_tot as f64 / tot_toks.max(1) as f64,
        100.0 * q3_tot as f64 / tot_toks.max(1) as f64,
        100.0 * rs_toks as f64 / tot_toks.max(1) as f64,
        100.0 * r1_toks as f64 / tot_toks.max(1) as f64,
        100.0 * am_toks as f64 / tot_toks.max(1) as f64,
        100.0 * ud_toks as f64 / tot_toks.max(1) as f64,
        100.0 * s2_toks as f64 / tot_toks.max(1) as f64,
        100.0 * op_toks as f64 / tot_toks.max(1) as f64,
        avg_h
    );

    if args.dry_run {
        let _ = fs::remove_file(&pay_spill_path);
        eprintln!("[ssp-v8:{stage}] DRY RUN DONE in {:.1}s", t0.elapsed().as_secs_f64());
        return Ok(());
    }

    selected.sort_unstable_by_key(|x| seeded_pri(args.seed ^ 0x5f37_59df, x.payload_hash, x.problem_hash));

    let jdir = out_dir.join("train_jsonl");
    let pdir = out_dir.join("provenance");
    if jdir.exists() { fs::remove_dir_all(&jdir)?; }
    if pdir.exists() { fs::remove_dir_all(&pdir)?; }
    fs::create_dir_all(&jdir)?;
    fs::create_dir_all(&pdir)?;

    let n = args.num_shards.max(1);
    let mut jw: Vec<BufWriter<File>> = Vec::with_capacity(n);
    let mut pw: Vec<BufWriter<File>> = Vec::with_capacity(n);
    for i in 0..n {
        jw.push(BufWriter::with_capacity(4 << 20, File::create(jdir.join(format!("part-{:02}.jsonl", i)))?));
        pw.push(BufWriter::with_capacity(1 << 20, File::create(pdir.join(format!("part-{:02}.jsonl", i)))?));
    }
    let mut pay_r = File::open(&pay_spill_path).context("reopen payload spill")?;
    let mut pay_buf: Vec<u8> = Vec::with_capacity(128 * 1024);
    let mut hw = BufWriter::new(File::create(out_dir.join("used_payload_hashes.txt"))?);
    let mut written_hashes: HashSet<[u8; 32]> = HashSet::with_capacity(selected.len());
    for (idx, it) in selected.iter().enumerate() {
        let s = idx % n;
        pay_r.seek(SeekFrom::Start(it.payload_off))?;
        pay_buf.resize(it.payload_len as usize, 0);
        pay_r.read_exact(&mut pay_buf)?;
        jw[s].write_all(&pay_buf)?;
        jw[s].write_all(b"\n")?;
        let prov = json!({
            "lane": it.lane,
            "source": it.source,
            "teacher": it.teacher,
            "quality_tier": it.quality_tier,
            "thinking": it.thinking,
            "is_fn": it.is_fn,
            "tokens": it.tokens,
            "reasoning_tokens": it.reasoning_tokens,
            "hesit_per_1kch": it.hesit_x100 as f64 / 100.0,
            "diff_tier": audit::tier_name(it.diff_tier),
            "cf_rating": it.cf_rating,
            "restarts": it.restarts,
            "u5_tail": it.u5_tail_x10000 as f64 / 10000.0,
            "seen_s1": it.seen_tier > 0,
            "prior_s1": it.prior_s1,
            "wasi_verified": it.wasi_verified,
            "sha256": sha256_to_hex(&it.sha256),
            "problem_hash": format!("{:016x}", it.problem_hash),
        });
        writeln!(pw[s], "{}", prov)?;
        if written_hashes.insert(it.sha256) {
            writeln!(hw, "{:016x}", it.payload_hash)?;
        }
    }
    for w in &mut jw { w.flush()?; }
    for w in &mut pw { w.flush()?; }
    hw.flush()?;
    drop(pay_r);
    let _ = fs::remove_file(&pay_spill_path);

    let report = json!({
        "builder": "sft_ssp_v8",
        "stage": stage,
        "elapsed_sec": t0.elapsed().as_secs_f64(),
        "seed": args.seed,
        "target_scale": args.target_scale,
        "global_max_per_prob": args.global_max_per_prob,
        "max_replay_share": args.max_replay_share,
        "sibling_bloat_dropped": sib_dropped,
        "selected_rows": selected.len(),
        "unique_problems": uniq_probs.len(),
        "selected_tokens": tot_toks,
        "selected_tokens_m": tot_toks as f64 / 1e6,
        "think_rows": th_rows,
        "think_tokens": th_toks,
        "think_token_share": th_toks as f64 / tot_toks.max(1) as f64,
        "unseen_token_share": unseen_tot as f64 / tot_toks.max(1) as f64,
        "exact_s1_replay_share": 1.0 - (unseen_tot as f64 / tot_toks.max(1) as f64),
        "rated_mh_token_share": mh_tot as f64 / tot_toks.max(1) as f64,
        "quality_tier_tokens": { "q0_wasi_onpolicy": q0_tot, "q1_verified_public": q1_tot, "q2_high_trust": q2_tot, "q3_filtered": q3_tot },
        "fn_token_share": fn_tot as f64 / tot_toks.max(1) as f64,
        "rstar_coder_token_share": rs_toks as f64 / tot_toks.max(1) as f64,
        "r1_0528_cf_token_share": r1_toks as f64 / tot_toks.max(1) as f64,
        "am_thinking_token_share": am_toks as f64 / tot_toks.max(1) as f64,
        "ultradata_token_share": ud_toks as f64 / tot_toks.max(1) as f64,
        "ocr2_pass1_token_share": oc_toks as f64 / tot_toks.max(1) as f64,
        "synthetic2_token_share": s2_toks as f64 / tot_toks.max(1) as f64,
        "onpolicy_token_share": op_toks as f64 / tot_toks.max(1) as f64,
        "avg_think_hesit_per_1kch": (avg_h * 100.0).round() / 100.0,
        "tokens_by_source": by_src_toks,
        "ast_check": ast_report,
        "identity_hits": id_report,
        "drops": drop_report,
        "supply": supply_json,
        "selection": sel_report,
    });
    fs::write(out_dir.join("build.report.json"), serde_json::to_string_pretty(&report)?)?;
    eprintln!("[ssp-v8:{stage}] ALL DONE in {:.1}s -> {:?}", t0.elapsed().as_secs_f64(), out_dir);
    Ok(())
}
