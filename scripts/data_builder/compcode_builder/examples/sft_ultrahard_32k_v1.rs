//! Multithreaded 24-core Rust builder for `instinctv3_sft_best_medhard_32k` (~2.4B tokens):
//! Deep Hard/Medium Algorithmic Competitive Coding SFT combining:
//!   1. `a-m-team/AM-Thinking-v1-Distilled/code.jsonl` (12.47 GiB, byte-range parallelized across 48 chunks,
//!      non-R1 32B teacher, low hesitation p50 ~0.75/1kch, 100% closed, 100% Python AST verified)
//!   2. `openbmb/UltraData-SFT-2605` `think/Code` & `no_think/Code` (May-2026 non-looping teacher,
//!      excluding Stage 1 hashes so unseen deep_8k/hard_14k + any newly fetched Wave 4 shards enter)
//!   3. 100% On-Policy WASI-Verified RLVR (Stage 3A + Stage 3B) + Hint-Guided Hard/Medium SDPO traces
//!      (high-priority `onpolicy_verified_rlvr_sdpo` lane preserving crisp <think> closure + Hard derivations)
//!   4. Lean ~5% general/debug/math/EN/ZH/tool/V3-identity anchors from `instinctv3_sft_s1`
//!      (ZERO old R1-0120 / ZERO old rStar QwQ rows!)
//!
//! Safety invariants:
//! - 100% holdout self-test (`holdouts_v3_sft.jsonl`, 18,299 holdouts incl. LCBv6 1,055)
//!   + RLVR v2 val (`dataset/instinctv3_rlvr_v2/code_val_verified.jsonl`).
//! - 100% `IdentityFilter` + strict loop/hesitation/repetition/CJK/editorial/stub checks.
//! - 24-worker Python `ast.parse()` verification (`ast_check_batch.py`) on 100% of compcode rows.

mod v3 {
    #[path = "../../src/v3/decontam.rs"]
    pub mod decontam;
    #[path = "../../src/v3/quality.rs"]
    pub mod quality;
}

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use aho_corasick::{AhoCorasick, AhoCorasickBuilder};
use anyhow::{Context, Result};
use arrow_array::{Array, StringArray};
use clap::Parser;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use rayon::prelude::*;
use regex::Regex;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Seek, SeekFrom, Write};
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
    #[arg(long, default_value = "D:/AI/Instinct")]
    root: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/dataset/instinctv3_sft_ultrahard_32k_v1")]
    out_dir: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/dataset/v3_sft_sources/nemotron_cascade_sft2_code")]
    nemotron_sft2_dir: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/dataset/v3_sft_sources/codeforces_cots")]
    codeforces_cots_dir: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/dataset/v3_sft_sources/am_thinking_code/code.jsonl")]
    am_thinking: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/dataset/v3_sft_sources/holdouts_v3_sft.jsonl")]
    holdouts: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/dataset/instinctv3_rlvr_v2/code_val_verified.jsonl")]
    rlvr_val: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/model_v3/tokenizer.json")]
    tokenizer: PathBuf,
    /// Comma-separated paths to on-policy WASI-verified JSONL files (Stage 3/4A/4B/4C + audited SDPO)
    #[arg(long, default_value = "D:/AI/Instinct/eval/rlvr_v1_backup/verified_passing_traces.jsonl,D:/AI/Instinct/eval/rlvr_v2_stage3a_backup/verified_passing_traces.jsonl,D:/AI/Instinct/eval/rlvr_v2_stage3b_backup/verified_passing_traces.jsonl,D:/AI/Instinct/eval/rlvr_v3_stage4a_backup/verified_passing_traces.jsonl,D:/AI/Instinct/eval/opd_v1_stage4b_backup/verified_passing_traces.jsonl,D:/AI/Instinct/eval/rlvr_v3_stage4c_v1_backup/verified_passing_traces.jsonl,D:/AI/Instinct/eval/rlvr_v3_stage4c_v2_backup/verified_passing_traces.jsonl,D:/AI/Instinct/dataset/instinctv3_sdpo_v1/sdpo_audited_clean.jsonl")]
    onpolicy_files: String,
    /// Comma-separated hex payload-hash files to exclude (Stage 1 + SFT Hard v3 used hashes)
    #[arg(long, default_value = "D:/AI/Instinct/dataset/instinctv3_sft_ud_s1/used_payload_hashes.txt,D:/AI/Instinct/dataset/instinctv3_sft_hard_v3/used_payload_hashes.txt")]
    exclude_hashes: String,
    #[arg(long, default_value_t = 24)]
    threads: usize,
    #[arg(long, default_value_t = 20261228)]
    seed: u64,
    #[arg(long, default_value_t = 96)]
    num_shards: usize,
    /// Multiply all lane token targets by this scale (1.0 = ~2.40B tokens)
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

fn has_extra_cot_loop(rc: &str) -> Option<&'static str> {
    if has_heavy_prose_indent_bloat(rc) {
        return Some("heavy_indent_bloat");
    }
    if pivot_ac().find_iter(rc).count() > 14 {
        return Some("pivot_gt_14");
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

fn classify_and_format_compcode(
    u: &str,
    ans: &str,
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
    fn from_file(path: &Path) -> Result<Self> {
        let mut exact = HashSet::new();
        let mut df: HashMap<u64, usize> = HashMap::new();
        if !path.is_file() {
            return Ok(Self { exact, ng13: HashSet::new() });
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
                }
            }
        }
        let ng13: HashSet<u64> = df.into_iter().filter_map(|(g, c)| if c == 1 { Some(g) } else { None }).collect();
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

fn list_jsonl_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if !dir.exists() {
        return out;
    }
    if let Ok(rd) = fs::read_dir(dir) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("jsonl") {
                out.push(p);
            }
        }
    }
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
    teacher: u8, // 0=onpolicy, 1=am_thinking, 2=ultradata, 3=anchors, 4=r1_0528_cascade
    thinking: bool,
    is_fn: bool,
    is_anchor: bool,
    needs_ast: bool,
    tokens: usize,
    reasoning_tokens: usize,
    hesit_x100: u32,
    quality_tier: u8,
    seen_tier: u8, // 0=brand-new unseen, 1=seen in sft_ud_s1, 2=seen in sft_hard_v3
    problem_hash: u64,
    payload_hash: u64,
    priority: u64,
    payload_off: u64,
    payload_len: u32,
}

fn route_think_lane(rc_toks: usize, total_toks: usize) -> Option<&'static str> {
    // Pure Medium+Hard+Extreme-Hard 32K routing (zero <2.2K Easy rows; <=32,500 fits 32,768 with zero truncation)
    if rc_toks < 2_200 || rc_toks > 30_000 || total_toks > 32_500 {
        return None;
    }
    if rc_toks <= 4_500 {
        if total_toks > 7_000 {
            return None;
        }
        Some("compcode_think_med_4k")
    } else if rc_toks <= 8_500 {
        if total_toks > 11_500 {
            return None;
        }
        Some("compcode_think_deep_8k")
    } else if rc_toks <= 14_000 {
        if total_toks > 16_384 {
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

/// Byte-range parallel scanner for `nvidia/Nemotron-Cascade-SFT-Stage-2/code/code_*.jsonl`
/// (`DeepSeek-R1-0528`, 14 shards, ~59.5 GiB). Splits each shard into ~256 MiB newline-aligned
/// byte ranges so all 24 cores stay saturated even on the 6-8 GiB shards.
fn scan_nemotron_cascade_sft2(
    dir: &Path,
    seed: u64,
    decontam: &V3DecontamIndex,
    rlvr_val: &RlvrValIndex,
    id_filter: &IdentityFilter,
    spill: &SpillStore,
) -> Result<(Vec<Item>, BTreeMap<String, usize>)> {
    let files = list_jsonl_files(dir);
    if files.is_empty() {
        eprintln!("[best-medhard-32k] Nemotron-Cascade-SFT2 dir empty/missing at {:?}; skipping.", dir);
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
        "[best-medhard-32k] scanning Nemotron-Cascade-SFT2/code (DeepSeek-R1-0528): {} shards ({:.2} GiB across {} byte-range chunks)...",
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
                if sc % 50_000 == 0 {
                    eprintln!(
                        "  [r1-0528] scanned={}k kept={}",
                        sc / 1000,
                        kept.load(Ordering::Relaxed)
                    );
                }
                let v: Value = match serde_json::from_str(line) {
                    Ok(x) => x,
                    Err(_) => {
                        bump("json_err");
                        continue;
                    }
                };
                let src_name = v.get("source").and_then(|x| x.as_str()).unwrap_or("unknown");
                if !matches!(src_name, "OpenCodeReasoning" | "TACO" | "apps") {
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

                let Some(close_idx) = raw_a.find("</think>") else {
                    bump("no_close_think");
                    continue;
                };
                let raw_rc = raw_a[..close_idx].trim_start();
                let raw_rc = raw_rc.strip_prefix("<think>").unwrap_or(raw_rc);
                let raw_ans = strip_answer_tags(&raw_a[close_idx + "</think>".len()..]);

                let u = sanitize_ultradata_turn(raw_u);
                let rc = normalize_prose_indent(&sanitize_crlf(raw_rc));
                let ans = strip_leading_empty_think(&raw_ans);

                if u.len() < 40 || ans.len() < 20 || rc.len() < 3_500 {
                    bump("too_short_or_easy");
                    continue;
                }
                if rc.len() > 165_000 || ans.len() > 36_000 {
                    bump("char_too_long");
                    continue;
                }
                if has_malformed_think_tag(&rc)
                    || has_malformed_think_tag(&ans)
                    || has_special_token_or_corrupt(&u)
                    || has_special_token_or_corrupt(&rc)
                    || has_special_token_or_corrupt(&ans)
                {
                    bump("corrupt_or_leaked_think");
                    continue;
                }
                if non_py_prompt_ac().is_match(&u) {
                    bump("non_py_prompt");
                    continue;
                }
                if !is_valid_python_solution(&ans)
                    || has_non_python_fence(&ans, true)
                    || has_code_stub_placeholder(&ans)
                    || cheat_table_ac().is_match(&ans)
                {
                    bump("non_py_or_bad_code");
                    continue;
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
                    continue;
                }
                if id_filter.is_contaminated(&u, false)
                    || id_filter.is_contaminated(&rc, false)
                    || id_filter.is_contaminated(&ans, false)
                {
                    bump("identity");
                    continue;
                }
                if has_heavy_prose_indent_bloat(&rc) {
                    bump("heavy_indent_bloat");
                    continue;
                }
                let hx = hesit_x100(&rc);
                if hx > 115 {
                    bump("r1_hesit_gt_115");
                    continue;
                }
                if pivot_ac().find_iter(&rc).count() > 14 {
                    bump("pivot_gt_14");
                    continue;
                }
                if decontam.is_contaminated(&u, None) || decontam.is_contaminated(&rc, None) || decontam.is_contaminated(&ans, None) || rlvr_val.hits(&u) {
                    bump("holdout_decontam");
                    continue;
                }

                let problem_hash = prob_hash_from_text(&u);
                let Some((is_fn, sys_opt, final_user, final_ans, _)) =
                    classify_and_format_compcode(&u, &ans, problem_hash, false)
                else {
                    bump("not_compcode_iface");
                    continue;
                };
                if decontam.is_contaminated(&final_user, None) || decontam.is_contaminated(&final_ans, None) || rlvr_val.hits(&final_user) {
                    bump("holdout_decontam");
                    continue;
                }

                let (out_convs, payload) = make_simple_payload(sys_opt, &final_user, &final_ans, Some(&rc));
                let (tokens, rc_toks) = count_conv_tokens(&out_convs);
                let Some(lane) = route_think_lane(rc_toks, tokens) else {
                    bump("tok_bounds");
                    continue;
                };
                if rc_toks <= 4_500 && hx > 155 {
                    bump("short_hesit_gt_155");
                    continue;
                }
                if check_reasoning_quality(&rc, true).is_err() {
                    bump("rep_loop");
                    continue;
                }
                if let Some(reason) = has_extra_cot_loop(&rc) {
                    bump(reason);
                    continue;
                }
                if rc_toks > 8_500 {
                    if word_u5(&rc) < 0.89 {
                        bump("long_global_u5_lt_089");
                        continue;
                    }
                    if word_u5(tail_slice(&rc, 4096)) < 0.92 {
                        bump("long_tail_u5_lt_092");
                        continue;
                    }
                }

                let payload_hash = sha64(payload.as_bytes());
                let priority = seeded_pri(seed ^ 0x0528_cafe_0001, problem_hash, payload_hash);
                kept.fetch_add(1, Ordering::Relaxed);
                let (id, payload_off, payload_len) = spill.store(&payload, true, true, &final_ans);
                local.push(Item {
                    id,
                    lane: lane.into(),
                    source: format!("r1_0528:{src_name}"),
                    teacher: 4,
                    thinking: true,
                    is_fn,
                    is_anchor: false,
                    needs_ast: true,
                    tokens,
                    reasoning_tokens: rc_toks,
                    hesit_x100: hx,
                    quality_tier: 0,
                    seen_tier: 0,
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
    for (v, d) in per_chunk {
        out.extend(v);
        for (k, c) in d {
            *total_drops.entry(k).or_insert(0) += c;
        }
    }
    eprintln!(
        "[best-medhard-32k] finished Nemotron-Cascade-SFT2 (R1-0528): scanned={} kept={} | drops={:?}",
        scanned.load(Ordering::Relaxed),
        out.len(),
        total_drops
    );
    Ok((out, total_drops))
}


/// 24-core scanner for `open-r1/codeforces-cots` (`solutions_py_decontaminated` + `solutions_w_editorials_py_decontaminated`).
/// Keeps ONLY Div1/Div2 C-J hard Codeforces problems with completed Python DeepSeek-R1 CoTs and 0 holdout overlap.
fn scan_codeforces_cots(
    dir: &Path,
    seed: u64,
    decontam: &V3DecontamIndex,
    rlvr_val: &RlvrValIndex,
    id_filter: &IdentityFilter,
    spill: &SpillStore,
) -> Result<(Vec<Item>, BTreeMap<String, usize>)> {
    if !dir.is_dir() {
        eprintln!("[ultrahard-32k] codeforces_cots dir not found at {:?}; skipping.", dir);
        return Ok((Vec::new(), BTreeMap::new()));
    }
    let mut files: Vec<(String, PathBuf)> = Vec::new();
    for sub in ["solutions_py_decontaminated", "solutions_w_editorials_py_decontaminated"] {
        let sd = dir.join(sub);
        if sd.is_dir() {
            if let Ok(rd) = fs::read_dir(&sd) {
                for ent in rd.flatten() {
                    let p = ent.path();
                    if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("parquet") {
                        let tag = if sub.contains("editorials") { "cf_ed" } else { "cf_py" };
                        files.push((tag.to_string(), p));
                    }
                }
            }
        }
    }
    files.sort_by(|a, b| a.1.cmp(&b.1));
    eprintln!("[ultrahard-32k] scanning codeforces_cots ({} parquet shards, C-J Hard filter)...", files.len());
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
                let idx_col = batch.column_by_name("index").and_then(|c| c.as_any().downcast_ref::<StringArray>());
                let fr_col = batch.column_by_name("finish_reason").and_then(|c| c.as_any().downcast_ref::<StringArray>());
                let pr_col = batch.column_by_name("prompt").and_then(|c| c.as_any().downcast_ref::<StringArray>());
                let gen_col = batch.column_by_name("generation").and_then(|c| c.as_any().downcast_ref::<StringArray>());
                let (Some(idx_a), Some(fr_a), Some(pr_a), Some(gen_a)) = (idx_col, fr_col, pr_col, gen_col) else {
                    bump("missing_cols");
                    continue;
                };
                for r in 0..batch.num_rows() {
                    scanned.fetch_add(1, Ordering::Relaxed);
                    if fr_a.is_null(r) || fr_a.value(r) != "stop" {
                        bump("not_stop");
                        continue;
                    }
                    let prob_idx = if idx_a.is_null(r) { "" } else { idx_a.value(r).trim() };
                    let first_ch = prob_idx.chars().next().unwrap_or('A').to_ascii_uppercase();
                    if !matches!(first_ch, 'C' | 'D' | 'E' | 'F' | 'G' | 'H' | 'I' | 'J') {
                        bump("easy_ab_skip");
                        continue;
                    }
                    if pr_a.is_null(r) || gen_a.is_null(r) {
                        bump("null_text");
                        continue;
                    }
                    let raw_u = pr_a.value(r);
                    let raw_a = gen_a.value(r);
                    let Some(close_idx) = raw_a.find("</think>") else {
                        bump("no_close_think");
                        continue;
                    };
                    let raw_rc = raw_a[..close_idx].trim_start();
                    let raw_rc = raw_rc.strip_prefix("<think>").unwrap_or(raw_rc);
                    let raw_ans = strip_answer_tags(&raw_a[close_idx + "</think>".len()..]);

                    let u = sanitize_ultradata_turn(raw_u);
                    let rc = normalize_prose_indent(&sanitize_crlf(raw_rc));
                    let ans = strip_leading_empty_think(&raw_ans);

                    if u.len() < 40 || ans.len() < 20 || rc.len() < 3_500 {
                        bump("too_short_or_easy");
                        continue;
                    }
                    if rc.len() > 165_000 || ans.len() > 36_000 {
                        bump("char_too_long");
                        continue;
                    }
                    if has_malformed_think_tag(&rc)
                        || has_malformed_think_tag(&ans)
                        || has_special_token_or_corrupt(&u)
                        || has_special_token_or_corrupt(&rc)
                        || has_special_token_or_corrupt(&ans)
                    {
                        bump("corrupt_or_leaked_think");
                        continue;
                    }
                    if !is_valid_python_solution(&ans)
                        || has_non_python_fence(&ans, true)
                        || has_code_stub_placeholder(&ans)
                        || cheat_table_ac().is_match(&ans)
                    {
                        bump("non_py_or_bad_code");
                        continue;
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
                        continue;
                    }
                    if id_filter.is_contaminated(&u, false)
                        || id_filter.is_contaminated(&rc, false)
                        || id_filter.is_contaminated(&ans, false)
                    {
                        bump("identity");
                        continue;
                    }
                    let hx = hesit_x100(&rc);
                    if hx > 135 {
                        bump("hesit_gt_135");
                        continue;
                    }
                    if pivot_ac().find_iter(&rc).count() > 16 {
                        bump("pivot_gt_16");
                        continue;
                    }
                    if decontam.is_contaminated(&u, None)
                        || decontam.is_contaminated(&rc, None)
                        || decontam.is_contaminated(&ans, None)
                        || rlvr_val.hits(&u)
                    {
                        bump("holdout_decontam");
                        continue;
                    }

                    let problem_hash = prob_hash_from_text(&u);
                    let Some((is_fn, sys_opt, final_user, final_ans, _)) =
                        classify_and_format_compcode(&u, &ans, problem_hash, false)
                    else {
                        bump("not_compcode_iface");
                        continue;
                    };
                    if decontam.is_contaminated(&final_user, None)
                        || decontam.is_contaminated(&final_ans, None)
                        || rlvr_val.hits(&final_user)
                    {
                        bump("holdout_decontam");
                        continue;
                    }

                    let (out_convs, payload) = make_simple_payload(sys_opt, &final_user, &final_ans, Some(&rc));
                    let (tokens, rc_toks) = count_conv_tokens(&out_convs);
                    let Some(lane) = route_think_lane(rc_toks, tokens) else {
                        bump("tok_bounds");
                        continue;
                    };
                    if check_reasoning_quality(&rc, true).is_err() {
                        bump("rep_loop");
                        continue;
                    }
                    if let Some(reason) = has_extra_cot_loop(&rc) {
                        bump(reason);
                        continue;
                    }
                    if rc_toks > 8_500 {
                        if word_u5(&rc) < 0.88 {
                            bump("long_global_u5_lt_088");
                            continue;
                        }
                        if word_u5(tail_slice(&rc, 4096)) < 0.91 {
                            bump("long_tail_u5_lt_091");
                            continue;
                        }
                    }

                    let payload_hash = sha64(payload.as_bytes());
                    let priority = seeded_pri(seed ^ 0xcf00_5123_0001, problem_hash, payload_hash);
                    kept.fetch_add(1, Ordering::Relaxed);
                    let (id, payload_off, payload_len) = spill.store(&payload, true, true, &final_ans);
                    local.push(Item {
                        id,
                        lane: lane.into(),
                        source: format!("{tag}:{first_ch}"),
                        teacher: 4, // Group with frontier R1-0528 hard tier
                        thinking: true,
                        is_fn,
                        is_anchor: false,
                        needs_ast: true,
                        tokens,
                        reasoning_tokens: rc_toks,
                        hesit_x100: hx,
                        quality_tier: 0,
                        seen_tier: 0,
                        problem_hash,
                        payload_hash,
                        priority,
                        payload_off,
                        payload_len,
                    });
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
        "[ultrahard-32k] finished codeforces_cots: scanned={} kept={} | drops={:?}",
        scanned.load(Ordering::Relaxed),
        out.len(),
        total_drops
    );
    Ok((out, total_drops))
}

/// True 24-core parallel scanner for the single 12.47 GiB `AM-Thinking-v1-Distilled/code.jsonl`.
/// Splits file into `num_chunks` newline-aligned byte ranges processed concurrently by Rayon.
fn scan_am_thinking_code(
    path: &Path,
    num_chunks: usize,
    seed: u64,
    decontam: &V3DecontamIndex,
    rlvr_val: &RlvrValIndex,
    id_filter: &IdentityFilter,
    spill: &SpillStore,
) -> Result<(Vec<Item>, BTreeMap<String, usize>)> {
    if !path.is_file() {
        eprintln!("[best-medhard-32k] AM-Thinking file not found at {:?}; skipping.", path);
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
        "[best-medhard-32k] scanning AM-Thinking code.jsonl ({:.2} GiB across {} byte-range chunks)...",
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
                if sc % 50_000 == 0 {
                    eprintln!(
                        "  [am-thinking] scanned={}k kept={}",
                        sc / 1000,
                        kept.load(Ordering::Relaxed)
                    );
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

                let u = sanitize_ultradata_turn(raw_u);
                let rc = sanitize_crlf(raw_rc);
                let ans = strip_leading_empty_think(&raw_ans);

                if u.len() < 40 || ans.len() < 20 || rc.len() < 3_500 {
                    bump("too_short_or_easy");
                    continue;
                }
                if rc.len() > 165_000 || ans.len() > 36_000 {
                    bump("char_too_long");
                    continue;
                }
                if has_malformed_think_tag(&rc)
                    || has_malformed_think_tag(&ans)
                    || has_special_token_or_corrupt(&u)
                    || has_special_token_or_corrupt(&rc)
                    || has_special_token_or_corrupt(&ans)
                {
                    bump("corrupt_or_leaked_think");
                    continue;
                }
                if non_py_prompt_ac().is_match(&u) {
                    bump("non_py_prompt");
                    continue;
                }
                if !is_valid_python_solution(&ans)
                    || has_non_python_fence(&ans, true)
                    || has_code_stub_placeholder(&ans)
                    || cheat_table_ac().is_match(&ans)
                {
                    bump("non_py_or_bad_code");
                    continue;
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
                    continue;
                }
                if id_filter.is_contaminated(&u, false)
                    || id_filter.is_contaminated(&rc, false)
                    || id_filter.is_contaminated(&ans, false)
                {
                    bump("identity");
                    continue;
                }
                if has_heavy_prose_indent_bloat(&rc) {
                    bump("heavy_indent_bloat");
                    continue;
                }
                let hx = hesit_x100(&rc);
                if hx > 125 {
                    bump("hesit_gt_125");
                    continue;
                }
                if pivot_ac().find_iter(&rc).count() > 14 {
                    bump("pivot_gt_14");
                    continue;
                }
                if decontam.is_contaminated(&u, None) || decontam.is_contaminated(&rc, None) || decontam.is_contaminated(&ans, None) || rlvr_val.hits(&u) {
                    bump("holdout_decontam");
                    continue;
                }

                let problem_hash = prob_hash_from_text(&u);
                let Some((is_fn, sys_opt, final_user, final_ans, _is_strict_cc)) =
                    classify_and_format_compcode(&u, &ans, problem_hash, false)
                else {
                    bump("not_compcode_iface");
                    continue;
                };
                if decontam.is_contaminated(&final_user, None) || decontam.is_contaminated(&final_ans, None) || rlvr_val.hits(&final_user) {
                    bump("holdout_decontam");
                    continue;
                }

                let (out_convs, payload) = make_simple_payload(sys_opt, &final_user, &final_ans, Some(&rc));
                let (tokens, rc_toks) = count_conv_tokens(&out_convs);
                let Some(lane) = route_think_lane(rc_toks, tokens) else {
                    bump("tok_bounds");
                    continue;
                };
                if rc_toks <= 4_500 && hx > 155 {
                    bump("short_hesit_gt_155");
                    continue;
                }
                if check_reasoning_quality(&rc, true).is_err() {
                    bump("rep_loop");
                    continue;
                }
                if let Some(reason) = has_extra_cot_loop(&rc) {
                    bump(reason);
                    continue;
                }
                if rc_toks > 8_500 {
                    if word_u5(&rc) < 0.89 {
                        bump("long_global_u5_lt_089");
                        continue;
                    }
                    if word_u5(tail_slice(&rc, 4096)) < 0.92 {
                        bump("long_tail_u5_lt_092");
                        continue;
                    }
                }

                let payload_hash = sha64(payload.as_bytes());
                let priority = seeded_pri(seed ^ 0x414d_5448_0001, problem_hash, payload_hash);
                kept.fetch_add(1, Ordering::Relaxed);
                let (id, payload_off, payload_len) = spill.store(&payload, true, true, &final_ans);
                local.push(Item {
                    id,
                    lane: lane.into(),
                    source: "am_thinking:code".into(),
                    teacher: 1,
                    thinking: true,
                    is_fn,
                    is_anchor: false,
                    needs_ast: true,
                    tokens,
                    reasoning_tokens: rc_toks,
                    hesit_x100: hx,
                    quality_tier: 0,
                    seen_tier: 0,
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
    for (v, d) in per_chunk {
        out.extend(v);
        for (k, c) in d {
            *total_drops.entry(k).or_insert(0) += c;
        }
    }
    eprintln!(
        "[best-medhard-32k] finished AM-Thinking code.jsonl: scanned={} kept={} | drops={:?}",
        scanned.load(Ordering::Relaxed),
        out.len(),
        total_drops
    );
    Ok((out, total_drops))
}

fn scan_ultradata_think_code(
    dir: &Path,
    seed: u64,
    decontam: &V3DecontamIndex,
    rlvr_val: &RlvrValIndex,
    id_filter: &IdentityFilter,
    spill: &SpillStore,
) -> Result<(Vec<Item>, BTreeMap<String, usize>)> {
    let files = list_jsonl_files(dir);
    eprintln!("[best-medhard-32k] scanning UltraData think/Code: {} shards...", files.len());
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
                if !matches!(src_name, "OpenCodeReasoning" | "OpenCodeReasoning-2" | "rStar-Coder") {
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

                let u = sanitize_ultradata_turn(raw_u);
                let ans = strip_leading_empty_think(raw_a);
                let rc = sanitize_crlf(raw_rc);

                if u.len() < 40 || ans.len() < 20 || rc.len() < 3_500 {
                    bump("too_short_or_easy");
                    continue;
                }
                if rc.len() > 165_000 || ans.len() > 36_000 {
                    bump("char_too_long");
                    continue;
                }
                if has_malformed_think_tag(&rc)
                    || has_malformed_think_tag(&ans)
                    || has_special_token_or_corrupt(&u)
                    || has_special_token_or_corrupt(&rc)
                    || has_special_token_or_corrupt(&ans)
                {
                    bump("corrupt_or_leaked_think");
                    continue;
                }
                if non_py_prompt_ac().is_match(&u) {
                    bump("non_py_prompt");
                    continue;
                }
                if !is_valid_python_solution(&ans)
                    || has_non_python_fence(&ans, true)
                    || has_code_stub_placeholder(&ans)
                    || cheat_table_ac().is_match(&ans)
                {
                    bump("non_py_or_bad_code");
                    continue;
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
                    continue;
                }
                if id_filter.is_contaminated(&u, false)
                    || id_filter.is_contaminated(&rc, false)
                    || id_filter.is_contaminated(&ans, false)
                {
                    bump("identity");
                    continue;
                }
                if has_heavy_prose_indent_bloat(&rc) {
                    bump("heavy_indent_bloat");
                    continue;
                }
                let hx = hesit_x100(&rc);
                if hx > 125 {
                    bump("hesit_gt_125");
                    continue;
                }
                if pivot_ac().find_iter(&rc).count() > 14 {
                    bump("pivot_gt_14");
                    continue;
                }
                if decontam.is_contaminated(&u, None) || decontam.is_contaminated(&rc, None) || decontam.is_contaminated(&ans, None) || rlvr_val.hits(&u) {
                    bump("holdout_decontam");
                    continue;
                }

                let problem_hash = prob_hash_from_text(&u);
                let Some((is_fn, sys_opt, final_user, final_ans, _)) =
                    classify_and_format_compcode(&u, &ans, problem_hash, false)
                else {
                    bump("not_compcode_iface");
                    continue;
                };
                if decontam.is_contaminated(&final_user, None) || decontam.is_contaminated(&final_ans, None) || rlvr_val.hits(&final_user) {
                    bump("holdout_decontam");
                    continue;
                }

                let (convs, payload) = make_simple_payload(sys_opt, &final_user, &final_ans, Some(&rc));
                let (tokens, rc_toks) = count_conv_tokens(&convs);
                let Some(lane) = route_think_lane(rc_toks, tokens) else {
                    bump("tok_bounds");
                    continue;
                };
                if rc_toks <= 4_500 && hx > 155 {
                    bump("short_hesit_gt_155");
                    continue;
                }
                if check_reasoning_quality(&rc, true).is_err() {
                    bump("rep_loop");
                    continue;
                }
                if let Some(reason) = has_extra_cot_loop(&rc) {
                    bump(reason);
                    continue;
                }
                if rc_toks > 8_500 {
                    if word_u5(&rc) < 0.89 {
                        bump("long_global_u5_lt_089");
                        continue;
                    }
                    if word_u5(tail_slice(&rc, 4096)) < 0.92 {
                        bump("long_tail_u5_lt_092");
                        continue;
                    }
                }

                let payload_hash = sha64(payload.as_bytes());
                let priority = seeded_pri(seed, problem_hash, payload_hash);
                kept.fetch_add(1, Ordering::Relaxed);
                let (id, payload_off, payload_len) = spill.store(&payload, true, true, &final_ans);
                local.push(Item {
                    id,
                    lane: lane.into(),
                    source: format!("ud_think:{src_name}"),
                    teacher: 2,
                    thinking: true,
                    is_fn,
                    is_anchor: false,
                    needs_ast: true,
                    tokens,
                    reasoning_tokens: rc_toks,
                    hesit_x100: hx,
                    quality_tier: 0,
                    seen_tier: 0,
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
    eprintln!(
        "[best-medhard-32k] finished UltraData think/Code: scanned={} kept={} | drops={:?}",
        scanned.load(Ordering::Relaxed),
        out.len(),
        total_drops
    );
    Ok((out, total_drops))
}

fn scan_ultradata_nothink_code(
    dir: &Path,
    seed: u64,
    decontam: &V3DecontamIndex,
    rlvr_val: &RlvrValIndex,
    id_filter: &IdentityFilter,
    spill: &SpillStore,
) -> Result<(Vec<Item>, BTreeMap<String, usize>)> {
    let files = list_jsonl_files(dir);
    eprintln!("[best-medhard-32k] scanning UltraData no_think/Code: {} shards...", files.len());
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
                let Some((is_fn, sys_opt, final_user, final_ans, is_strict_cc)) =
                    classify_and_format_compcode(&u, &ans, problem_hash, !is_core)
                else {
                    bump("not_compcode_iface"); continue;
                };
                if decontam.is_contaminated(&final_user, None) || decontam.is_contaminated(&final_ans, None) || rlvr_val.hits(&final_user) {
                    bump("holdout_decontam"); continue;
                }
                let (convs, payload) = make_simple_payload(sys_opt, &final_user, &final_ans, None);
                let (tokens, _) = count_conv_tokens(&convs);
                if tokens < 48 || tokens > 4_096 { bump("tok_bounds"); continue; }
                let lane = if is_core && is_strict_cc {
                    if is_fn { "compcode_nothink_fn" } else { "compcode_nothink_stdio" }
                } else {
                    "python_general_code"
                };
                let payload_hash = sha64(payload.as_bytes());
                let priority = seeded_pri(seed, problem_hash, payload_hash);
                let (id, payload_off, payload_len) = spill.store(&payload, true, is_core && is_strict_cc, &final_ans);
                local.push(Item {
                    id,
                    lane: lane.into(),
                    source: format!("ud_nothink:{src_name}"),
                    teacher: 2,
                    thinking: false,
                    is_fn,
                    is_anchor: false,
                    needs_ast: true,
                    tokens,
                    reasoning_tokens: 0,
                    hesit_x100: 0,
                    quality_tier: 1,
                    seen_tier: 0,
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
    eprintln!("[best-medhard-32k] finished UltraData no_think/Code: kept={} | drops={:?}", out.len(), total_drops);
    Ok((out, total_drops))
}

/// Scan 100% WASI-verified on-policy RLVR + Hint-Guided SDPO JSONL files.
fn scan_onpolicy_verified(
    paths: &[PathBuf],
    seed: u64,
    decontam: &V3DecontamIndex,
    rlvr_val: &RlvrValIndex,
    id_filter: &IdentityFilter,
    spill: &SpillStore,
) -> Result<(Vec<Item>, BTreeMap<String, usize>)> {
    let mut lines_all: Vec<(String, String)> = Vec::new();
    for p in paths {
        if !p.is_file() {
            eprintln!("[best-medhard-32k] on-policy file not present (skipping): {:?}", p);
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
    eprintln!("[best-medhard-32k] scanning {} on-policy WASI-verified RLVR/SDPO traces...", lines_all.len());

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
                    "system" => {
                        if let Some(c) = m.get("content").and_then(|x| x.as_str()) {
                            sys_s = c.to_string();
                        }
                    }
                    "user" => {
                        if let Some(c) = m.get("content").and_then(|x| x.as_str()) {
                            u_s = c.to_string();
                        }
                    }
                    "assistant" => {
                        if let Some(c) = m.get("content").and_then(|x| x.as_str()) {
                            a_s = c.to_string();
                        }
                        if let Some(rc) = m.get("reasoning_content").and_then(|x| x.as_str()) {
                            rc_s = rc.to_string();
                        }
                    }
                    _ => {}
                }
            }
            let u = sanitize_crlf(&u_s);
            let ans = strip_leading_empty_think(&a_s);
            let rc = sanitize_crlf(&rc_s);
            let thinking = !rc.trim().is_empty();
            if u.len() < 40 || ans.len() < 20 {
                return (None, Some("too_short"));
            }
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
            if decontam.is_contaminated(&u, None) || decontam.is_contaminated(&rc, None) || decontam.is_contaminated(&ans, None) || rlvr_val.hits(&u) {
                return (None, Some("holdout_decontam"));
            }
            let mut hx = 0u32;
            if thinking {
                if rc.len() < 120 {
                    return (None, Some("short_rc"));
                }
                hx = hesit_x100(&rc);
                if hx > 175 {
                    return (None, Some("hesit_gt_175"));
                }
                if check_reasoning_quality(&rc, true).is_err() {
                    return (None, Some("rep_loop"));
                }
                if let Some(reason) = has_extra_cot_loop(&rc) {
                    return (None, Some(reason));
                }
            }
            let sys_opt = if sys_s.trim().is_empty() { None } else { Some(sys_s.as_str()) };
            let (out_convs, payload) = make_simple_payload(sys_opt, &u, &ans, if thinking { Some(&rc) } else { None });
            let (tokens, rc_toks) = count_conv_tokens(&out_convs);
            if !thinking || tokens < 64 || tokens > 32_500 {
                return (None, Some("tok_bounds_or_nothink"));
            }
            let diff = v.get("difficulty").and_then(|x| x.as_str()).unwrap_or("unknown");
            if diff == "easy" || (diff != "hard" && diff != "medium" && rc_toks < 800) {
                return (None, Some("easy_or_short_onpolicy"));
            }
            let is_fn = v.get("is_fn_call").and_then(|x| x.as_bool()).unwrap_or_else(|| {
                detect_fn_starter(&u, None, &ans) || u.contains("class Solution")
            });
            let src = v
                .get("source")
                .and_then(|x| x.as_str())
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("onpolicy:{tag}:{diff}"));
            let problem_hash = prob_hash_from_text(&u);
            let payload_hash = sha64(payload.as_bytes());
            let priority = seeded_pri(seed ^ 0x0901_cafe, problem_hash, payload_hash);
            let lane = if thinking {
                "onpolicy_verified_rlvr_sdpo"
            } else if is_fn {
                "compcode_nothink_fn"
            } else {
                "compcode_nothink_stdio"
            };
            let (id, payload_off, payload_len) = spill.store(&payload, true, true, &ans);
            (
                Some(Item {
                    id,
                    lane: lane.into(),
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
                    seen_tier: 0,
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
        if let Some(it) = it_opt {
            out.push(it);
        }
        if let Some(d) = d_opt {
            *drops.entry(d.to_string()).or_insert(0) += 1;
        }
    }
    eprintln!("[best-medhard-32k] finished on-policy RLVR/SDPO: kept={} | drops={:?}", out.len(), drops);
    Ok((out, drops))
}

fn scan_s1_anchors(
    dir: &Path,
    seed: u64,
    decontam: &V3DecontamIndex,
    rlvr_val: &RlvrValIndex,
    id_filter: &IdentityFilter,
    spill: &SpillStore,
) -> Result<(Vec<Item>, BTreeMap<String, usize>)> {
    let jdir = dir.join("train_jsonl");
    let pdir = dir.join("provenance");
    if !jdir.exists() || !pdir.exists() {
        return Ok((Vec::new(), BTreeMap::new()));
    }
    let jfiles = list_jsonl_files(&jdir);
    let pairs: Vec<(PathBuf, PathBuf)> = jfiles
        .into_iter()
        .filter_map(|jp| {
            let pp = pdir.join(jp.file_name()?);
            if pp.is_file() { Some((jp, pp)) } else { None }
        })
        .collect();
    eprintln!("[best-medhard-32k] scanning s1 lean anchors ({} paired shards)...", pairs.len());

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
                        if let Some(c) = m.get("content").and_then(|x| x.as_str()) {
                            u_txt.push_str(c);
                            u_txt.push('\n');
                        }
                    } else if r == "assistant" {
                        if let Some(c) = m.get("content").and_then(|x| x.as_str()) {
                            a_txt.push_str(c);
                            a_txt.push('\n');
                        }
                        if let Some(rc) = m.get("reasoning_content").and_then(|x| x.as_str()) {
                            rc_txt.push_str(rc);
                            rc_txt.push('\n');
                        }
                    }
                }
                let is_anchor = raw_lane == "identity_instinct";
                if !is_anchor {
                    if decontam.is_contaminated(&u_txt, None) || decontam.is_contaminated(&a_txt, None) || decontam.is_contaminated(&rc_txt, None) || rlvr_val.hits(&u_txt) {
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
                if thinking {
                    hx = hesit_x100(rc_trim);
                    if hx > 145 { bump("hesit"); continue; }
                    if !is_anchor {
                        if check_reasoning_quality(rc_trim, true).is_err() { bump("rep"); continue; }
                        if let Some(r) = has_extra_cot_loop(rc_trim) { bump(r); continue; }
                    }
                }
                let mapped_lane = match raw_lane {
                    "identity_instinct" => "identity_instinct",
                    "compcode_debug_and_trace" => "compcode_debug_and_trace",
                    "python_general_code" | "python_code_replay" => "python_general_code",
                    "math_reasoning_combo" | "math_think" => {
                        if thinking && reasoning_tokens > 2_500 { bump("math_trim"); continue; }
                        "math_reasoning_combo"
                    }
                    "en_stem_and_if" => {
                        if thinking && reasoning_tokens > 2_048 { bump("en_trim"); continue; }
                        "en_stem_and_if"
                    }
                    "zh_bilingual" => {
                        if thinking && reasoning_tokens > 2_048 { bump("zh_trim"); continue; }
                        "zh_bilingual"
                    }
                    "tool_calling" => {
                        if thinking && reasoning_tokens > 1_536 { bump("tool_trim"); continue; }
                        "tool_calling"
                    }
                    _ => continue,
                };
                let is_fn = pv.get("is_fn").and_then(|x| x.as_bool()).unwrap_or(false);
                let payload = jl.trim().to_string();
                let payload_hash = sha64(payload.as_bytes());
                let problem_hash = prob_hash_from_text(&u_txt);
                let priority = seeded_pri(seed, problem_hash, payload_hash);
                let (id, payload_off, payload_len) = spill.store(&payload, false, false, "");
                items.push(Item {
                    id,
                    lane: mapped_lane.into(),
                    source: format!("s1:{raw_src}"),
                    teacher: 3,
                    thinking,
                    is_fn,
                    is_anchor,
                    needs_ast: false,
                    tokens,
                    reasoning_tokens,
                    hesit_x100: hx,
                    quality_tier: 0,
                    seen_tier: 0,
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
    eprintln!("[best-medhard-32k] finished s1 anchors: kept={}", out.len());
    Ok((out, total_drops))
}

fn run_ast_batch_filter(
    root: &Path,
    in_path: &Path,
    items: Vec<Item>,
    workers: usize,
) -> Result<(Vec<Item>, usize, usize)> {
    let tmp_dir = root.join("tmp");
    let bad_path = tmp_dir.join("ultrahard_32k_v1_ast_bad.txt");
    let _ = fs::remove_file(&bad_path);

    let live_ids: HashSet<usize> = items.iter().filter(|x| x.needs_ast).map(|x| x.id).collect();
    let checked = live_ids.len();
    if checked == 0 {
        let _ = fs::remove_file(in_path);
        return Ok((items, 0, 0));
    }
    eprintln!("[best-medhard-32k] running {}-worker Python ast.parse() on spilled candidates (live={})...", workers, checked);
    let script = root.join("scripts/data_builder/ast_check_batch.py");
    let status = Command::new("python")
        .arg(&script)
        .arg(in_path)
        .arg(&bad_path)
        .arg("--workers")
        .arg(workers.to_string())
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
        "[best-medhard-32k] AST check complete: checked={} failed={} pass_rate={:.2}%",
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
    prefer_crisp: bool,
    target_fn_share: Option<f64>,
    target_think_share: Option<f64>,
    target_r1_share: Option<f64>,
    allow_repeat: usize,
}

fn select_subset(
    cands: &[&Item],
    budget: usize,
    max_per_prob: usize,
    global_max_per_prob: usize,
    lane_pc: &mut HashMap<u64, usize>,
    global_pc: &mut HashMap<u64, usize>,
    used_pay: &mut HashSet<u64>,
    out: &mut Vec<Item>,
    allow_repeat: usize,
) -> usize {
    let mut toks = 0usize;
    let mut pass0_items: Vec<&Item> = Vec::new();
    for &it in cands {
        if toks >= budget {
            break;
        }
        if !it.is_anchor {
            if used_pay.contains(&it.payload_hash) {
                continue;
            }
            let lc = lane_pc.get(&it.problem_hash).copied().unwrap_or(0);
            let gc = global_pc.get(&it.problem_hash).copied().unwrap_or(0);
            if lc >= max_per_prob || gc >= global_max_per_prob {
                continue;
            }
            used_pay.insert(it.payload_hash);
            *lane_pc.entry(it.problem_hash).or_insert(0) += 1;
            *global_pc.entry(it.problem_hash).or_insert(0) += 1;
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
            out.push(it.clone());
            toks += it.tokens;
        }
    }
    toks
}

fn select_pool_with_fn(
    pool: &[&Item],
    budget: usize,
    rule: &Rule,
    global_max_per_prob: usize,
    lane_pc: &mut HashMap<u64, usize>,
    global_pc: &mut HashMap<u64, usize>,
    used_pay: &mut HashSet<u64>,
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
        got += select_subset(&tp, tb, rule.max_per_prob, global_max_per_prob, lane_pc, global_pc, used_pay, out, rule.allow_repeat);
        got += select_subset(&np, nb, rule.max_per_prob, global_max_per_prob, lane_pc, global_pc, used_pay, out, rule.allow_repeat);
        if got < budget {
            got += select_subset(pool, budget - got, rule.max_per_prob, global_max_per_prob, lane_pc, global_pc, used_pay, out, 1);
        }
    } else if let Some(fs) = rule.target_fn_share {
        let fb = ((budget as f64) * fs).round() as usize;
        let sb = budget.saturating_sub(fb);
        let fp: Vec<&Item> = pool.iter().copied().filter(|x| x.is_fn).collect();
        let sp: Vec<&Item> = pool.iter().copied().filter(|x| !x.is_fn).collect();
        got += select_subset(&fp, fb, rule.max_per_prob, global_max_per_prob, lane_pc, global_pc, used_pay, out, rule.allow_repeat);
        got += select_subset(&sp, sb, rule.max_per_prob, global_max_per_prob, lane_pc, global_pc, used_pay, out, rule.allow_repeat);
        if got < budget {
            got += select_subset(pool, budget - got, rule.max_per_prob, global_max_per_prob, lane_pc, global_pc, used_pay, out, 1);
        }
    } else {
        got += select_subset(pool, budget, rule.max_per_prob, global_max_per_prob, lane_pc, global_pc, used_pay, out, rule.allow_repeat);
    }
    got
}

fn select_all(
    by_lane: &HashMap<String, Vec<&Item>>,
    rules: &[Rule],
    global_max_per_prob: usize,
) -> (Vec<Item>, serde_json::Map<String, Value>) {
    let mut global_pc: HashMap<u64, usize> = HashMap::new();
    let mut used_pay: HashSet<u64> = HashSet::new();
    let mut selected: Vec<Item> = Vec::new();
    let mut report = serde_json::Map::new();

    eprintln!("\n=== INSTINCT V3 SFT BEST MEDHARD 32K SELECTION (UNSEEN-FIRST) ===");
    for rule in rules {
        let mut pool: Vec<&Item> = Vec::new();
        for &ln in rule.src_lanes {
            if let Some(v) = by_lane.get(ln) {
                pool.extend(v.iter().copied());
            }
        }
        if rule.prefer_crisp {
            // Unseen-first (seen_tier 0 -> 1 -> 2), then UltraData/AM-Thinking (quality_tier 0) before R1 (1), then crisp hesitation
            pool.sort_unstable_by_key(|x| (x.seen_tier, x.quality_tier, x.hesit_x100 / 35, x.priority));
        } else {
            pool.sort_unstable_by_key(|x| (x.seen_tier, x.quality_tier, x.priority));
        }

        let start = selected.len();
        let mut lane_pc: HashMap<u64, usize> = HashMap::new();
        let mut used_toks = 0usize;

        if let Some(r1_cap_share) = rule.target_r1_share {
            // Primary: clean UltraData-2605 + AM-Thinking (teacher != 4); Secondary: ultra-strict non-bloated R1-0528 (<= r1_cap_share)
            let primary_pool: Vec<&Item> = pool.iter().copied().filter(|x| x.teacher != 4).collect();
            let r1_pool: Vec<&Item> = pool.iter().copied().filter(|x| x.teacher == 4).collect();
            let r1_b = ((rule.target_tokens as f64) * r1_cap_share).round() as usize;
            let pri_b = rule.target_tokens.saturating_sub(r1_b);
            used_toks += select_pool_with_fn(&primary_pool, pri_b, rule, global_max_per_prob, &mut lane_pc, &mut global_pc, &mut used_pay, &mut selected);
            used_toks += select_pool_with_fn(&r1_pool, r1_b, rule, global_max_per_prob, &mut lane_pc, &mut global_pc, &mut used_pay, &mut selected);
            if used_toks < rule.target_tokens {
                used_toks += select_pool_with_fn(&primary_pool, rule.target_tokens - used_toks, rule, global_max_per_prob, &mut lane_pc, &mut global_pc, &mut used_pay, &mut selected);
            }
            if used_toks < rule.target_tokens {
                used_toks += select_pool_with_fn(&r1_pool, rule.target_tokens - used_toks, rule, global_max_per_prob, &mut lane_pc, &mut global_pc, &mut used_pay, &mut selected);
            }
        } else {
            used_toks += select_pool_with_fn(&pool, rule.target_tokens, rule, global_max_per_prob, &mut lane_pc, &mut global_pc, &mut used_pay, &mut selected);
        }

        let slice = &selected[start..];
        let fn_toks: usize = slice.iter().filter(|x| x.is_fn).map(|x| x.tokens).sum();
        let th_toks: usize = slice.iter().filter(|x| x.thinking).map(|x| x.tokens).sum();
        let r1_toks: usize = slice.iter().filter(|x| x.teacher == 4).map(|x| x.tokens).sum();
        let am_toks: usize = slice.iter().filter(|x| x.teacher == 1).map(|x| x.tokens).sum();
        let ud_toks: usize = slice.iter().filter(|x| x.teacher == 2).map(|x| x.tokens).sum();
        let op_toks: usize = slice.iter().filter(|x| x.teacher == 0).map(|x| x.tokens).sum();
        let unseen_toks: usize = slice.iter().filter(|x| x.seen_tier == 0).map(|x| x.tokens).sum();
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
            "  {:28} | {:6.1}M / {:5.1}M ({:5.1}%) | rows={:6} | probs={:5} | r1={:4.1}% am={:4.1}% ud={:4.1}% op={:4.1}% | unseen={:4.1}% | fn={:4.1}% | rt p50={:5} p90={:5} | h={:.2}",
            rule.out_lane,
            used_toks as f64 / 1e6,
            rule.target_tokens as f64 / 1e6,
            100.0 * used_toks as f64 / rule.target_tokens.max(1) as f64,
            slice.len(),
            uniq_probs.len(),
            100.0 * r1_toks as f64 / used_toks.max(1) as f64,
            100.0 * am_toks as f64 / used_toks.max(1) as f64,
            100.0 * ud_toks as f64 / used_toks.max(1) as f64,
            100.0 * op_toks as f64 / used_toks.max(1) as f64,
            100.0 * unseen_toks as f64 / used_toks.max(1) as f64,
            100.0 * fn_toks as f64 / used_toks.max(1) as f64,
            p50,
            p90,
            avg_h
        );
        report.insert(
            rule.out_lane.to_string(),
            json!({
                "target_tokens": rule.target_tokens,
                "selected_tokens": used_toks,
                "selected_rows": slice.len(),
                "unique_problems": uniq_probs.len(),
                "r1_0528_tokens": r1_toks,
                "am_thinking_tokens": am_toks,
                "ultradata_tokens": ud_toks,
                "onpolicy_tokens": op_toks,
                "unseen_tokens": unseen_toks,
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

fn load_exclude_hashes(path: &Path) -> Result<HashSet<u64>> {
    let mut set = HashSet::new();
    if !path.is_file() {
        return Ok(set);
    }
    for line in BufReader::new(File::open(path)?).lines() {
        let t = line?;
        if let Ok(h) = u64::from_str_radix(t.trim(), 16) {
            set.insert(h);
        }
    }
    Ok(set)
}

fn main() -> Result<()> {
    let args = Args::parse();
    let t0 = Instant::now();
    rayon::ThreadPoolBuilder::new().num_threads(args.threads).build_global()?;
    let tok_bytes = fs::read(&args.tokenizer).context("read tokenizer.json")?;
    TOKENIZER_BYTES.set(tok_bytes).unwrap();

    eprintln!("[best-medhard-32k] loading holdouts & RLVR v2 val index...");
    let decontam = V3DecontamIndex::from_file(&args.holdouts)?;
    let (h_tot, h_det, _) = decontam.self_test(&args.holdouts)?;
    eprintln!("[best-medhard-32k] holdouts self-test: {}/{}", h_det, h_tot);
    anyhow::ensure!(h_tot > 0 && h_det == h_tot, "holdout self-test failed");
    let rlvr_val = RlvrValIndex::from_file(&args.rlvr_val)?;
    let id_filter = IdentityFilter::new();

    let tmp_dir = args.root.join("tmp");
    fs::create_dir_all(&tmp_dir)?;
    let pay_spill_path = tmp_dir.join("ultrahard_32k_v1_payloads.bin");
    let ast_spill_path = tmp_dir.join("ultrahard_32k_v1_ast_in.jsonl");
    let spill = SpillStore::new(&pay_spill_path, &ast_spill_path)?;

    let mut all_items: Vec<Item> = Vec::new();
    let mut drop_report = serde_json::Map::new();

    // 0. Nemotron-Cascade-SFT-Stage-2/code (DeepSeek-R1-0528, 14 shards byte-range parallelized)
    let (r1_items, r1_drops) = scan_nemotron_cascade_sft2(
        &args.nemotron_sft2_dir,
        args.seed,
        &decontam,
        &rlvr_val,
        &id_filter,
        &spill,
    )?;
    all_items.extend(r1_items);
    drop_report.insert("nemotron_r1_0528_code".into(), json!(r1_drops));

    // 0b. open-r1/codeforces-cots (Div1/Div2 C-J Hard Codeforces Python DeepSeek-R1 CoTs)
    let (cf_items, cf_drops) = scan_codeforces_cots(
        &args.codeforces_cots_dir,
        args.seed,
        &decontam,
        &rlvr_val,
        &id_filter,
        &spill,
    )?;
    all_items.extend(cf_items);
    drop_report.insert("codeforces_cots_cj".into(), json!(cf_drops));

    // 1. AM-Thinking-v1-Distilled/code.jsonl (clean non-R1 32B teacher, strong LeetCode/fn coverage)
    let (am_items, am_drops) = scan_am_thinking_code(
        &args.am_thinking,
        48,
        args.seed,
        &decontam,
        &rlvr_val,
        &id_filter,
        &spill,
    )?;
    all_items.extend(am_items);
    drop_report.insert("am_thinking_code".into(), json!(am_drops));

    // 2. OpenBMB UltraData-SFT-2605 think/Code (pure Medium+Hard+Extreme 32K compcode; no Easy nothink)
    let ud_th_dir = args.root.join("dataset/v3_sft_sources/ultradata_sft_2605/data/think/Code");
    let (ud_th_items, ud_th_drops) =
        scan_ultradata_think_code(&ud_th_dir, args.seed, &decontam, &rlvr_val, &id_filter, &spill)?;
    all_items.extend(ud_th_items);
    drop_report.insert("ultradata_think_code".into(), json!(ud_th_drops));

    // 2b. UltraData no_think/Code anti-forgetting anchor (preserves nothink@4K 238/1055!)
    let ud_nt_dir = args.root.join("dataset/v3_sft_sources/ultradata_sft_2605/data/no_think/Code");
    let (ud_nt_items, ud_nt_drops) =
        scan_ultradata_nothink_code(&ud_nt_dir, args.seed, &decontam, &rlvr_val, &id_filter, &spill)?;
    all_items.extend(ud_nt_items);
    drop_report.insert("ultradata_nothink_code".into(), json!(ud_nt_drops));

    // 3. 100% On-Policy WASI-Verified RLVR + SDPO traces
    let op_paths: Vec<PathBuf> = args
        .onpolicy_files
        .split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .collect();
    let (op_items, op_drops) =
        scan_onpolicy_verified(&op_paths, args.seed, &decontam, &rlvr_val, &id_filter, &spill)?;
    all_items.extend(op_items);
    drop_report.insert("onpolicy_verified".into(), json!(op_drops));

    // 4. Lean general/math/tool/ZH/EN/V3-identity anchors from s1
    let (s1_items, s1_drops) = scan_s1_anchors(
        &args.root.join("dataset/instinctv3_sft_s1"),
        args.seed,
        &decontam,
        &rlvr_val,
        &id_filter,
        &spill,
    )?;
    all_items.extend(s1_items);
    drop_report.insert("s1_anchors".into(), json!(s1_drops));

    spill.flush()?;
    drop(spill);

    // Exact payload dedup BEFORE AST check
    all_items.sort_unstable_by_key(|x| (x.payload_hash, x.quality_tier, x.priority));
    let mut deduped: Vec<Item> = Vec::with_capacity(all_items.len());
    let mut last_ph: Option<u64> = None;
    for it in all_items {
        if !it.is_anchor && last_ph == Some(it.payload_hash) {
            continue;
        }
        last_ph = Some(it.payload_hash);
        deduped.push(it);
    }
    eprintln!("[best-medhard-32k] after exact payload dedup: {} unique items", deduped.len());

    let (deduped, ast_checked, ast_failed) = if args.skip_ast {
        let _ = fs::remove_file(&ast_spill_path);
        (deduped, 0, 0)
    } else {
        run_ast_batch_filter(&args.root, &ast_spill_path, deduped, args.threads)?
    };
    let ast_report = json!({
        "skipped": args.skip_ast,
        "checked": ast_checked,
        "failed": ast_failed,
        "passed": ast_checked.saturating_sub(ast_failed),
    });
    let id_report = id_filter.keyword_hit_report();

    // Tag seen_tier: 0=brand-new unseen, 1=seen in sft_ud_s1 (3 stages ago), 2=seen in sft_hard_v3 (pre-RLVR/OPD)
    let s1_excl = load_exclude_hashes(&args.root.join("dataset/instinctv3_sft_ud_s1/used_payload_hashes.txt"))?;
    let v3_excl = load_exclude_hashes(&args.root.join("dataset/instinctv3_sft_hard_v3/used_payload_hashes.txt"))?;
    eprintln!("[best-medhard-32k] loaded seen-tier hashes: s1={} v3={}", s1_excl.len(), v3_excl.len());
    let mut deduped = deduped;
    for it in &mut deduped {
        if !it.is_anchor && it.thinking && matches!(it.teacher, 1 | 2 | 4) {
            if v3_excl.contains(&it.payload_hash) {
                it.seen_tier = 2;
            } else if s1_excl.contains(&it.payload_hash) {
                it.seen_tier = 1;
            }
        }
    }

    let mut by_lane: HashMap<String, Vec<&Item>> = HashMap::new();
    for it in &deduped {
        by_lane.entry(it.lane.clone()).or_default().push(it);
    }

    eprintln!("\n=== BEST MEDHARD 32K CLEAN SUPPLY BY LANE ===");
    let mut supply_json = serde_json::Map::new();
    let mut lane_names: Vec<String> = by_lane.keys().cloned().collect();
    lane_names.sort();
    for ln in &lane_names {
        let list = &by_lane[ln];
        let toks: usize = list.iter().map(|x| x.tokens).sum();
        let r1_toks: usize = list.iter().filter(|x| x.teacher == 4).map(|x| x.tokens).sum();
        let am_toks: usize = list.iter().filter(|x| x.teacher == 1).map(|x| x.tokens).sum();
        let ud_toks: usize = list.iter().filter(|x| x.teacher == 2).map(|x| x.tokens).sum();
        let op_toks: usize = list.iter().filter(|x| x.teacher == 0).map(|x| x.tokens).sum();
        let uniq_p: HashSet<u64> = list.iter().map(|x| x.problem_hash).collect();
        let mut rts: Vec<usize> = list.iter().filter(|x| x.thinking).map(|x| x.reasoning_tokens).collect();
        rts.sort_unstable();
        let p50 = if rts.is_empty() { 0 } else { rts[rts.len() / 2] };
        let p90 = if rts.is_empty() { 0 } else { rts[(rts.len() - 1) * 9 / 10] };
        let avg_h = if rts.is_empty() {
            0.0
        } else {
            list.iter().filter(|x| x.thinking).map(|x| x.hesit_x100 as f64 / 100.0).sum::<f64>() / rts.len() as f64
        };
        eprintln!(
            "  {:28} | rows={:7} | probs={:6} | tok={:7.1}M | r1={:4.1}% am={:4.1}% ud={:4.1}% op={:4.1}% | rt p50={:5} p90={:5} | h={:.2}",
            ln, list.len(), uniq_p.len(), toks as f64 / 1e6,
            100.0 * r1_toks as f64 / toks.max(1) as f64,
            100.0 * am_toks as f64 / toks.max(1) as f64,
            100.0 * ud_toks as f64 / toks.max(1) as f64,
            100.0 * op_toks as f64 / toks.max(1) as f64,
            p50, p90, avg_h
        );
        supply_json.insert(
            ln.clone(),
            json!({
                "rows": list.len(),
                "unique_problems": uniq_p.len(),
                "tokens": toks,
                "tokens_m": toks as f64 / 1e6,
                "r1_0528_tokens": r1_toks,
                "am_thinking_tokens": am_toks,
                "ultradata_tokens": ud_toks,
                "onpolicy_tokens": op_toks,
                "reasoning_tok_p50": p50,
                "reasoning_tok_p90": p90,
                "avg_hesit_per_1kch": (avg_h * 100.0).round() / 100.0,
            }),
        );
    }

    let sc = |t: usize| -> usize { ((t as f64) * args.target_scale).round() as usize };
    let rules = vec![
        Rule { out_lane: "onpolicy_verified_rlvr_sdpo", src_lanes: &["onpolicy_verified_rlvr_sdpo"], target_tokens: sc(15_000_000),  max_per_prob: 4, prefer_crisp: true, target_fn_share: None, target_think_share: None, target_r1_share: None, allow_repeat: 2 },
        // Ultra-Hard 653M 32K curriculum: 55% brand-new DeepSeek-R1-0528 + Codeforces-CoTs C-J!
        Rule { out_lane: "compcode_think_extreme_30k", src_lanes: &["compcode_think_extreme_30k"], target_tokens: sc(165_000_000), max_per_prob: 2, prefer_crisp: true, target_fn_share: Some(0.22), target_think_share: None, target_r1_share: Some(0.55), allow_repeat: 1 },
        Rule { out_lane: "compcode_think_hard_14k",    src_lanes: &["compcode_think_hard_14k"],    target_tokens: sc(210_000_000), max_per_prob: 3, prefer_crisp: true, target_fn_share: Some(0.25), target_think_share: None, target_r1_share: Some(0.55), allow_repeat: 1 },
        Rule { out_lane: "compcode_think_deep_8k",     src_lanes: &["compcode_think_deep_8k"],     target_tokens: sc(140_000_000), max_per_prob: 3, prefer_crisp: true, target_fn_share: Some(0.28), target_think_share: None, target_r1_share: Some(0.55), allow_repeat: 1 },
        Rule { out_lane: "compcode_think_med_4k",      src_lanes: &["compcode_think_med_4k"],      target_tokens: sc(70_000_000),  max_per_prob: 3, prefer_crisp: true, target_fn_share: Some(0.35), target_think_share: None, target_r1_share: Some(0.45), allow_repeat: 1 },
        Rule { out_lane: "compcode_nothink",           src_lanes: &["compcode_nothink_fn", "compcode_nothink_stdio"], target_tokens: sc(35_000_000), max_per_prob: 2, prefer_crisp: true, target_fn_share: Some(0.45), target_think_share: None, target_r1_share: None, allow_repeat: 1 },
        // Minimal 2.8% behavior anchors (strictly 0-leak audited)
        Rule { out_lane: "math_reasoning_combo",       src_lanes: &["math_reasoning_combo"],       target_tokens: sc(5_000_000),   max_per_prob: 1, prefer_crisp: true, target_fn_share: None, target_think_share: Some(0.45), target_r1_share: None, allow_repeat: 1 },
        Rule { out_lane: "en_stem_and_if",             src_lanes: &["en_stem_and_if"],             target_tokens: sc(3_000_000),   max_per_prob: 1, prefer_crisp: true, target_fn_share: None, target_think_share: Some(0.30), target_r1_share: None, allow_repeat: 1 },
        Rule { out_lane: "zh_bilingual",               src_lanes: &["zh_bilingual"],               target_tokens: sc(3_000_000),   max_per_prob: 1, prefer_crisp: true, target_fn_share: None, target_think_share: Some(0.30), target_r1_share: None, allow_repeat: 1 },
        Rule { out_lane: "tool_calling",               src_lanes: &["tool_calling"],               target_tokens: sc(5_000_000),   max_per_prob: 2, prefer_crisp: true, target_fn_share: None, target_think_share: Some(0.50), target_r1_share: None, allow_repeat: 2 },
        Rule { out_lane: "identity_instinct",          src_lanes: &["identity_instinct"],          target_tokens: sc(2_000_000),   max_per_prob: 8, prefer_crisp: false, target_fn_share: None, target_think_share: None, target_r1_share: None, allow_repeat: 8 },
    ];

    let (mut selected, sel_report) = select_all(&by_lane, &rules, 6);
    let tot_toks: usize = selected.iter().map(|x| x.tokens).sum();
    let unseen_tot: usize = selected.iter().filter(|x| x.seen_tier == 0).map(|x| x.tokens).sum();
    let fn_tot: usize = selected.iter().filter(|x| x.is_fn).map(|x| x.tokens).sum();
    let th_toks: usize = selected.iter().filter(|x| x.thinking).map(|x| x.tokens).sum();
    let th_rows = selected.iter().filter(|x| x.thinking).count();
    let r1_toks: usize = selected.iter().filter(|x| x.teacher == 4).map(|x| x.tokens).sum();
    let am_toks: usize = selected.iter().filter(|x| x.teacher == 1).map(|x| x.tokens).sum();
    let ud_toks: usize = selected.iter().filter(|x| x.teacher == 2).map(|x| x.tokens).sum();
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
        "\n[best-medhard-32k] TOTAL: rows={} uniq_probs={} tokens={:.2}M think={:.1}% unseen={:.1}% fn={:.1}% | r1_0528={:.1}% am={:.1}% ud={:.1}% onpolicy={:.1}% | avg_hesit={:.2}/1kch",
        selected.len(),
        uniq_probs.len(),
        tot_toks as f64 / 1e6,
        100.0 * th_toks as f64 / tot_toks.max(1) as f64,
        100.0 * unseen_tot as f64 / tot_toks.max(1) as f64,
        100.0 * fn_tot as f64 / tot_toks.max(1) as f64,
        100.0 * r1_toks as f64 / tot_toks.max(1) as f64,
        100.0 * am_toks as f64 / tot_toks.max(1) as f64,
        100.0 * ud_toks as f64 / tot_toks.max(1) as f64,
        100.0 * op_toks as f64 / tot_toks.max(1) as f64,
        avg_h
    );

    if args.dry_run {
        let _ = fs::remove_file(&pay_spill_path);
        eprintln!("[best-medhard-32k] DRY RUN DONE in {:.1}s", t0.elapsed().as_secs_f64());
        return Ok(());
    }

    selected.sort_unstable_by_key(|x| seeded_pri(args.seed ^ 0x5f37_59df, x.payload_hash, x.problem_hash));

    let jdir = args.out_dir.join("train_jsonl");
    let pdir = args.out_dir.join("provenance");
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
    use std::io::Read;
    let mut pay_r = File::open(&pay_spill_path).context("reopen payload spill")?;
    let mut pay_buf: Vec<u8> = Vec::with_capacity(128 * 1024);
    let mut hw = BufWriter::new(File::create(args.out_dir.join("used_payload_hashes.txt"))?);
    let mut written_hashes: HashSet<u64> = HashSet::with_capacity(selected.len());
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
            "thinking": it.thinking,
            "is_fn": it.is_fn,
            "tokens": it.tokens,
            "reasoning_tokens": it.reasoning_tokens,
            "hesit_per_1kch": it.hesit_x100 as f64 / 100.0,
            "problem_hash": format!("{:016x}", it.problem_hash),
        });
        writeln!(pw[s], "{}", prov)?;
        if !it.is_anchor && written_hashes.insert(it.payload_hash) {
            writeln!(hw, "{:016x}", it.payload_hash)?;
        }
    }
    for w in &mut jw { w.flush()?; }
    for w in &mut pw { w.flush()?; }
    hw.flush()?;
    drop(pay_r);
    let _ = fs::remove_file(&pay_spill_path);

    let report = json!({
        "builder": "sft_ultrahard_32k_v1",
        "elapsed_sec": t0.elapsed().as_secs_f64(),
        "seed": args.seed,
        "selected_rows": selected.len(),
        "unique_problems": uniq_probs.len(),
        "selected_tokens": tot_toks,
        "selected_tokens_m": tot_toks as f64 / 1e6,
        "think_rows": th_rows,
        "think_tokens": th_toks,
        "think_token_share": th_toks as f64 / tot_toks.max(1) as f64,
        "unseen_token_share": unseen_tot as f64 / tot_toks.max(1) as f64,
        "fn_token_share": fn_tot as f64 / tot_toks.max(1) as f64,
        "r1_0528_token_share": r1_toks as f64 / tot_toks.max(1) as f64,
        "am_thinking_token_share": am_toks as f64 / tot_toks.max(1) as f64,
        "ultradata_token_share": ud_toks as f64 / tot_toks.max(1) as f64,
        "onpolicy_token_share": op_toks as f64 / tot_toks.max(1) as f64,
        "avg_think_hesit_per_1kch": (avg_h * 100.0).round() / 100.0,
        "tokens_by_source": by_src_toks,
        "ast_check": ast_report,
        "identity_hits": id_report,
        "drops": drop_report,
        "supply": supply_json,
        "selection": sel_report,
    });
    fs::write(args.out_dir.join("build.report.json"), serde_json::to_string_pretty(&report)?)?;
    eprintln!("[best-medhard-32k] ALL DONE in {:.1}s -> {:?}", t0.elapsed().as_secs_f64(), args.out_dir);
    Ok(())
}
