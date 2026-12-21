//! Multithreaded Rust builder for `instinctv3_sft_ud` (~2.15B tokens across 2 curriculum stages)
//! powered primarily by OpenBMB `UltraData-SFT-2605` (May-2026 non-looping teacher CoT).
//!
//! Stage 1 (`instinctv3_sft_ud_s1`, ~700M tokens, <= 4,500 reasoning tokens):
//!   - Clean, non-looping Python compcode from `UltraData-SFT-2605/data/think/Code` (`<= 4.5K` rc)
//!     spanning OpenCodeReasoning, OpenCodeReasoning-2, rStar-Coder, OpenCodeInstruct-Reasoning
//!   - Clean verified crisp traces from `instinctv2_sft_compcode_rft_v3` (`<= 2.2K`, hesit <= 1.35)
//!   - Paired direct Python compcode (`fn` + `stdio`) from `UltraData-SFT-2605/data/no_think/Code`
//!   - Clean non-compcode anchors (debug/trace, general Python, concise math/IF/ZH/tool & V3 identity)
//!     from `instinctv3_sft_s1` (ZERO old R1-0120 / ZERO old rStar QwQ CoT rows!)
//!
//! Stage 2 (`instinctv3_sft_ud_s2`, ~1.45B tokens, 4,501..14,000 reasoning tokens + 25% replay):
//!   - Deep Medium & Hard non-looping Python compcode (`4.5K..14K` rc) from `UltraData-SFT-2605`
//!   - Disjoint crisp `<= 4.5K` + `/no_think` + general/tool/identity replay
//!
//! Safety invariants:
//! - 100% holdout self-test (`holdouts_v3_sft.jsonl`, 18,299 holdouts incl. LCBv6 1,055) + RLVR val (103).
//! - 100% `IdentityFilter` blocking MiniCPM/OpenBMB/ModelBest/Qwen/DeepSeek/OpenAI/etc.
//! - Rejects leaked `<think>` / `</think>` inside `content` or `reasoning_content` (0.2%-1.4% in raw UltraData).
//! - Synthesizes exact LCB `class Solution:` / `def` starter-code headers when missing from prompt.
//! - Runs 24-worker Python `ast.parse()` verification (`ast_check_batch.py`) on 100% of candidate Python compcode rows.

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
use clap::Parser;
use rayon::prelude::*;
use regex::Regex;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;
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
    #[arg(long, default_value = "D:/AI/Instinct/dataset/instinctv3_sft_ud_s1")]
    out_s1: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/dataset/instinctv3_sft_ud_s2")]
    out_s2: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/dataset/v3_sft_sources/holdouts_v3_sft.jsonl")]
    holdouts: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/dataset/instinctv3_rlvr_v1/code_val_verified.jsonl")]
    rlvr_val: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/model_v3/tokenizer.json")]
    tokenizer: PathBuf,
    #[arg(long, default_value_t = 24)]
    threads: usize,
    #[arg(long, default_value_t = 20261221)]
    seed: u64,
    #[arg(long, default_value_t = 32)]
    num_shards_s1: usize,
    #[arg(long, default_value_t = 64)]
    num_shards_s2: usize,
    #[arg(long, default_value_t = false)]
    stage1_only: bool,
    #[arg(long, default_value_t = false)]
    stage2_only: bool,
    /// Optional hex payload-hash file produced by Stage 1 so Stage 2 stays disjoint when built later
    #[arg(long)]
    exclude_hashes: Option<PathBuf>,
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

fn has_extra_cot_loop(rc: &str) -> Option<&'static str> {
    if pivot_ac().find_iter(rc).count() > 18 {
        return Some("pivot_gt_18");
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

/// Collect a possibly multi-line Python `def ...:` header starting at `lines[start]`.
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

/// Extract the exact LCB starter stub from the LAST fenced Python block:
/// - `class Solution:` -> `Some((true, stub, fn_name))`
/// - standalone top-level `def foo(...):` (not main/solve) -> `Some((false, stub, fn_name))`
fn extract_fn_starter_from_code(last_code: &str) -> Option<(bool, String, String)> {
    let lines: Vec<&str> = last_code.lines().collect();
    // 1. Check `class Solution:`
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

    // 2. Standalone top-level `def <name>(` (not main / solve / private)
    for (i, &ln) in lines.iter().enumerate() {
        if ln.starts_with("def ") {
            let rest = &ln["def ".len()..];
            let fname: String = rest
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if fname.is_empty()
                || fname == "main"
                || fname == "solve"
                || fname.starts_with('_')
            {
                continue;
            }
            if let Some(hdr) = collect_def_header(&lines, i) {
                return Some((false, hdr, fname));
            }
        }
    }
    None
}

/// Classify a Python answer and build LCB-aligned prompt/starter code.
/// Returns `Some((is_fn, final_system, final_user, final_answer, is_strict_compcode))`.
/// When LCB-formatted (`### Answer: (use the provided format with backticks)`), strips verbose
/// prose and emits a crisp fenced ```python ... ``` answer matching LiveCodeBench & `fast_sft_probe`.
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

    // Case 1: LeetCode `class Solution`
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

    // Case 2: Standard I/O competitive programming (`stdio`)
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

    // Case 3: Function-signature competitive problem (`def foo(...)`)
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
    for marker in [
        "\n### Format:",
        "\n### Answer:",
        "\n### Starter Code:",
        "### Format:",
    ] {
        if let Some(pos) = s.find(marker) {
            let head = s[..pos].trim();
            if head.len() >= 40 {
                return head;
            }
        }
    }
    s
}

impl RlvrValIndex {
    fn from_file(path: &Path) -> Result<Self> {
        let mut exact = HashSet::new();
        let mut ng13 = HashSet::new();
        if !path.is_file() {
            return Ok(Self { exact, ng13 });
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
                        let fw = FlatWords::from_text(s);
                        let n = fw.len();
                        if n >= 6 {
                            exact.insert(fw.hash_range(0, n));
                        }
                        if n >= 13 {
                            for i in 0..=n - 13 {
                                ng13.insert(fw.hash_range(i, i + 13));
                            }
                        }
                    }
                }
            }
        }
        Ok(Self { exact, ng13 })
    }

    fn hits(&self, text: &str) -> bool {
        if self.exact.is_empty() && self.ng13.is_empty() {
            return false;
        }
        let s = strip_lcb_wrapper(text);
        let fw = FlatWords::from_text(s);
        let n = fw.len();
        if n >= 6 && self.exact.contains(&fw.hash_range(0, n)) {
            return true;
        }
        if n >= 13 {
            for i in 0..=n - 13 {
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
            // Explicitly ignore .part / .tmp files so scanning is safe during active downloads
            if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("jsonl") {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

#[derive(Clone)]
struct Item {
    lane: String,
    source: String,
    thinking: bool,
    is_fn: bool,
    is_anchor: bool,
    needs_ast: bool,
    strict_ast_last: bool,
    ast_content: String,
    tokens: usize,
    reasoning_tokens: usize,
    hesit_x100: u32,
    quality_tier: u8,
    problem_hash: u64,
    payload_hash: u64,
    priority: u64,
    payload: String,
}

fn route_think_lane(rc_toks: usize, total_toks: usize) -> Option<&'static str> {
    if rc_toks < 160 || rc_toks > 14_000 || total_toks > 15_800 {
        return None;
    }
    if rc_toks <= 2_200 {
        if total_toks > 4_096 {
            return None;
        }
        Some("compcode_think_crisp_2k")
    } else if rc_toks <= 4_500 {
        if total_toks > 6_400 {
            return None;
        }
        Some("compcode_think_med_4k")
    } else if rc_toks <= 8_500 {
        if total_toks > 10_800 {
            return None;
        }
        Some("compcode_think_deep_8k")
    } else {
        Some("compcode_think_hard_14k")
    }
}

fn scan_ultradata_think_code(
    dir: &Path,
    seed: u64,
    decontam: &V3DecontamIndex,
    rlvr_val: &RlvrValIndex,
    id_filter: &IdentityFilter,
) -> Result<(Vec<Item>, BTreeMap<String, usize>)> {
    let files = list_jsonl_files(dir);
    eprintln!("[ud-compcode] scanning UltraData think/Code: {} shards...", files.len());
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
                    eprintln!(
                        "  [ud-think] scanned={}k kept={}",
                        sc / 1000,
                        kept.load(Ordering::Relaxed)
                    );
                }
                let v: Value = match serde_json::from_str(&line) {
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
                let role0 = msgs[0].get("role").and_then(|x| x.as_str()).unwrap_or("");
                let role1 = msgs[1].get("role").and_then(|x| x.as_str()).unwrap_or("");
                if role0 != "user" || role1 != "assistant" {
                    bump("bad_roles");
                    continue;
                }
                let raw_u = msgs[0].get("content").and_then(|x| x.as_str()).unwrap_or("");
                let raw_a = msgs[1].get("content").and_then(|x| x.as_str()).unwrap_or("");
                let raw_rc = msgs[1].get("reasoning_content").and_then(|x| x.as_str()).unwrap_or("");

                let u = sanitize_ultradata_turn(raw_u);
                let ans = strip_leading_empty_think(raw_a);
                let rc = sanitize_crlf(raw_rc);

                if u.len() < 40 || ans.len() < 20 || rc.len() < 120 {
                    bump("too_short");
                    continue;
                }
                // Fast pre-filter before expensive tokenizer/decontam
                if rc.len() > 75_000 || ans.len() > 28_000 {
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
                let hx = hesit_x100(&rc);
                if hx > 175 {
                    bump("hesit_gt_175");
                    continue;
                }
                if decontam.is_contaminated(&u, None) || rlvr_val.hits(&u) {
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

                let payload_hash = sha64(payload.as_bytes());
                let priority = seeded_pri(seed, problem_hash, payload_hash);
                kept.fetch_add(1, Ordering::Relaxed);
                local.push(Item {
                    lane: lane.into(),
                    source: format!("ud_think:{src_name}"),
                    thinking: true,
                    is_fn,
                    is_anchor: false,
                    needs_ast: true,
                    strict_ast_last: true,
                    ast_content: final_ans,
                    tokens,
                    reasoning_tokens: rc_toks,
                    hesit_x100: hx,
                    quality_tier: 0,
                    problem_hash,
                    payload_hash,
                    priority,
                    payload,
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
        "[ud-compcode] finished UltraData think/Code: scanned={} kept={} | drops={:?}",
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
) -> Result<(Vec<Item>, BTreeMap<String, usize>)> {
    let files = list_jsonl_files(dir);
    eprintln!("[ud-compcode] scanning UltraData no_think/Code: {} shards...", files.len());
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
            let reader = BufReader::with_capacity(2 << 20, f);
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
                scanned.fetch_add(1, Ordering::Relaxed);
                let v: Value = match serde_json::from_str(&line) {
                    Ok(x) => x,
                    Err(_) => {
                        bump("json_err");
                        continue;
                    }
                };
                let src_name = v.get("source").and_then(|x| x.as_str()).unwrap_or("unknown");
                let is_core_compcode_src = matches!(
                    src_name,
                    "OpenCodeReasoning"
                        | "OpenCodeReasoning-2"
                        | "rStar-Coder"
                        | "KodCode-V1-SFT"
                        | "AM-Thinking-v1"
                );
                let Some(msgs) = v.get("messages").and_then(|x| x.as_array()) else {
                    bump("no_msgs");
                    continue;
                };
                if msgs.len() != 2 {
                    bump("not_2turn");
                    continue;
                }
                let role0 = msgs[0].get("role").and_then(|x| x.as_str()).unwrap_or("");
                let role1 = msgs[1].get("role").and_then(|x| x.as_str()).unwrap_or("");
                if role0 != "user" || role1 != "assistant" {
                    bump("bad_roles");
                    continue;
                }
                let raw_u = msgs[0].get("content").and_then(|x| x.as_str()).unwrap_or("");
                let raw_a = msgs[1].get("content").and_then(|x| x.as_str()).unwrap_or("");
                let u = sanitize_ultradata_turn(raw_u);
                let ans = strip_leading_empty_think(raw_a);

                if u.len() < 32 || ans.len() < 20 || ans.len() > 20_000 {
                    bump("len_bounds");
                    continue;
                }
                if has_malformed_think_tag(&ans)
                    || has_special_token_or_corrupt(&u)
                    || has_special_token_or_corrupt(&ans)
                    || has_nothink_dangling_ref(&ans)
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
                    || has_editorial_leak(&ans)
                    || has_refusal_or_missing_ctx(&ans)
                    || has_unrequested_cjk_leak(&u, &ans)
                    || has_content_repetition(&ans)
                {
                    bump("noise");
                    continue;
                }
                if id_filter.is_contaminated(&u, false) || id_filter.is_contaminated(&ans, false) {
                    bump("identity");
                    continue;
                }
                if decontam.is_contaminated(&u, None) || rlvr_val.hits(&u) {
                    bump("holdout_decontam");
                    continue;
                }

                let problem_hash = prob_hash_from_text(&u);
                let Some((is_fn, sys_opt, final_user, final_ans, is_strict_cc)) =
                    classify_and_format_compcode(&u, &ans, problem_hash, !is_core_compcode_src)
                else {
                    bump("not_compcode_iface");
                    continue;
                };

                let (convs, payload) = make_simple_payload(sys_opt, &final_user, &final_ans, None);
                let (tokens, _) = count_conv_tokens(&convs);
                if tokens < 48 || tokens > 4_096 {
                    bump("tok_bounds");
                    continue;
                }

                let (lane, q_tier) = if is_core_compcode_src && is_strict_cc {
                    let ln = if is_fn { "compcode_nothink_fn" } else { "compcode_nothink_stdio" };
                    (ln, 0u8)
                } else {
                    ("python_general_code", 0u8)
                };

                let payload_hash = sha64(payload.as_bytes());
                let priority = seeded_pri(seed, problem_hash, payload_hash);
                kept.fetch_add(1, Ordering::Relaxed);
                local.push(Item {
                    lane: lane.into(),
                    source: format!("ud_nothink:{src_name}"),
                    thinking: false,
                    is_fn,
                    is_anchor: false,
                    needs_ast: true,
                    strict_ast_last: is_core_compcode_src && is_strict_cc,
                    ast_content: final_ans,
                    tokens,
                    reasoning_tokens: 0,
                    hesit_x100: 0,
                    quality_tier: q_tier,
                    problem_hash,
                    payload_hash,
                    priority,
                    payload,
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
        "[ud-compcode] finished UltraData no_think/Code: scanned={} kept={} | drops={:?}",
        scanned.load(Ordering::Relaxed),
        out.len(),
        total_drops
    );
    Ok((out, total_drops))
}

/// Scan existing paired `(train_jsonl, provenance)` directories:
/// - `is_rft_v3 = true`: keep ONLY verified crisp `<= 2.2K` (`hesit <= 1.35`) and verified `/no_think`
/// - `is_rft_v3 = false` (`s1`): keep ONLY non-compcode anchors + debug/trace + general Python
///   (explicitly EXCLUDING all old R1-0120 / rStar QwQ `compcode_think_*` lanes!)
fn scan_existing_pair_dir(
    dir: &Path,
    tag: &str,
    is_rft_v3: bool,
    seed: u64,
    decontam: &V3DecontamIndex,
    rlvr_val: &RlvrValIndex,
    id_filter: &IdentityFilter,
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

    eprintln!("[ud-compcode] scanning {tag} ({} paired shards)...", pairs.len());

    let per_shard: Vec<(Vec<Item>, BTreeMap<String, usize>)> = pairs
        .par_iter()
        .map(|(jp, pp)| {
            let mut items = Vec::new();
            let mut drops: BTreeMap<String, usize> = BTreeMap::new();
            let mut bump = |k: &str| *drops.entry(k.to_string()).or_insert(0) += 1;

            let jf = match File::open(jp) { Ok(x) => x, Err(_) => return (items, drops) };
            let pf = match File::open(pp) { Ok(x) => x, Err(_) => return (items, drops) };
            let mut jlines = BufReader::with_capacity(2 << 20, jf).lines();
            let mut plines = BufReader::with_capacity(2 << 20, pf).lines();

            while let (Some(Ok(jl)), Some(Ok(pl))) = (jlines.next(), plines.next()) {
                let pv: Value = match serde_json::from_str(&pl) {
                    Ok(v) => v,
                    Err(_) => { bump("bad_prov"); continue; }
                };
                let raw_lane = pv.get("lane").and_then(|x| x.as_str()).unwrap_or("");
                let raw_src = pv.get("source").and_then(|x| x.as_str()).unwrap_or("");

                if is_rft_v3 {
                    if raw_lane != "self_rft_verified" {
                        bump("non_rft_lane");
                        continue;
                    }
                } else {
                    // From s1: ONLY keep clean anchor / general / debug / math / tool / EN / ZH lanes.
                    // Never import old rStar QwQ or old R1-0120 compcode_think rows!
                    let keep_s1_lane = matches!(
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
                    if !keep_s1_lane {
                        bump("excluded_old_compcode_lane");
                        continue;
                    }
                }

                let jv: Value = match serde_json::from_str(&jl) {
                    Ok(v) => v,
                    Err(_) => { bump("bad_json"); continue; }
                };
                let Some(convs) = jv.get("conversations").and_then(|x| x.as_array()) else {
                    bump("no_convs");
                    continue;
                };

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
                    if decontam.is_contaminated(&u_txt, None) || rlvr_val.hits(&u_txt) {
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
                    if is_rft_v3 {
                        if has_non_python_fence(&a_txt, true)
                            || has_unclosed_code_fence(&a_txt)
                            || has_code_stub_placeholder(&a_txt)
                            || has_malformed_think_tag(&a_txt)
                            || has_malformed_think_tag(&rc_txt)
                        {
                            bump("bad_code");
                            continue;
                        }
                    }
                }

                let rc_trim = rc_txt.trim();
                let thinking = !rc_trim.is_empty();
                let (tokens, reasoning_tokens) = if is_rft_v3 {
                    count_conv_tokens(convs)
                } else {
                    let t = pv.get("tokens").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                    let r = pv.get("reasoning_tokens").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                    (t, r)
                };
                if tokens == 0 || tokens > 15_800 {
                    bump("tok_bounds");
                    continue;
                }

                let mut hx = 0u32;
                if thinking {
                    hx = hesit_x100(rc_trim);
                    if hx > 145 {
                        bump("hesit");
                        continue;
                    }
                    if !is_anchor {
                        if check_reasoning_quality(rc_trim, true).is_err() {
                            bump("rep");
                            continue;
                        }
                        if let Some(reason) = has_extra_cot_loop(rc_trim) {
                            bump(reason);
                            continue;
                        }
                    }
                }

                let is_fn = if is_rft_v3 {
                    detect_fn_starter(&u_txt, None, &a_txt) || u_txt.contains("class Solution")
                } else {
                    pv.get("is_fn").and_then(|x| x.as_bool()).unwrap_or(false)
                };

                let (mapped_lane, q_tier, needs_ast) = if is_anchor {
                    ("identity_instinct", 0u8, false)
                } else if is_rft_v3 {
                    if thinking {
                        if reasoning_tokens < 160 || reasoning_tokens > 2_200 || tokens > 4_096 {
                            bump("rft_len");
                            continue;
                        }
                        ("compcode_think_crisp_2k", 0u8, true)
                    } else {
                        if tokens > 4_096 {
                            bump("rft_len");
                            continue;
                        }
                        let ln = if is_fn { "compcode_nothink_fn" } else { "compcode_nothink_stdio" };
                        (ln, 0u8, true)
                    }
                } else {
                    match raw_lane {
                        "compcode_debug_and_trace" => ("compcode_debug_and_trace", 0u8, false),
                        "python_general_code" | "python_code_replay" => ("python_general_code", 0u8, false),
                        "math_reasoning_combo" | "math_think" => {
                            if thinking && reasoning_tokens > 2_500 {
                                bump("math_trim");
                                continue;
                            }
                            ("math_reasoning_combo", 0u8, false)
                        }
                        "en_stem_and_if" => {
                            if thinking && reasoning_tokens > 2_048 {
                                bump("en_trim");
                                continue;
                            }
                            ("en_stem_and_if", 0u8, false)
                        }
                        "zh_bilingual" => {
                            if thinking && reasoning_tokens > 2_048 {
                                bump("zh_trim");
                                continue;
                            }
                            ("zh_bilingual", 0u8, false)
                        }
                        "tool_calling" => {
                            if thinking && reasoning_tokens > 1_536 {
                                bump("tool_trim");
                                continue;
                            }
                            ("tool_calling", 0u8, false)
                        }
                        _ => {
                            bump("unmapped");
                            continue;
                        }
                    }
                };

                let payload = jl.trim().to_string();
                let payload_hash = sha64(payload.as_bytes());
                let problem_hash = prob_hash_from_text(&u_txt);
                let priority = seeded_pri(seed, problem_hash, payload_hash);

                items.push(Item {
                    lane: mapped_lane.into(),
                    source: format!("{tag}:{raw_src}"),
                    thinking,
                    is_fn,
                    is_anchor,
                    needs_ast,
                    strict_ast_last: is_rft_v3,
                    ast_content: if needs_ast { a_txt } else { String::new() },
                    tokens,
                    reasoning_tokens,
                    hesit_x100: hx,
                    quality_tier: q_tier,
                    problem_hash,
                    payload_hash,
                    priority,
                    payload,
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
    eprintln!("[ud-compcode] finished {tag}: kept={} | drops={:?}", out.len(), total_drops);
    Ok((out, total_drops))
}

fn run_ast_batch_filter(root: &Path, items: Vec<Item>, workers: usize) -> Result<(Vec<Item>, usize, usize)> {
    let tmp_dir = root.join("tmp");
    fs::create_dir_all(&tmp_dir)?;
    let in_path = tmp_dir.join("ud_compcode_ast_in.jsonl");
    let bad_path = tmp_dir.join("ud_compcode_ast_bad.txt");
    if bad_path.exists() {
        let _ = fs::remove_file(&bad_path);
    }

    let mut checked = 0usize;
    {
        let mut w = BufWriter::with_capacity(8 << 20, File::create(&in_path)?);
        for (idx, it) in items.iter().enumerate() {
            if !it.needs_ast {
                continue;
            }
            checked += 1;
            let obj = json!({
                "idx": idx,
                "strict_last": it.strict_ast_last,
                "content": it.ast_content,
            });
            writeln!(w, "{}", obj)?;
        }
        w.flush()?;
    }
    if checked == 0 {
        return Ok((items, 0, 0));
    }
    eprintln!("[ud-compcode] running 24-worker Python ast.parse() check on {} candidates...", checked);
    let script = root.join("scripts/data_builder/ast_check_batch.py");
    let status = Command::new("python")
        .arg(&script)
        .arg(&in_path)
        .arg(&bad_path)
        .arg("--workers")
        .arg(workers.to_string())
        .status()
        .context("launch ast_check_batch.py")?;
    anyhow::ensure!(status.success(), "ast_check_batch.py failed with {:?}", status);

    let mut bad_idx = HashSet::new();
    if bad_path.is_file() {
        for line in BufReader::new(File::open(&bad_path)?).lines() {
            let line = line?;
            if let Ok(i) = line.trim().parse::<usize>() {
                bad_idx.insert(i);
            }
        }
    }
    let bad_cnt = bad_idx.len();
    let mut kept = Vec::with_capacity(items.len().saturating_sub(bad_cnt));
    for (idx, mut it) in items.into_iter().enumerate() {
        if bad_idx.contains(&idx) {
            continue;
        }
        it.ast_content.clear();
        it.ast_content.shrink_to_fit();
        kept.push(it);
    }
    let _ = fs::remove_file(&in_path);
    let _ = fs::remove_file(&bad_path);
    eprintln!(
        "[ud-compcode] AST check complete: checked={} failed={} pass_rate={:.2}%",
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
    for _ in 0..allow_repeat.max(1) {
        if toks >= budget {
            break;
        }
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
            toks += it.tokens;
        }
    }
    toks
}

fn select_stage(
    stage_name: &str,
    by_lane: &HashMap<String, Vec<&Item>>,
    rules: &[Rule],
    global_max_per_prob: usize,
    used_pay: &mut HashSet<u64>,
    allow_replay_on_shortfall: bool,
) -> (Vec<Item>, serde_json::Map<String, Value>) {
    let mut global_pc: HashMap<u64, usize> = HashMap::new();
    let mut selected: Vec<Item> = Vec::new();
    let mut report = serde_json::Map::new();

    eprintln!("\n=== {} SELECTION ===", stage_name);
    for rule in rules {
        let mut pool: Vec<&Item> = Vec::new();
        for &ln in rule.src_lanes {
            if let Some(v) = by_lane.get(ln) {
                pool.extend(v.iter().copied());
            }
        }
        // Group hesit into coarse bands (0.35 width) so all 4 UltraData blocks mix evenly
        if rule.prefer_crisp {
            pool.sort_unstable_by_key(|x| (x.quality_tier, x.hesit_x100 / 35, x.priority));
        } else {
            pool.sort_unstable_by_key(|x| (x.quality_tier, x.priority));
        }

        let start = selected.len();
        let mut lane_pc: HashMap<u64, usize> = HashMap::new();
        let mut used_toks = 0usize;

        let mut run_pass = |u_pay: &mut HashSet<u64>, rem_budget: usize, out_vec: &mut Vec<Item>| -> usize {
            if rem_budget == 0 { return 0; }
            let mut got = 0usize;
            if let Some(ts) = rule.target_think_share {
                let tb = ((rem_budget as f64) * ts).round() as usize;
                let nb = rem_budget.saturating_sub(tb);
                let tp: Vec<&Item> = pool.iter().copied().filter(|x| x.thinking).collect();
                let np: Vec<&Item> = pool.iter().copied().filter(|x| !x.thinking).collect();
                got += select_subset(&tp, tb, rule.max_per_prob, global_max_per_prob, &mut lane_pc, &mut global_pc, u_pay, out_vec, rule.allow_repeat);
                got += select_subset(&np, nb, rule.max_per_prob, global_max_per_prob, &mut lane_pc, &mut global_pc, u_pay, out_vec, rule.allow_repeat);
                if got < rem_budget {
                    got += select_subset(&pool, rem_budget - got, rule.max_per_prob, global_max_per_prob, &mut lane_pc, &mut global_pc, u_pay, out_vec, 1);
                }
            } else if let Some(fs) = rule.target_fn_share {
                let fb = ((rem_budget as f64) * fs).round() as usize;
                let sb = rem_budget.saturating_sub(fb);
                let fp: Vec<&Item> = pool.iter().copied().filter(|x| x.is_fn).collect();
                let sp: Vec<&Item> = pool.iter().copied().filter(|x| !x.is_fn).collect();
                got += select_subset(&fp, fb, rule.max_per_prob, global_max_per_prob, &mut lane_pc, &mut global_pc, u_pay, out_vec, rule.allow_repeat);
                got += select_subset(&sp, sb, rule.max_per_prob, global_max_per_prob, &mut lane_pc, &mut global_pc, u_pay, out_vec, rule.allow_repeat);
                if got < rem_budget {
                    got += select_subset(&pool, rem_budget - got, rule.max_per_prob, global_max_per_prob, &mut lane_pc, &mut global_pc, u_pay, out_vec, 1);
                }
            } else {
                got += select_subset(&pool, rem_budget, rule.max_per_prob, global_max_per_prob, &mut lane_pc, &mut global_pc, u_pay, out_vec, rule.allow_repeat);
            }
            got
        };

        used_toks += run_pass(used_pay, rule.target_tokens, &mut selected);
        if allow_replay_on_shortfall && used_toks < rule.target_tokens {
            let mut stage_local_pay: HashSet<u64> = selected[start..].iter().map(|x| x.payload_hash).collect();
            used_toks += run_pass(&mut stage_local_pay, rule.target_tokens - used_toks, &mut selected);
        }

        let slice = &selected[start..];
        let fn_toks: usize = slice.iter().filter(|x| x.is_fn).map(|x| x.tokens).sum();
        let th_toks: usize = slice.iter().filter(|x| x.thinking).map(|x| x.tokens).sum();
        let ud_toks: usize = slice.iter().filter(|x| x.source.starts_with("ud_")).map(|x| x.tokens).sum();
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
            "  {:28} | {:6.1}M / {:5.1}M ({:5.1}%) | rows={:6} | probs={:5} | ud={:5.1}% | fn={:4.1}% | rt p50={:5} p90={:5} | h={:.2}",
            rule.out_lane,
            used_toks as f64 / 1e6,
            rule.target_tokens as f64 / 1e6,
            100.0 * used_toks as f64 / rule.target_tokens.max(1) as f64,
            slice.len(),
            uniq_probs.len(),
            100.0 * ud_toks as f64 / used_toks.max(1) as f64,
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
                "ultradata_tokens": ud_toks,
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

fn write_stage(
    out_dir: &Path,
    stage_tag: &str,
    mut selected: Vec<Item>,
    num_shards: usize,
    seed: u64,
    drop_report: &serde_json::Map<String, Value>,
    ast_report: Value,
    id_report: &HashMap<String, usize>,
    supply_json: &serde_json::Map<String, Value>,
    sel_report: serde_json::Map<String, Value>,
    elapsed_sec: f64,
    dry_run: bool,
) -> Result<()> {
    let tot_toks: usize = selected.iter().map(|x| x.tokens).sum();
    let th_toks: usize = selected.iter().filter(|x| x.thinking).map(|x| x.tokens).sum();
    let th_rows = selected.iter().filter(|x| x.thinking).count();
    let ud_toks: usize = selected.iter().filter(|x| x.source.starts_with("ud_")).map(|x| x.tokens).sum();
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
        "[{}] TOTAL: rows={} uniq_probs={} tokens={:.2}M think={:.1}% ultradata={:.1}% avg_hesit={:.2}/1kch",
        stage_tag,
        selected.len(),
        uniq_probs.len(),
        tot_toks as f64 / 1e6,
        100.0 * th_toks as f64 / tot_toks.max(1) as f64,
        100.0 * ud_toks as f64 / tot_toks.max(1) as f64,
        avg_h
    );
    if dry_run {
        return Ok(());
    }

    selected.sort_unstable_by_key(|x| seeded_pri(seed, x.payload_hash, x.problem_hash));

    let jdir = out_dir.join("train_jsonl");
    let pdir = out_dir.join("provenance");
    if jdir.exists() { fs::remove_dir_all(&jdir)?; }
    if pdir.exists() { fs::remove_dir_all(&pdir)?; }
    fs::create_dir_all(&jdir)?;
    fs::create_dir_all(&pdir)?;

    let n = num_shards.max(1);
    let mut jw: Vec<BufWriter<File>> = Vec::with_capacity(n);
    let mut pw: Vec<BufWriter<File>> = Vec::with_capacity(n);
    for i in 0..n {
        jw.push(BufWriter::with_capacity(4 << 20, File::create(jdir.join(format!("part-{:02}.jsonl", i)))?));
        pw.push(BufWriter::with_capacity(1 << 20, File::create(pdir.join(format!("part-{:02}.jsonl", i)))?));
    }
    let mut hw = BufWriter::new(File::create(out_dir.join("used_payload_hashes.txt"))?);
    let mut written_hashes: HashSet<u64> = HashSet::with_capacity(selected.len());
    for (idx, it) in selected.iter().enumerate() {
        let s = idx % n;
        writeln!(jw[s], "{}", it.payload)?;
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

    let report = json!({
        "builder": stage_tag,
        "elapsed_sec": elapsed_sec,
        "seed": seed,
        "selected_rows": selected.len(),
        "unique_problems": uniq_probs.len(),
        "selected_tokens": tot_toks,
        "selected_tokens_m": tot_toks as f64 / 1e6,
        "think_rows": th_rows,
        "think_tokens": th_toks,
        "think_token_share": th_toks as f64 / tot_toks.max(1) as f64,
        "ultradata_token_share": ud_toks as f64 / tot_toks.max(1) as f64,
        "avg_think_hesit_per_1kch": (avg_h * 100.0).round() / 100.0,
        "tokens_by_source": by_src_toks,
        "ast_check": ast_report,
        "identity_hits": id_report,
        "drops": drop_report,
        "supply": supply_json,
        "selection": sel_report,
    });
    fs::write(out_dir.join("build.report.json"), serde_json::to_string_pretty(&report)?)?;
    eprintln!("[{}] wrote {} shards + build.report.json -> {:?}", stage_tag, n, out_dir);
    Ok(())
}

fn load_exclude_hashes(path: &Path) -> Result<HashSet<u64>> {
    let mut set = HashSet::new();
    for line in BufReader::new(File::open(path)?).lines() {
        let line = line?;
        let t = line.trim();
        if !t.is_empty() {
            if let Ok(h) = u64::from_str_radix(t, 16) {
                set.insert(h);
            }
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

    eprintln!("[ud-compcode] loading holdouts & RLVR val index...");
    let decontam = V3DecontamIndex::from_file(&args.holdouts)?;
    let (h_tot, h_det, _) = decontam.self_test(&args.holdouts)?;
    eprintln!("[ud-compcode] holdouts self-test: {}/{}", h_det, h_tot);
    anyhow::ensure!(h_tot > 0 && h_det == h_tot, "holdout self-test failed");
    let rlvr_val = RlvrValIndex::from_file(&args.rlvr_val)?;
    let id_filter = IdentityFilter::new();

    let mut all_items: Vec<Item> = Vec::new();
    let mut drop_report = serde_json::Map::new();

    // 1. OpenBMB UltraData-SFT-2605 think/Code (primary non-looping compcode CoT)
    let ud_think_dir = args.root.join("dataset/v3_sft_sources/ultradata_sft_2605/data/think/Code");
    let (ud_th_items, ud_th_drops) =
        scan_ultradata_think_code(&ud_think_dir, args.seed, &decontam, &rlvr_val, &id_filter)?;
    all_items.extend(ud_th_items);
    drop_report.insert("ultradata_think_code".into(), json!(ud_th_drops));

    // 2. OpenBMB UltraData-SFT-2605 no_think/Code (paired direct compcode fn + stdio)
    let ud_nt_dir = args.root.join("dataset/v3_sft_sources/ultradata_sft_2605/data/no_think/Code");
    let (ud_nt_items, ud_nt_drops) =
        scan_ultradata_nothink_code(&ud_nt_dir, args.seed, &decontam, &rlvr_val, &id_filter)?;
    all_items.extend(ud_nt_items);
    drop_report.insert("ultradata_nothink_code".into(), json!(ud_nt_drops));

    // 3. Verified crisp self-RFT (<=2.2K, hesit <= 1.35) + verified /no_think
    let (rft_items, rft_drops) = scan_existing_pair_dir(
        &args.root.join("dataset/instinctv2_sft_compcode_rft_v3"),
        "rft_v3",
        true,
        args.seed,
        &decontam,
        &rlvr_val,
        &id_filter,
    )?;
    all_items.extend(rft_items);
    drop_report.insert("rft_v3".into(), json!(rft_drops));

    // 4. Clean non-compcode anchors & debug/math/IF/ZH/tool/V3-identity from s1
    let (s1_items, s1_drops) = scan_existing_pair_dir(
        &args.root.join("dataset/instinctv3_sft_s1"),
        "s1",
        false,
        args.seed,
        &decontam,
        &rlvr_val,
        &id_filter,
    )?;
    all_items.extend(s1_items);
    drop_report.insert("s1_anchors".into(), json!(s1_drops));

    // Exact payload dedup BEFORE AST check to save worker time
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
    eprintln!("[ud-compcode] after exact payload dedup: {} unique items", deduped.len());

    // 24-worker Python ast.parse() verification on 100% of compcode candidates
    let (deduped, ast_checked, ast_failed) = if args.skip_ast {
        (deduped, 0, 0)
    } else {
        run_ast_batch_filter(&args.root, deduped, args.threads)?
    };
    let ast_report = json!({
        "skipped": args.skip_ast,
        "checked": ast_checked,
        "failed": ast_failed,
        "passed": ast_checked.saturating_sub(ast_failed),
    });
    let id_report = id_filter.keyword_hit_report();
    eprintln!("[ud-compcode] IdentityFilter hits blocked: {:?}", id_report);

    let mut by_lane: HashMap<String, Vec<&Item>> = HashMap::new();
    for it in &deduped {
        by_lane.entry(it.lane.clone()).or_default().push(it);
    }

    eprintln!("\n=== ULTRADATA-SFT-2605 CLEAN SUPPLY BY LANE ===");
    let mut supply_json = serde_json::Map::new();
    let mut lane_names: Vec<String> = by_lane.keys().cloned().collect();
    lane_names.sort();
    for ln in &lane_names {
        let list = &by_lane[ln];
        let toks: usize = list.iter().map(|x| x.tokens).sum();
        let fn_toks: usize = list.iter().filter(|x| x.is_fn).map(|x| x.tokens).sum();
        let ud_toks: usize = list.iter().filter(|x| x.source.starts_with("ud_")).map(|x| x.tokens).sum();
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
            "  {:28} | rows={:7} | probs={:6} | tok={:7.1}M | ud={:5.1}% | fn={:4.1}% | rt p50={:5} p90={:5} | h={:.2}",
            ln, list.len(), uniq_p.len(), toks as f64 / 1e6,
            100.0 * ud_toks as f64 / toks.max(1) as f64,
            100.0 * fn_toks as f64 / toks.max(1) as f64,
            p50, p90, avg_h
        );
        supply_json.insert(
            ln.clone(),
            json!({
                "rows": list.len(),
                "unique_problems": uniq_p.len(),
                "tokens": toks,
                "tokens_m": toks as f64 / 1e6,
                "ultradata_tokens": ud_toks,
                "fn_tokens": fn_toks,
                "reasoning_tok_p50": p50,
                "reasoning_tok_p90": p90,
                "avg_hesit_per_1kch": (avg_h * 100.0).round() / 100.0,
            }),
        );
    }

    // Stage 1: ~610M tokens (~90.5% pure Python code, ~87% pure compcode, 75% LCB bare-code answers,
    // 0% rStar QwQ loops, full crisp+med+deep+hard UltraData non-looping spectrum + lean 9.5% anchors)
    let rules_s1 = vec![
        Rule { out_lane: "compcode_think_crisp_2k",  src_lanes: &["compcode_think_crisp_2k"],  target_tokens:  85_000_000, max_per_prob: 3, prefer_crisp: true,  target_fn_share: Some(0.28), target_think_share: None,       allow_repeat: 1 },
        Rule { out_lane: "compcode_think_med_4k",    src_lanes: &["compcode_think_med_4k"],    target_tokens: 105_000_000, max_per_prob: 3, prefer_crisp: true,  target_fn_share: Some(0.24), target_think_share: None,       allow_repeat: 1 },
        Rule { out_lane: "compcode_think_deep_8k",   src_lanes: &["compcode_think_deep_8k"],   target_tokens: 185_000_000, max_per_prob: 3, prefer_crisp: true,  target_fn_share: Some(0.18), target_think_share: None,       allow_repeat: 1 },
        Rule { out_lane: "compcode_think_hard_14k",  src_lanes: &["compcode_think_hard_14k"],  target_tokens:  85_000_000, max_per_prob: 2, prefer_crisp: true,  target_fn_share: Some(0.12), target_think_share: None,       allow_repeat: 1 },
        Rule { out_lane: "compcode_nothink_fn",      src_lanes: &["compcode_nothink_fn"],      target_tokens:  45_000_000, max_per_prob: 3, prefer_crisp: false, target_fn_share: None,       target_think_share: None,       allow_repeat: 1 },
        Rule { out_lane: "compcode_nothink_stdio",   src_lanes: &["compcode_nothink_stdio"],   target_tokens:  55_000_000, max_per_prob: 3, prefer_crisp: false, target_fn_share: None,       target_think_share: None,       allow_repeat: 1 },
        Rule { out_lane: "compcode_debug_and_trace", src_lanes: &["compcode_debug_and_trace"], target_tokens:   8_000_000, max_per_prob: 1, prefer_crisp: false, target_fn_share: None,       target_think_share: None,       allow_repeat: 1 },
        Rule { out_lane: "python_general_code",      src_lanes: &["python_general_code"],      target_tokens:  12_000_000, max_per_prob: 1, prefer_crisp: false, target_fn_share: None,       target_think_share: None,       allow_repeat: 1 },
        Rule { out_lane: "math_reasoning_combo",     src_lanes: &["math_reasoning_combo"],     target_tokens:  15_000_000, max_per_prob: 1, prefer_crisp: true,  target_fn_share: None,       target_think_share: Some(0.45), allow_repeat: 1 },
        Rule { out_lane: "en_stem_and_if",           src_lanes: &["en_stem_and_if"],           target_tokens:   8_000_000, max_per_prob: 1, prefer_crisp: true,  target_fn_share: None,       target_think_share: Some(0.30), allow_repeat: 1 },
        Rule { out_lane: "zh_bilingual",             src_lanes: &["zh_bilingual"],             target_tokens:   6_000_000, max_per_prob: 1, prefer_crisp: true,  target_fn_share: None,       target_think_share: Some(0.30), allow_repeat: 1 },
        Rule { out_lane: "tool_calling",             src_lanes: &["tool_calling"],             target_tokens:   6_500_000, max_per_prob: 2, prefer_crisp: true,  target_fn_share: None,       target_think_share: Some(0.50), allow_repeat: 1 },
        Rule { out_lane: "identity_instinct",        src_lanes: &["identity_instinct"],        target_tokens:   1_500_000, max_per_prob: 4, prefer_crisp: false, target_fn_share: None,       target_think_share: None,       allow_repeat: 4 },
    ];

    // Stage 2: ~1.50B disjoint tokens (Wave 1+2+3 = 126 shards), heavily weighted on deep Medium+Hard 4.5K..14K
    // + disjoint crisp/nothink replay + lean 7% anchors (93% pure Python compcode!)
    let rules_s2 = vec![
        Rule { out_lane: "compcode_think_deep_8k",   src_lanes: &["compcode_think_deep_8k"],   target_tokens: 520_000_000, max_per_prob: 3, prefer_crisp: true,  target_fn_share: Some(0.20), target_think_share: None,       allow_repeat: 1 },
        Rule { out_lane: "compcode_think_hard_14k",  src_lanes: &["compcode_think_hard_14k"],  target_tokens: 580_000_000, max_per_prob: 3, prefer_crisp: true,  target_fn_share: Some(0.15), target_think_share: None,       allow_repeat: 1 },
        Rule { out_lane: "compcode_think_crisp_rep", src_lanes: &["compcode_think_crisp_2k", "compcode_think_med_4k"], target_tokens: 200_000_000, max_per_prob: 3, prefer_crisp: true, target_fn_share: Some(0.28), target_think_share: None, allow_repeat: 1 },
        Rule { out_lane: "compcode_nothink_fn",      src_lanes: &["compcode_nothink_fn"],      target_tokens:  45_000_000, max_per_prob: 2, prefer_crisp: false, target_fn_share: None,       target_think_share: None,       allow_repeat: 1 },
        Rule { out_lane: "compcode_nothink_stdio",   src_lanes: &["compcode_nothink_stdio"],   target_tokens:  55_000_000, max_per_prob: 2, prefer_crisp: false, target_fn_share: None,       target_think_share: None,       allow_repeat: 1 },
        Rule { out_lane: "compcode_debug_and_trace", src_lanes: &["compcode_debug_and_trace"], target_tokens:   8_000_000, max_per_prob: 1, prefer_crisp: false, target_fn_share: None,       target_think_share: None,       allow_repeat: 1 },
        Rule { out_lane: "python_general_code",      src_lanes: &["python_general_code"],      target_tokens:  10_000_000, max_per_prob: 1, prefer_crisp: false, target_fn_share: None,       target_think_share: None,       allow_repeat: 1 },
        Rule { out_lane: "math_reasoning_combo",     src_lanes: &["math_reasoning_combo"],     target_tokens:  20_000_000, max_per_prob: 1, prefer_crisp: true,  target_fn_share: None,       target_think_share: Some(0.45), allow_repeat: 1 },
        Rule { out_lane: "en_stem_and_if",           src_lanes: &["en_stem_and_if"],           target_tokens:  12_000_000, max_per_prob: 1, prefer_crisp: true,  target_fn_share: None,       target_think_share: Some(0.30), allow_repeat: 1 },
        Rule { out_lane: "zh_bilingual",             src_lanes: &["zh_bilingual"],             target_tokens:  10_000_000, max_per_prob: 1, prefer_crisp: true,  target_fn_share: None,       target_think_share: Some(0.30), allow_repeat: 1 },
        Rule { out_lane: "tool_calling",             src_lanes: &["tool_calling"],             target_tokens:  10_000_000, max_per_prob: 2, prefer_crisp: true,  target_fn_share: None,       target_think_share: Some(0.50), allow_repeat: 1 },
        Rule { out_lane: "identity_instinct",        src_lanes: &["identity_instinct"],        target_tokens:   2_500_000, max_per_prob: 5, prefer_crisp: false, target_fn_share: None,       target_think_share: None,       allow_repeat: 6 },
    ];

    let mut used_pay: HashSet<u64> = if let Some(ref ex_path) = args.exclude_hashes {
        let s = load_exclude_hashes(ex_path)?;
        eprintln!("[ud-compcode] loaded {} excluded Stage 1 hashes from {:?}", s.len(), ex_path);
        s
    } else {
        HashSet::new()
    };

    if !args.stage2_only {
        let (sel_s1, rep_s1) = select_stage("ULTRADATA STAGE 1 (<=4.5K)", &by_lane, &rules_s1, 5, &mut used_pay, false);
        write_stage(
            &args.out_s1,
            "sft_ud_s1",
            sel_s1,
            args.num_shards_s1,
            args.seed ^ 0x9e37_79b9_7f4a_7c15,
            &drop_report,
            ast_report.clone(),
            &id_report,
            &supply_json,
            rep_s1,
            t0.elapsed().as_secs_f64(),
            args.dry_run,
        )?;
    }

    if !args.stage1_only {
        let (sel_s2, rep_s2) = select_stage("ULTRADATA STAGE 2 (<=14K)", &by_lane, &rules_s2, 5, &mut used_pay, true);
        write_stage(
            &args.out_s2,
            "sft_ud_s2",
            sel_s2,
            args.num_shards_s2,
            args.seed ^ 0xbf58_476d_1ce4_e5b9,
            &drop_report,
            ast_report,
            &id_report,
            &supply_json,
            rep_s2,
            t0.elapsed().as_secs_f64(),
            args.dry_run,
        )?;
    }

    eprintln!("[ud-compcode] ALL DONE in {:.1}s", t0.elapsed().as_secs_f64());
    Ok(())
}
