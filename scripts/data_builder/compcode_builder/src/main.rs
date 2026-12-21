mod v3;

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use anyhow::{Context, Result};
use clap::Parser;
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

const LCB_SYSTEM_PROMPT: &str = "You are an expert Python programmer. You will be given a question (problem specification) and will generate a correct Python program that matches the specification and passes all tests.";
const LCB_FMT_STARTER: &str = "You will use the following starter code to write the solution to the problem and enclose your code within delimiters.";
const LCB_FMT_STDIO: &str = "Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on the sample inputs). Enclose your code within delimiters as follows. Ensure that when the python program runs, it reads the inputs, runs the algorithm and writes output to STDOUT.";

#[derive(Parser, Debug)]
struct Args {
    #[arg(long, default_value = "D:/AI/Instinct")]
    root: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/tmp/compcode_v1/holdouts.jsonl")]
    holdouts: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/dataset/instinctv2_sft_compcode_v1")]
    sft_out: PathBuf,
    #[arg(long, default_value = "D:/AI/Instinct/dataset/instinctv2_rlvr_compcode_v1")]
    rlvr_out: PathBuf,
    #[arg(long, default_value_t = 24)]
    threads: usize,
    #[arg(long, default_value_t = 20261126)]
    seed: u64,
    #[arg(long, default_value_t = false)]
    v2: bool,
    // ── Instinct V3 Stage S1 / S2 SFT builder options ──
    #[arg(long, default_value_t = false)]
    v3: bool,
    #[arg(long)]
    sources_dir: Option<PathBuf>,
    #[arg(long)]
    tokenizer: Option<PathBuf>,
    #[arg(long, default_value = "s1")]
    stage: String,
    #[arg(long, default_value_t = 16)]
    num_shards: usize,
    #[arg(long, default_value_t = 1.0)]
    budget_scale: f64,
    #[arg(long, default_value_t = 5)]
    global_max_per_prob: usize,
    #[arg(long, default_value_t = false)]
    self_test_holdouts: bool,
    #[arg(long, default_value_t = false)]
    dry_run_supply: bool,
    #[arg(long)]
    lane_overrides: Option<PathBuf>,
    #[arg(long)]
    s2_out: Option<PathBuf>,
    #[arg(long, default_value_t = false)]
    skip_python_ast: bool,
    #[arg(long, default_value_t = 24)]
    ast_workers: usize,
}

#[derive(Deserialize)]
struct HoldoutRow {
    #[allow(dead_code)]
    suite: String,
    #[allow(dead_code)]
    id: String,
    title: String,
    text: String,
}

struct DecontamIndex {
    exact_hashes: HashSet<u64>,
    titles: HashSet<String>,
    ngram13: HashSet<u64>,
}

fn blake64(bytes: &[u8]) -> u64 {
    let mut h = Sha256::new();
    h.update(bytes);
    let out = h.finalize();
    u64::from_le_bytes(out[0..8].try_into().unwrap())
}

fn normalize_words(s: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut cur = String::new();
    for ch in s.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                cur.push(lc);
            }
        } else if !cur.is_empty() {
            words.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        words.push(cur);
    }
    words
}

fn hash_ngram(words: &[String]) -> u64 {
    let mut h = Sha256::new();
    for (i, w) in words.iter().enumerate() {
        if i > 0 {
            h.update(b" ");
        }
        h.update(w.as_bytes());
    }
    let out = h.finalize();
    u64::from_le_bytes(out[0..8].try_into().unwrap())
}

impl DecontamIndex {
    fn from_file(path: &Path) -> Result<Self> {
        let mut exact_hashes = HashSet::new();
        let mut titles = HashSet::new();
        let mut ngram13 = HashSet::new();
        let f = File::open(path).with_context(|| format!("open holdouts {:?}", path))?;
        for line in BufReader::new(f).lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let row: HoldoutRow = serde_json::from_str(&line)?;
            let words = normalize_words(&row.text);
            if words.len() >= 8 {
                exact_hashes.insert(hash_ngram(&words));
            }
            let tnorm = normalize_words(&row.title).join(" ");
            if tnorm.len() >= 14 {
                titles.insert(tnorm);
            }
            if words.len() >= 13 {
                for w in words.windows(13) {
                    ngram13.insert(hash_ngram(w));
                }
            }
        }
        Ok(Self {
            exact_hashes,
            titles,
            ngram13,
        })
    }

    fn is_contaminated(&self, text: &str, title: Option<&str>) -> bool {
        if let Some(t) = title {
            let tnorm = normalize_words(t).join(" ");
            if tnorm.len() >= 14 && self.titles.contains(&tnorm) {
                return true;
            }
        }
        let words = normalize_words(text);
        if words.len() >= 8 && self.exact_hashes.contains(&hash_ngram(&words)) {
            return true;
        }
        if words.len() >= 13 {
            for w in words.windows(13) {
                if self.ngram13.contains(&hash_ngram(w)) {
                    return true;
                }
            }
        }
        false
    }
}

fn has_identity_contamination(text: &str) -> bool {
    let lower = text.to_lowercase();
    const FORBIDDEN: &[&str] = &[
        "qwen",
        "通义千问",
        "千问",
        "alibaba cloud",
        "阿里云",
        "阿里巴巴",
        "通义万相",
        "通义听悟",
        "i am deepseek",
        "i'm deepseek",
        "created by deepseek",
        "developed by deepseek",
        "i am chatgpt",
        "created by openai",
        "i am claude",
        "created by anthropic",
    ];
    FORBIDDEN.iter().any(|k| lower.contains(k))
}

fn is_repetitive_reasoning(rc: &str, strict: bool) -> bool {
    let words = normalize_words(rc);
    if words.len() < 12 {
        return true;
    }
    let min_uniq_ratio = if strict { 0.92 } else { 0.90 };
    let max_same_line = if strict { 3 } else { 4 };
    let max_ping_pong = if strict { 7 } else { 10 };
    let max_pp_density = if strict { 1.6 } else { 2.2 };

    if words.len() >= 30 {
        let total = words.len() - 4;
        let mut uniq: HashSet<u64> = HashSet::with_capacity(total);
        let mut same5 = 0usize;
        for w in words.windows(5) {
            uniq.insert(hash_ngram(w));
            if w[0] == w[1] && w[1] == w[2] && w[2] == w[3] && w[3] == w[4] {
                same5 += 1;
            }
        }
        if same5 > 0 {
            return true;
        }
        let ratio = uniq.len() as f64 / total as f64;
        if ratio < min_uniq_ratio {
            return true;
        }
    }
    // Check identical line repetition
    let mut line_counts: HashMap<&str, usize> = HashMap::new();
    for line in rc.lines() {
        let trimmed = line.trim();
        if trimmed.len() >= 16 {
            let c = line_counts.entry(trimmed).or_insert(0);
            *c += 1;
            if *c >= max_same_line {
                return true;
            }
        }
    }
    // Check self-doubt ping-pong density
    let lower = rc.to_lowercase();
    let ping_pong: usize = [
        "but wait",
        "wait,",
        "wait a second",
        "let me check again",
        "let me double check",
        "actually, wait",
        "hold on,",
        "hmm,",
    ]
    .iter()
    .map(|pat| lower.matches(pat).count())
    .sum();
    if ping_pong > max_ping_pong {
        return true;
    }
    if words.len() >= 200 && (ping_pong as f64 / (words.len() as f64 / 100.0)) > max_pp_density {
        return true;
    }
    false
}

fn has_python_code_block(answer: &str) -> bool {
    let f1 = answer.find("```");
    if let Some(i) = f1 {
        if answer[i + 3..].contains("```") {
            return true;
        }
    }
    false
}

fn strip_nemotron_prefix(user: &str) -> String {
    let mut s = user.trim();
    for prefix in [
        "You are a helpful and harmless assistant. You should think step-by-step before responding to the instruction below.",
        "Please use python programming language only.",
        "You must use ```python for just the final solution code block with the following template:",
        "```python\n# your code here\n```",
        "You must use ```python for just the final solution code block.",
        "Do not write any other code blocks.",
    ] {
        if let Some(pos) = s.find(prefix) {
            if pos < 600 {
                s = s[pos + prefix.len()..].trim_start();
            }
        }
    }
    // Also strip leading "Question:\n" or "Problem:\n"
    for p in ["### Question:\n", "Question:\n", "Problem:\n"] {
        if let Some(rest) = s.strip_prefix(p) {
            s = rest.trim_start();
        }
    }
    s.to_string()
}

fn extract_starter_from_code(code: &str) -> Option<String> {
    let lines: Vec<&str> = code.lines().collect();
    for (i, line) in lines.iter().enumerate() {
        if line.trim_start().starts_with("class Solution") {
            // Grab class Solution + next def line
            let mut out = vec![*line];
            for l2 in lines.iter().skip(i + 1).take(5) {
                let t = l2.trim_start();
                if t.starts_with("def ") {
                    out.push(*l2);
                    out.push("        pass");
                    return Some(out.join("\n"));
                }
            }
        }
    }
    None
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

#[derive(Clone)]
struct SftItem {
    lane: String,
    source: String,
    thinking: bool,
    tokens: usize,
    reasoning_tokens: usize,
    problem_hash: u64,
    priority: u64,
    payload: String, // serialized JSON line {"conversations":[...]}
}

struct TokStub;
impl TokStub {
    fn from_file(_p: &Path) -> Result<Self> {
        Ok(Self)
    }
}

fn count_tokens(_tok: &TokStub, s: &str) -> usize {
    // Calibrated for Instinct 6400-vocab BPE (~3.05 bytes/tok on English+Python)
    ((s.len() as f64) / 3.05).ceil() as usize
}

fn make_sft_payload(
    system: Option<&str>,
    user: &str,
    answer: &str,
    reasoning: Option<&str>,
) -> String {
    let mut convs = Vec::with_capacity(3);
    if let Some(sys) = system {
        if !sys.trim().is_empty() {
            convs.push(json!({"role": "system", "content": sys}));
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
    serde_json::to_string(&json!({"conversations": convs})).unwrap()
}

fn scan_nemotron_file(
    path: &Path,
    decontam: &DecontamIndex,
    tok_path: &Path,
    seed: u64,
    v2: bool,
    decontam_hits: &AtomicUsize,
    rep_drops: &AtomicUsize,
    len_drops: &AtomicUsize,
) -> Result<Vec<SftItem>> {
    let mut reader = BufReader::with_capacity(4 << 20, File::open(path)?);
    let mut all_items = Vec::new();
    let mut batch_chunks: Vec<(u64, Vec<Vec<u8>>)> = Vec::new();
    let mut line_idx = 0u64;
    let mut cur_lines: Vec<Vec<u8>> = Vec::with_capacity(2048);
    let mut cur_bytes = 0usize;
    let mut chunk_start = 0u64;
    let tok_owned = tok_path.to_path_buf();

    let flush = |chunks: &mut Vec<(u64, Vec<Vec<u8>>)>, out: &mut Vec<SftItem>| {
        let taken = std::mem::take(chunks);
        let parts: Vec<Vec<SftItem>> = taken
            .into_par_iter()
            .map(|(base_idx, lines)| {
                let tok = TokStub::from_file(&tok_owned).expect("load tokenizer");
                let mut items = Vec::new();
                for (offset, buf) in lines.into_iter().enumerate() {
                    let cur = base_idx + offset as u64;
                    if buf.len() > 28_000 || buf.len() < 120 {
                        len_drops.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    let Ok(v) = serde_json::from_slice::<Value>(&buf) else {
                        continue;
                    };
                    let Some(msgs) = v.get("messages").and_then(|m| m.as_array()) else {
                        continue;
                    };
                    let user_raw = msgs
                        .iter()
                        .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("user"))
                        .and_then(|m| m.get("content").and_then(|c| c.as_str()))
                        .unwrap_or("");
                    let asst = msgs
                        .iter()
                        .rev()
                        .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("assistant"));
                    let Some(asst) = asst else { continue };
                    let answer = asst.get("content").and_then(|c| c.as_str()).unwrap_or("").trim();
                    let rc = asst
                        .get("reasoning_content")
                        .and_then(|c| c.as_str())
                        .unwrap_or("")
                        .trim();
                    if user_raw.is_empty() || answer.is_empty() || rc.is_empty() {
                        continue;
                    }
                    if !has_python_code_block(answer) {
                        continue;
                    }
                    if rc.len() > 18_500 {
                        len_drops.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    let clean_q = strip_nemotron_prefix(user_raw);
                    if clean_q.len() < 40 {
                        continue;
                    }
                    if decontam.is_contaminated(&clean_q, None) {
                        decontam_hits.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    if has_identity_contamination(&clean_q)
                        || has_identity_contamination(rc)
                        || has_identity_contamination(answer)
                    {
                        continue;
                    }
                    let p_hash = blake64(normalize_words(&clean_q).join(" ").as_bytes());
                    let prio = blake64(&format!("{}:{}:{}", seed, p_hash, cur).into_bytes());
                    let starter = extract_starter_from_code(answer);
                    let is_fn_sol = starter.is_some();

                    // In v2: reserve a problem-hash-disjoint 16% slice for clean distilled no-think LCB pairs
                    if v2 && (p_hash % 100) < 16 {
                        if answer.len() <= 8000 {
                            let user_text = format_lcb_user(&clean_q, starter.as_deref());
                            let total_tok = count_tokens(&tok, &user_text) + count_tokens(&tok, answer) + 64;
                            if total_tok <= 4096 {
                                let lane = if is_fn_sol {
                                    "compcode_nothink_fn"
                                } else {
                                    "compcode_nothink_stdio"
                                };
                                let adj_prio = if is_fn_sol { prio >> 2 } else { prio };
                                items.push(SftItem {
                                    lane: lane.to_string(),
                                    source: "nemotron_cp_v2:clean_nothink".to_string(),
                                    thinking: false,
                                    tokens: total_tok,
                                    reasoning_tokens: 0,
                                    problem_hash: p_hash,
                                    priority: adj_prio,
                                    payload: make_sft_payload(Some(LCB_SYSTEM_PROMPT), &user_text, answer, None),
                                });
                            }
                        }
                        continue;
                    }

                    if is_repetitive_reasoning(rc, v2) {
                        rep_drops.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    let rc_tok = count_tokens(&tok, rc);
                    let max_rc = if v2 { 3800 } else { 4096 };
                    if !(32..=max_rc).contains(&rc_tok) {
                        len_drops.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    let use_lcb_fmt = if v2 { (prio % 10) < 7 } else { (prio % 10) < 6 };
                    let (sys, user_text) = if use_lcb_fmt {
                        (Some(LCB_SYSTEM_PROMPT), format_lcb_user(&clean_q, starter.as_deref()))
                    } else {
                        (
                            Some("You are an expert competitive programmer. Solve the problem in Python 3."),
                            clean_q.clone(),
                        )
                    };
                    let total_tok = count_tokens(&tok, &user_text)
                        + rc_tok
                        + count_tokens(&tok, answer)
                        + 96;
                    if total_tok > 8192 {
                        len_drops.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    let lane = if v2 {
                        if rc_tok <= 650 {
                            "compcode_think_short"
                        } else if rc_tok <= 1650 {
                            "compcode_think_medium"
                        } else {
                            "compcode_think_deep"
                        }
                    } else if rc_tok <= 400 {
                        "compcode_think_short"
                    } else if rc_tok <= 1500 {
                        "compcode_think_medium"
                    } else {
                        "compcode_think_deep"
                    };
                    let adj_prio = if v2 && is_fn_sol { prio >> 2 } else { prio };
                    let payload = make_sft_payload(sys, &user_text, answer, Some(rc));
                    items.push(SftItem {
                        lane: lane.to_string(),
                        source: "nemotron_cp_v2".to_string(),
                        thinking: true,
                        tokens: total_tok,
                        reasoning_tokens: rc_tok,
                        problem_hash: p_hash,
                        priority: adj_prio,
                        payload,
                    });
                }
                items
            })
            .collect();
        for mut p in parts {
            out.append(&mut p);
        }
    };

    let mut line_buf = Vec::with_capacity(65536);
    loop {
        line_buf.clear();
        let n = reader.read_until(b'\n', &mut line_buf)?;
        if n == 0 {
            break;
        }
        line_idx += 1;
        // Skip huge lines immediately without allocating!
        if line_buf.len() > 28_000 || line_buf.len() < 120 {
            len_drops.fetch_add(1, Ordering::Relaxed);
            continue;
        }
        cur_bytes += line_buf.len();
        cur_lines.push(line_buf.clone());
        if cur_bytes >= 8 * 1024 * 1024 || cur_lines.len() >= 1024 {
            batch_chunks.push((chunk_start, std::mem::take(&mut cur_lines)));
            cur_bytes = 0;
            chunk_start = line_idx;
            if batch_chunks.len() >= 24 {
                flush(&mut batch_chunks, &mut all_items);
            }
        }
    }
    if !cur_lines.is_empty() {
        batch_chunks.push((chunk_start, cur_lines));
    }
    if !batch_chunks.is_empty() {
        flush(&mut batch_chunks, &mut all_items);
    }
    Ok(all_items)
}

fn scan_coding4gb_shards(
    root: &Path,
    decontam: &DecontamIndex,
    tok_path: &Path,
    seed: u64,
    v2: bool,
    decontam_hits: &AtomicUsize,
    rep_drops: &AtomicUsize,
) -> Result<Vec<SftItem>> {
    let base = root.join("dataset/instinctv2_sft_coding_tools_4gb");
    let mut pairs = Vec::new();
    for i in 0..32 {
        let t = base.join(format!("train_jsonl/part-{:02}.jsonl", i));
        let p = base.join(format!("provenance/part-{:02}.jsonl", i));
        if t.exists() && p.exists() {
            pairs.push((i, t, p));
        }
    }
    let tok_owned = tok_path.to_path_buf();
    let parts: Vec<Vec<SftItem>> = pairs
        .into_par_iter()
        .map(|(shard_idx, tpath, ppath)| {
            let tok = TokStub::from_file(&tok_owned).expect("load tokenizer");
            let tf = BufReader::new(File::open(&tpath).expect("open train"));
            let pf = BufReader::new(File::open(&ppath).expect("open prov"));
            let mut items = Vec::new();
            for (line_idx, (tline, pline)) in tf.lines().zip(pf.lines()).enumerate() {
                let (Ok(tl), Ok(pl)) = (tline, pline) else { continue };
                let (Ok(row), Ok(prov)) = (
                    serde_json::from_str::<Value>(&tl),
                    serde_json::from_str::<Value>(&pl),
                ) else {
                    continue;
                };
                let cat = prov.get("category").and_then(|c| c.as_str()).unwrap_or("");
                let msgs = row
                    .get("conversations")
                    .or_else(|| row.get("messages"))
                    .and_then(|m| m.as_array());
                let Some(msgs) = msgs else { continue };
                let sys = msgs
                    .iter()
                    .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("system"))
                    .and_then(|m| m.get("content").and_then(|c| c.as_str()));
                let user = msgs
                    .iter()
                    .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("user"))
                    .and_then(|m| m.get("content").and_then(|c| c.as_str()))
                    .unwrap_or("");
                let asst = msgs
                    .iter()
                    .rev()
                    .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("assistant"));
                let Some(asst) = asst else { continue };
                let answer = asst.get("content").and_then(|c| c.as_str()).unwrap_or("").trim();
                let rc = asst
                    .get("reasoning_content")
                    .and_then(|c| c.as_str())
                    .unwrap_or("")
                    .trim();
                if user.is_empty() || answer.is_empty() {
                    continue;
                }
                if has_identity_contamination(user)
                    || has_identity_contamination(answer)
                    || has_identity_contamination(rc)
                {
                    continue;
                }
                if decontam.is_contaminated(user, None) {
                    decontam_hits.fetch_add(1, Ordering::Relaxed);
                    continue;
                }

                let is_contest_think = (cat.starts_with("contest_upstream_pass_100pct_")
                    || cat.starts_with("contest_rstar_")
                    || cat.starts_with("contest_static_")
                    || cat == "ultradata_code_think")
                    && !rc.is_empty();
                let is_math_think = cat == "ultradata_math_think" && !rc.is_empty();
                let is_code_nothink = cat == "ultradata_code_no_think" && rc.is_empty();
                let is_general = matches!(
                    cat,
                    "t2t_mini_full" | "ultradata_instruction_no_think" | "ultradata_chinese_no_think"
                ) && rc.is_empty();
                let is_identity = cat == "identity" || cat == "identity_t2t_mini";

                if !(is_contest_think || is_math_think || is_code_nothink || is_general || is_identity) {
                    continue;
                }

                let p_hash = blake64(normalize_words(user).join(" ").as_bytes());
                let prio = blake64(&format!("{}:c4g:{}:{}:{}", seed, shard_idx, line_idx, cat).into_bytes());

                if is_contest_think {
                    if !has_python_code_block(answer) || rc.len() > 18_500 {
                        continue;
                    }
                    let clean_q = strip_nemotron_prefix(user);
                    let starter = extract_starter_from_code(answer);
                    let is_fn_sol = starter.is_some();

                    // In v2: also contribute clean distilled no-think LCB pairs from rStar & upstream_pass_100pct
                    if v2 && (cat.contains("rstar") || cat.contains("upstream_pass")) && (p_hash % 100) < 16 {
                        if answer.len() <= 8000 {
                            let u_out = if !clean_q.contains("### Format:") {
                                format_lcb_user(&clean_q, starter.as_deref())
                            } else {
                                user.to_string()
                            };
                            let total_tok = count_tokens(&tok, &u_out) + count_tokens(&tok, answer) + 64;
                            if total_tok <= 4096 {
                                let lane = if is_fn_sol {
                                    "compcode_nothink_fn"
                                } else {
                                    "compcode_nothink_stdio"
                                };
                                items.push(SftItem {
                                    lane: lane.to_string(),
                                    source: format!("coding4gb:{}:clean_nothink", cat),
                                    thinking: false,
                                    tokens: total_tok,
                                    reasoning_tokens: 0,
                                    problem_hash: p_hash,
                                    priority: if is_fn_sol { prio >> 2 } else { prio >> 1 },
                                    payload: make_sft_payload(Some(LCB_SYSTEM_PROMPT), &u_out, answer, None),
                                });
                            }
                        }
                        continue;
                    }

                    if is_repetitive_reasoning(rc, v2) {
                        rep_drops.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    let rc_tok = count_tokens(&tok, rc);
                    let max_rc = if v2 { 3800 } else { 4096 };
                    if !(24..=max_rc).contains(&rc_tok) {
                        continue;
                    }
                    let use_lcb = if v2 { (prio % 10) < 7 } else { (prio % 10) < 6 };
                    let (s_out, u_out) = if use_lcb && !clean_q.contains("### Format:") {
                        (Some(LCB_SYSTEM_PROMPT), format_lcb_user(&clean_q, starter.as_deref()))
                    } else {
                        (sys, user.to_string())
                    };
                    let total_tok = count_tokens(&tok, &u_out) + rc_tok + count_tokens(&tok, answer) + 96;
                    if total_tok > 8192 {
                        continue;
                    }
                    let lane = if v2 {
                        if rc_tok <= 650 {
                            "compcode_think_short"
                        } else if rc_tok <= 1650 {
                            "compcode_think_medium"
                        } else {
                            "compcode_think_deep"
                        }
                    } else if rc_tok <= 400 {
                        "compcode_think_short"
                    } else if rc_tok <= 1500 {
                        "compcode_think_medium"
                    } else {
                        "compcode_think_deep"
                    };
                    // Prioritize rStar, upstream_pass_100pct, and LeetCode class Solution traces!
                    let mut adj_prio = if cat.contains("rstar") || cat.contains("upstream_pass") {
                        prio >> 1
                    } else {
                        prio
                    };
                    if v2 && is_fn_sol {
                        adj_prio >>= 2;
                    }
                    items.push(SftItem {
                        lane: lane.to_string(),
                        source: format!("coding4gb:{}", cat),
                        thinking: true,
                        tokens: total_tok,
                        reasoning_tokens: rc_tok,
                        problem_hash: p_hash,
                        priority: adj_prio,
                        payload: make_sft_payload(s_out, &u_out, answer, Some(rc)),
                    });
                } else if is_math_think {
                    if rc.len() > 10_000 || is_repetitive_reasoning(rc, v2) {
                        rep_drops.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    let rc_tok = count_tokens(&tok, rc);
                    let max_m = if v2 { 1800 } else { 2048 };
                    if !(20..=max_m).contains(&rc_tok) {
                        continue;
                    }
                    let total_tok = count_tokens(&tok, user) + rc_tok + count_tokens(&tok, answer) + 64;
                    if total_tok > 4096 {
                        continue;
                    }
                    items.push(SftItem {
                        lane: "math_think".to_string(),
                        source: "coding4gb:math_think".to_string(),
                        thinking: true,
                        tokens: total_tok,
                        reasoning_tokens: rc_tok,
                        problem_hash: p_hash,
                        priority: prio,
                        payload: make_sft_payload(sys, user, answer, Some(rc)),
                    });
                } else if is_code_nothink {
                    // Subsample fast: keep ~25% deterministically before tokenizing
                    if (prio % 4) != 0 {
                        continue;
                    }
                    let total_tok = count_tokens(&tok, user) + count_tokens(&tok, answer) + 48;
                    if total_tok > 4096 {
                        continue;
                    }
                    items.push(SftItem {
                        lane: "python_code_replay".to_string(),
                        source: "coding4gb:ultradata_code_no_think".to_string(),
                        thinking: false,
                        tokens: total_tok,
                        reasoning_tokens: 0,
                        problem_hash: p_hash,
                        priority: prio,
                        payload: make_sft_payload(sys, user, answer, None),
                    });
                } else if is_general {
                    if (prio % 8) != 0 {
                        continue;
                    }
                    let total_tok = count_tokens(&tok, user) + count_tokens(&tok, answer) + 48;
                    if total_tok > 3072 {
                        continue;
                    }
                    items.push(SftItem {
                        lane: "general_replay".to_string(),
                        source: format!("coding4gb:{}", cat),
                        thinking: false,
                        tokens: total_tok,
                        reasoning_tokens: 0,
                        problem_hash: p_hash,
                        priority: prio,
                        payload: make_sft_payload(sys, user, answer, None),
                    });
                } else if is_identity {
                    let total_tok = count_tokens(&tok, user) + count_tokens(&tok, answer) + 32;
                    let payload = make_sft_payload(sys, user, answer, None);
                    for rep in 0..5 {
                        items.push(SftItem {
                            lane: "identity".to_string(),
                            source: "coding4gb:identity".to_string(),
                            thinking: false,
                            tokens: total_tok,
                            reasoning_tokens: 0,
                            problem_hash: p_hash ^ rep,
                            priority: rep,
                            payload: payload.clone(),
                        });
                    }
                }
            }
            items
        })
        .collect();
    Ok(parts.into_iter().flatten().collect())
}

fn is_constructive_multi_answer(desc: &str) -> bool {
    let l = desc.to_lowercase();
    [
        "print any of them",
        "output any of them",
        "print any valid",
        "output any valid",
        "if there are multiple solutions",
        "if there are multiple answers",
        "if there are several",
        "any valid answer",
        "any valid order",
        "any valid permutation",
        "any valid sequence",
        "you may print any",
        "you can print any",
        "you can output any",
        "any of them will be accepted",
        "in any order",
    ]
    .iter()
    .any(|k| l.contains(k))
}

fn is_clean_py3_sol(sol: &str) -> bool {
    let s = sol.trim();
    if s.len() < 15 || s.len() > 6000 {
        return false;
    }
    if s.contains("fileno")
        || s.contains("BytesIO")
        || s.contains("raw_input")
        || s.contains("xrange")
        || s.contains("print ") && !s.contains("print(")
    {
        return false;
    }
    true
}

fn process_taco_and_cc(
    root: &Path,
    decontam: &DecontamIndex,
    tok_path: &Path,
    seed: u64,
    rlvr_out: &Path,
    decontam_hits: &AtomicUsize,
) -> Result<(Vec<SftItem>, serde_json::Value)> {
    let tok = TokStub::from_file(tok_path)?;
    let mut sft_items = Vec::new();
    let mut rlvr_rows: Vec<(String, String, u64, Value)> = Vec::new(); // (diff_bucket, kind, prio, json)

    // 1. TACO
    let taco_path = root.join("dataset/taco/taco.clean.jsonl");
    let mut taco_kept = 0usize;
    let mut taco_fn_rlvr = 0usize;
    let mut taco_io_rlvr = 0usize;
    for (idx, line) in BufReader::new(File::open(&taco_path)?).lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let Ok(r) = serde_json::from_str::<Value>(&line) else { continue };
        let q = r.get("question").and_then(|v| v.as_str()).unwrap_or("").trim();
        if q.len() < 40 {
            continue;
        }
        if decontam.is_contaminated(q, None) {
            decontam_hits.fetch_add(1, Ordering::Relaxed);
            continue;
        }
        if has_identity_contamination(q) {
            continue;
        }
        let is_fn = r.get("is_fn_call").and_then(|v| v.as_bool()).unwrap_or(false);
        let fn_name = r.get("fn_name").and_then(|v| v.as_str()).map(|s| s.to_string());
        let starter_raw = r.get("starter_code").and_then(|v| v.as_str()).unwrap_or("").trim();
        let diff_raw = r.get("difficulty").and_then(|v| v.as_str()).unwrap_or("UNKNOWN");
        let diff_bucket = match diff_raw {
            "EASY" => "easy",
            "MEDIUM" | "MEDIUM_HARD" => "medium",
            "HARD" | "VERY_HARD" => "hard",
            _ => "medium",
        };
        let sols: Vec<&str> = r
            .get("solutions")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str())
                    .filter(|s| is_clean_py3_sol(s))
                    .collect()
            })
            .unwrap_or_default();

        let starter_opt = if is_fn && !starter_raw.is_empty() {
            Some(starter_raw.to_string())
        } else if is_fn {
            sols.first().and_then(|s| extract_starter_from_code(s))
        } else {
            None
        };

        let user_prompt = format_lcb_user(q, starter_opt.as_deref());
        let p_hash = blake64(normalize_words(q).join(" ").as_bytes());
        let prio = blake64(&format!("{}:taco:{}", seed, idx).into_bytes());

        // Emit up to 2 shortest clean solutions for no-think LCB-aligned SFT
        if !sols.is_empty() {
            let mut sorted_sols = sols.clone();
            sorted_sols.sort_by_key(|s| s.len());
            let take_n = if is_fn { 2 } else { 1 };
            for (k, sol) in sorted_sols.iter().take(take_n).enumerate() {
                let ans = format!("```python\n{}\n```", sol.trim());
                let total_tok = count_tokens(&tok, &user_prompt) + count_tokens(&tok, &ans) + 64;
                if total_tok <= 4096 {
                    sft_items.push(SftItem {
                        lane: if is_fn {
                            "compcode_nothink_fn".to_string()
                        } else {
                            "compcode_nothink_stdio".to_string()
                        },
                        source: format!("taco:{}:{}", if is_fn { "fn" } else { "stdio" }, diff_bucket),
                        thinking: false,
                        tokens: total_tok,
                        reasoning_tokens: 0,
                        problem_hash: p_hash ^ (k as u64),
                        priority: prio ^ (k as u64),
                        payload: make_sft_payload(Some(LCB_SYSTEM_PROMPT), &user_prompt, &ans, None),
                    });
                    taco_kept += 1;
                }
            }
        }

        // RLVR problem export (exclude constructive multi-answer; require >=2 tests + 1 reference solution)
        let n_tests = r.get("n_tests").and_then(|v| v.as_u64()).unwrap_or(0);
        if n_tests >= 2 && !sols.is_empty() && !is_constructive_multi_answer(q) {
            if let Some(tests) = r.get("tests") {
                let ins_arr = tests.get("inputs").and_then(|v| v.as_array());
                let outs_arr = tests.get("outputs").and_then(|v| v.as_array());
                if let (Some(ins), Some(outs)) = (ins_arr, outs_arr) {
                    let k = ins.len().min(outs.len()).min(16);
                    if k >= 2 {
                        let mut norm_in = Vec::with_capacity(k);
                        let mut norm_out = Vec::with_capacity(k);
                        let mut total_test_bytes = 0usize;
                        for (i_v, o_v) in ins.iter().take(k).zip(outs.iter().take(k)) {
                            let is_s = if is_fn {
                                if let Some(arr) = i_v.as_array() {
                                    arr.iter()
                                        .map(|a| serde_json::to_string(a).unwrap_or_default())
                                        .collect::<Vec<_>>()
                                        .join("\n")
                                } else if let Some(s) = i_v.as_str() {
                                    s.to_string()
                                } else {
                                    serde_json::to_string(i_v).unwrap_or_default()
                                }
                            } else {
                                i_v.as_str().map(|s| s.to_string()).unwrap_or_else(|| serde_json::to_string(i_v).unwrap_or_default())
                            };
                            let os_s = if is_fn {
                                if let Some(arr) = o_v.as_array() {
                                    if arr.len() == 1 {
                                        serde_json::to_string(&arr[0]).unwrap_or_default()
                                    } else {
                                        serde_json::to_string(o_v).unwrap_or_default()
                                    }
                                } else if let Some(s) = o_v.as_str() {
                                    s.to_string()
                                } else {
                                    serde_json::to_string(o_v).unwrap_or_default()
                                }
                            } else {
                                o_v.as_str().map(|s| s.to_string()).unwrap_or_else(|| serde_json::to_string(o_v).unwrap_or_default())
                            };
                            total_test_bytes += is_s.len() + os_s.len();
                            norm_in.push(is_s);
                            norm_out.push(os_s);
                        }
                        if total_test_bytes <= 250_000 {
                            let p_tok = count_tokens(&tok, &user_prompt) + 64;
                            if p_tok <= 2048 {
                                let mut sorted_sols = sols.clone();
                                sorted_sols.sort_by_key(|s| s.len());
                                let row_json = json!({
                                    "id": format!("taco_{}", idx),
                                    "source": "taco",
                                    "platform": r.get("source").and_then(|v| v.as_str()).unwrap_or("taco"),
                                    "difficulty": diff_bucket,
                                    "is_fn_call": is_fn,
                                    "fn_name": fn_name,
                                    "prompt_tokens": p_tok,
                                    "system_prompt": LCB_SYSTEM_PROMPT,
                                    "user_prompt": user_prompt,
                                    "inputs": norm_in,
                                    "outputs": norm_out,
                                    "ref_solution": sorted_sols[0],
                                });
                                rlvr_rows.push((
                                    diff_bucket.to_string(),
                                    if is_fn { "fn".to_string() } else { "stdio".to_string() },
                                    prio,
                                    row_json,
                                ));
                                if is_fn {
                                    taco_fn_rlvr += 1;
                                } else {
                                    taco_io_rlvr += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. CodeContests
    let cc_path = root.join("dataset/code_contests/code_contests.clean.jsonl");
    let mut cc_kept = 0usize;
    let mut cc_rlvr = 0usize;
    for (idx, line) in BufReader::new(File::open(&cc_path)?).lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let Ok(r) = serde_json::from_str::<Value>(&line) else { continue };
        if r.get("file_io").and_then(|v| v.as_bool()).unwrap_or(false) {
            continue;
        }
        let desc = r.get("description").and_then(|v| v.as_str()).unwrap_or("").trim();
        let name = r.get("name").and_then(|v| v.as_str());
        if desc.len() < 40 {
            continue;
        }
        if decontam.is_contaminated(desc, name) {
            decontam_hits.fetch_add(1, Ordering::Relaxed);
            continue;
        }
        if has_identity_contamination(desc) {
            continue;
        }
        let cf_rating = r.get("cf_rating").and_then(|v| v.as_i64()).unwrap_or(0);
        let diff_bucket = if cf_rating > 0 && cf_rating <= 1300 {
            "easy"
        } else if cf_rating > 1300 && cf_rating <= 1900 {
            "medium"
        } else if cf_rating > 1900 {
            "hard"
        } else {
            match r.get("difficulty").and_then(|v| v.as_str()).unwrap_or("") {
                "A" | "B" | "EASY" => "easy",
                "C" | "D" | "MEDIUM" => "medium",
                _ => "hard",
            }
        };
        let sols: Vec<&str> = r
            .get("solutions_python3")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str())
                    .filter(|s| is_clean_py3_sol(s))
                    .collect()
            })
            .unwrap_or_default();
        if sols.is_empty() {
            continue;
        }
        let user_prompt = format_lcb_user(desc, None);
        let p_hash = blake64(normalize_words(desc).join(" ").as_bytes());
        let prio = blake64(&format!("{}:cc:{}", seed, idx).into_bytes());
        let mut sorted_sols = sols.clone();
        sorted_sols.sort_by_key(|s| s.len());

        let ans = format!("```python\n{}\n```", sorted_sols[0].trim());
        let total_tok = count_tokens(&tok, &user_prompt) + count_tokens(&tok, &ans) + 64;
        if total_tok <= 4096 {
            sft_items.push(SftItem {
                lane: "compcode_nothink_stdio".to_string(),
                source: format!("code_contests:{}", diff_bucket),
                thinking: false,
                tokens: total_tok,
                reasoning_tokens: 0,
                problem_hash: p_hash,
                priority: prio,
                payload: make_sft_payload(Some(LCB_SYSTEM_PROMPT), &user_prompt, &ans, None),
            });
            cc_kept += 1;
        }

        // RLVR export
        if !is_constructive_multi_answer(desc) {
            if let Some(tests) = r.get("tests") {
                let mut ins = Vec::new();
                let mut outs = Vec::new();
                for split in ["public", "private", "generated"] {
                    if ins.len() >= 14 {
                        break;
                    }
                    if let Some(t) = tests.get(split) {
                        let ia = t.get("input").and_then(|v| v.as_array());
                        let oa = t.get("output").and_then(|v| v.as_array());
                        if let (Some(ia), Some(oa)) = (ia, oa) {
                            for (iv, ov) in ia.iter().zip(oa.iter()) {
                                if ins.len() >= 14 {
                                    break;
                                }
                                if let (Some(s1), Some(s2)) = (iv.as_str(), ov.as_str()) {
                                    if s1.len() + s2.len() <= 30_000 {
                                        ins.push(s1.to_string());
                                        outs.push(s2.to_string());
                                    }
                                }
                            }
                        }
                    }
                }
                if ins.len() >= 2 {
                    let p_tok = count_tokens(&tok, &user_prompt) + 64;
                    if p_tok <= 2048 {
                        let row_json = json!({
                            "id": format!("cc_{}", r.get("problem_id").and_then(|v| v.as_str()).unwrap_or(&idx.to_string())),
                            "source": "code_contests",
                            "platform": r.get("source").and_then(|v| v.as_str()).unwrap_or("codeforces"),
                            "difficulty": diff_bucket,
                            "cf_rating": cf_rating,
                            "is_fn_call": false,
                            "fn_name": Value::Null,
                            "prompt_tokens": p_tok,
                            "system_prompt": LCB_SYSTEM_PROMPT,
                            "user_prompt": user_prompt,
                            "inputs": ins,
                            "outputs": outs,
                            "ref_solution": sorted_sols[0],
                        });
                        rlvr_rows.push((diff_bucket.to_string(), "stdio".to_string(), prio, row_json));
                        cc_rlvr += 1;
                    }
                }
            }
        }
    }

    // Write RLVR train + val_200
    fs::create_dir_all(rlvr_out)?;
    rlvr_rows.sort_by_key(|x| x.2);
    let mut val_rows = Vec::new();
    let mut train_rows = Vec::new();
    let mut val_quota: HashMap<(String, String), usize> = HashMap::from([
        (("easy".to_string(), "fn".to_string()), 50),
        (("easy".to_string(), "stdio".to_string()), 50),
        (("medium".to_string(), "fn".to_string()), 50),
        (("medium".to_string(), "stdio".to_string()), 30),
        (("hard".to_string(), "stdio".to_string()), 20),
    ]);
    for (diff, kind, _prio, row) in rlvr_rows {
        let key = (diff, kind);
        let take_val = val_quota.get(&key).copied().unwrap_or(0) > 0;
        if take_val {
            *val_quota.get_mut(&key).unwrap() -= 1;
            val_rows.push(row);
        } else {
            train_rows.push(row);
        }
    }
    {
        let mut wf = BufWriter::new(File::create(rlvr_out.join("train_raw.jsonl"))?);
        for row in &train_rows {
            writeln!(wf, "{}", serde_json::to_string(row)?)?;
        }
    }
    {
        let mut wf = BufWriter::new(File::create(rlvr_out.join("val_200_raw.jsonl"))?);
        for row in &val_rows {
            writeln!(wf, "{}", serde_json::to_string(row)?)?;
        }
    }
    let rlvr_meta = json!({
        "taco_sft_rows": taco_kept,
        "cc_sft_rows": cc_kept,
        "taco_fn_rlvr": taco_fn_rlvr,
        "taco_stdio_rlvr": taco_io_rlvr,
        "cc_rlvr": cc_rlvr,
        "rlvr_train_raw": train_rows.len(),
        "rlvr_val_raw": val_rows.len(),
    });
    Ok((sft_items, rlvr_meta))
}

fn scan_quality_python(
    root: &Path,
    decontam: &DecontamIndex,
    tok_path: &Path,
    seed: u64,
    decontam_hits: &AtomicUsize,
) -> Result<Vec<SftItem>> {
    let path = root.join("dataset/quality_python_sft/continue_sft_reviewed_train.jsonl");
    if !path.exists() {
        return Ok(Vec::new());
    }
    let tok = TokStub::from_file(tok_path)?;
    let mut items = Vec::new();
    for (idx, line) in BufReader::new(File::open(&path)?).lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let Ok(row) = serde_json::from_str::<Value>(&line) else { continue };
        let msgs = row
            .get("conversations")
            .or_else(|| row.get("messages"))
            .and_then(|m| m.as_array());
        let Some(msgs) = msgs else { continue };
        let user = msgs
            .iter()
            .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("user"))
            .and_then(|m| m.get("content").and_then(|c| c.as_str()))
            .unwrap_or("");
        let asst = msgs
            .iter()
            .rev()
            .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("assistant"))
            .and_then(|m| m.get("content").and_then(|c| c.as_str()))
            .unwrap_or("");
        if user.is_empty() || asst.is_empty() {
            continue;
        }
        if decontam.is_contaminated(user, None) {
            decontam_hits.fetch_add(1, Ordering::Relaxed);
            continue;
        }
        if has_identity_contamination(user) || has_identity_contamination(asst) {
            continue;
        }
        let total_tok = count_tokens(&tok, user) + count_tokens(&tok, asst) + 48;
        if total_tok > 4096 {
            continue;
        }
        let p_hash = blake64(normalize_words(user).join(" ").as_bytes());
        let prio = blake64(&format!("{}:qpy:{}", seed, idx).into_bytes());
        items.push(SftItem {
            lane: "python_code_replay".to_string(),
            source: "quality_python_sft".to_string(),
            thinking: false,
            tokens: total_tok,
            reasoning_tokens: 0,
            problem_hash: p_hash,
            priority: prio >> 1, // prioritize reviewed python over generic replay
            payload: make_sft_payload(None, user, asst, None),
        });
    }
    Ok(items)
}

fn main() -> Result<()> {
    let t0 = Instant::now();
    let args = Args::parse();
    rayon::ThreadPoolBuilder::new()
        .num_threads(args.threads)
        .build_global()?;

    if args.v3 {
        let (stage, build_both) = match args.stage.to_lowercase().as_str() {
            "s1" => (v3::select::BuildStage::S1, false),
            "s2" => (v3::select::BuildStage::S2, false),
            "both" => (v3::select::BuildStage::S1, true),
            other => anyhow::bail!("Unsupported --stage {:?}; expected s1, s2, or both", other),
        };
        let sources_dir = args
            .sources_dir
            .clone()
            .unwrap_or_else(|| args.root.join("dataset/v3_sft_sources"));
        let tokenizer = args
            .tokenizer
            .clone()
            .unwrap_or_else(|| args.root.join("model_v3/tokenizer.json"));
        let holdouts = if args.holdouts == PathBuf::from("D:/AI/Instinct/tmp/compcode_v1/holdouts.jsonl") {
            sources_dir.join("holdouts_v3_sft.jsonl")
        } else {
            args.holdouts.clone()
        };
        let cfg = v3::V3Config {
            root: args.root.clone(),
            sources_dir,
            holdouts,
            tokenizer,
            out_dir: args.sft_out.clone(),
            s2_out_dir: args.s2_out.clone(),
            stage,
            build_both,
            seed: args.seed,
            num_shards: args.num_shards,
            budget_scale: args.budget_scale,
            global_max_per_prob: args.global_max_per_prob,
            self_test_holdouts: args.self_test_holdouts,
            dry_run_supply: args.dry_run_supply,
            lane_overrides: args.lane_overrides.clone(),
            skip_python_ast: args.skip_python_ast,
            ast_workers: args.ast_workers,
        };
        return v3::run(&cfg);
    }

    let tok_path = args.root.join("model/tokenizer.json");
    eprintln!("[1/5] Loading decontamination index from {:?}...", args.holdouts);
    let decontam = DecontamIndex::from_file(&args.holdouts)?;
    eprintln!(
        "  Holdouts indexed: {} exact hashes, {} titles, {} 13-grams ({:.2}s)",
        decontam.exact_hashes.len(),
        decontam.titles.len(),
        decontam.ngram13.len(),
        t0.elapsed().as_secs_f64()
    );

    let decontam_hits = AtomicUsize::new(0);
    let rep_drops = AtomicUsize::new(0);
    let len_drops = AtomicUsize::new(0);

    eprintln!("[2/5] Scanning Nemotron-CP-v2 Python (48 GB) in parallel ({} threads, v2={})...", args.threads, args.v2);
    let t1 = Instant::now();
    let mut nem_items = Vec::new();
    for part in [
        "dataset/competitive-coding/data/competitive_programming_python_00.jsonl",
        "dataset/competitive-coding/data/competitive_programming_python_01.jsonl",
    ] {
        let p = args.root.join(part);
        if p.exists() {
            let mut sub = scan_nemotron_file(&p, &decontam, &tok_path, args.seed, args.v2, &decontam_hits, &rep_drops, &len_drops)?;
            eprintln!("  {} -> {} clean candidates ({:.1}s)", part, sub.len(), t1.elapsed().as_secs_f64());
            nem_items.append(&mut sub);
        }
    }

    eprintln!("[3/5] Scanning coding_tools_4gb (32 shards) & quality_python_sft...");
    let t2 = Instant::now();
    let mut c4g_items = scan_coding4gb_shards(&args.root, &decontam, &tok_path, args.seed, args.v2, &decontam_hits, &rep_drops)?;
    let mut qpy_items = scan_quality_python(&args.root, &decontam, &tok_path, args.seed, &decontam_hits)?;
    eprintln!(
        "  coding_tools_4gb -> {} items, quality_python_sft -> {} items ({:.1}s)",
        c4g_items.len(),
        qpy_items.len(),
        t2.elapsed().as_secs_f64()
    );

    let (mut tc_items, rlvr_meta) = if args.v2 {
        eprintln!("[4/5] Skipping raw TACO/CodeContests SFT in v2 mode (zero golfed submissions; RLVR pool preserved)...");
        (Vec::new(), json!({"skipped_in_v2": true}))
    } else {
        eprintln!("[4/5] Processing TACO + CodeContests (SFT + RLVR export)...");
        let t3 = Instant::now();
        let res = process_taco_and_cc(&args.root, &decontam, &tok_path, args.seed, &args.rlvr_out, &decontam_hits)?;
        eprintln!("  TACO+CC -> {} SFT items, RLVR={} ({:.1}s)", res.0.len(), res.1, t3.elapsed().as_secs_f64());
        res
    };

    // Combine & select by lane token budgets with per-problem dedup (max 2 traces/problem in think)
    let mut all = Vec::with_capacity(nem_items.len() + c4g_items.len() + qpy_items.len() + tc_items.len());
    all.append(&mut nem_items);
    all.append(&mut c4g_items);
    all.append(&mut qpy_items);
    all.append(&mut tc_items);

    let mut by_lane: HashMap<String, Vec<SftItem>> = HashMap::new();
    for item in all {
        by_lane.entry(item.lane.clone()).or_default().push(item);
    }

    let quotas: &[(&str, usize, usize)] = if args.v2 {
        // v2 (~155M tokens -> ~10.8k packed 16K blocks -> ~3.3 hours/epoch!)
        // Concise-balanced clean thinking + clean distilled no-think + strong Python replay
        &[
            ("compcode_think_short", 20_000_000, 2),
            ("compcode_think_medium", 52_000_000, 2),
            ("compcode_think_deep", 36_000_000, 2),
            ("compcode_nothink_fn", 8_000_000, 1),
            ("compcode_nothink_stdio", 12_000_000, 1),
            ("math_think", 12_000_000, 1),
            ("python_code_replay", 22_000_000, 1),
            ("general_replay", 6_000_000, 1),
            ("identity", 250_000, 10),
        ]
    } else {
        // v1 (~280M target)
        &[
            ("compcode_think_short", 28_000_000, 2),
            ("compcode_think_medium", 85_000_000, 2),
            ("compcode_think_deep", 62_000_000, 2),
            ("compcode_nothink_fn", 22_000_000, 2),
            ("compcode_nothink_stdio", 28_000_000, 1),
            ("math_think", 20_000_000, 1),
            ("python_code_replay", 30_000_000, 1),
            ("general_replay", 10_000_000, 1),
            ("identity", 250_000, 10),
        ]
    };

    eprintln!("[5/5] Selecting by lane quotas & writing 16 shuffled JSONL shards...");
    let mut selected: Vec<SftItem> = Vec::new();
    let mut lane_stats = serde_json::Map::new();
    for &(lane, budget, max_per_prob) in quotas {
        let mut pool = by_lane.remove(lane).unwrap_or_default();
        let supply_rows = pool.len();
        let supply_tok: usize = pool.iter().map(|x| x.tokens).sum();
        pool.sort_by_key(|x| x.priority);
        let mut used_tok = 0usize;
        let mut used_rows = 0usize;
        let mut prob_counts: HashMap<u64, usize> = HashMap::new();
        let mut src_counts: HashMap<String, usize> = HashMap::new();
        for item in pool {
            if used_tok >= budget {
                break;
            }
            let pc = prob_counts.entry(item.problem_hash).or_insert(0);
            if *pc >= max_per_prob {
                continue;
            }
            *pc += 1;
            used_tok += item.tokens;
            used_rows += 1;
            *src_counts.entry(item.source.clone()).or_insert(0) += 1;
            selected.push(item);
        }
        eprintln!(
            "  lane={:<24} selected={:>6} rows ({:>6.1}M tok) / supply={:>7} rows ({:>6.1}M tok)",
            lane,
            used_rows,
            used_tok as f64 / 1e6,
            supply_rows,
            supply_tok as f64 / 1e6
        );
        lane_stats.insert(
            lane.to_string(),
            json!({
                "selected_rows": used_rows,
                "selected_tokens": used_tok,
                "target_tokens": budget,
                "supply_rows": supply_rows,
                "supply_tokens": supply_tok,
                "sources": src_counts,
            }),
        );
    }

    // Global deterministic shuffle
    selected.sort_by_key(|x| blake64(&format!("{}:shuf:{}:{}", args.seed, x.priority, x.problem_hash).into_bytes()));

    let train_dir = args.sft_out.join("train_jsonl");
    let prov_dir = args.sft_out.join("provenance");
    fs::create_dir_all(&train_dir)?;
    fs::create_dir_all(&prov_dir)?;
    let n_shards = 16usize;
    let mut train_writers: Vec<BufWriter<File>> = (0..n_shards)
        .map(|i| BufWriter::new(File::create(train_dir.join(format!("part-{:02}.jsonl", i))).unwrap()))
        .collect();
    let mut prov_writers: Vec<BufWriter<File>> = (0..n_shards)
        .map(|i| BufWriter::new(File::create(prov_dir.join(format!("part-{:02}.jsonl", i))).unwrap()))
        .collect();

    let mut total_tokens = 0usize;
    let mut think_tokens = 0usize;
    let mut think_rows = 0usize;
    let mut rc_tokens_all: Vec<usize> = Vec::new();
    for (idx, item) in selected.iter().enumerate() {
        let s = idx % n_shards;
        writeln!(train_writers[s], "{}", item.payload)?;
        writeln!(
            prov_writers[s],
            "{}",
            json!({
                "lane": item.lane,
                "source": item.source,
                "thinking": item.thinking,
                "tokens": item.tokens,
                "reasoning_tokens": item.reasoning_tokens,
            })
        )?;
        total_tokens += item.tokens;
        if item.thinking {
            think_tokens += item.tokens;
            think_rows += 1;
            rc_tokens_all.push(item.reasoning_tokens);
        }
    }
    for w in &mut train_writers {
        w.flush()?;
    }
    for w in &mut prov_writers {
        w.flush()?;
    }
    rc_tokens_all.sort_unstable();
    let pct = |p: usize| -> usize {
        if rc_tokens_all.is_empty() {
            0
        } else {
            rc_tokens_all[(rc_tokens_all.len() * p / 100).min(rc_tokens_all.len() - 1)]
        }
    };

    let report = json!({
        "status": "assembled",
        "elapsed_seconds": t0.elapsed().as_secs_f64(),
        "seed": args.seed,
        "shards": n_shards,
        "total_rows": selected.len(),
        "total_tokens": total_tokens,
        "think_rows": think_rows,
        "think_tokens": think_tokens,
        "think_token_share": think_tokens as f64 / total_tokens.max(1) as f64,
        "reasoning_token_quantiles": {
            "p10": pct(10),
            "p25": pct(25),
            "p50": pct(50),
            "p75": pct(75),
            "p90": pct(90),
            "p99": pct(99),
            "max": rc_tokens_all.last().copied().unwrap_or(0),
        },
        "decontamination": {
            "holdouts_file": args.holdouts.to_string_lossy(),
            "holdout_13grams": decontam.ngram13.len(),
            "rejected_contaminated_rows": decontam_hits.load(Ordering::Relaxed),
        },
        "repetition_drops": rep_drops.load(Ordering::Relaxed),
        "length_drops": len_drops.load(Ordering::Relaxed),
        "lanes": lane_stats,
        "rlvr_pool": rlvr_meta,
    });
    fs::write(
        args.sft_out.join("build.report.json"),
        serde_json::to_string_pretty(&report)? + "\n",
    )?;
    eprintln!(
        "DONE in {:.1}s! total_rows={} total_tokens={:.2}M think_share={:.1}% decontam_rejected={}",
        t0.elapsed().as_secs_f64(),
        selected.len(),
        total_tokens as f64 / 1e6,
        100.0 * think_tokens as f64 / total_tokens.max(1) as f64,
        decontam_hits.load(Ordering::Relaxed)
    );
    Ok(())
}
