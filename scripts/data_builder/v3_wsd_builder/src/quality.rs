use aho_corasick::{AhoCorasick, AhoCorasickBuilder};
use regex::Regex;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

pub const MAX_TEXT_BYTES: usize = 250_000;
pub const MIN_TEXT_BYTES: usize = 80;

pub fn text_fingerprint_128(text: &str) -> u128 {
    let mut h = Sha256::new();
    h.update(text.trim().as_bytes());
    let out = h.finalize();
    u128::from_be_bytes(out[0..16].try_into().unwrap())
}

pub fn shuffle_key_128(seed: u64, fp128: u128) -> u128 {
    let mut h = Sha256::new();
    h.update(seed.to_be_bytes());
    h.update(fp128.to_be_bytes());
    let out = h.finalize();
    u128::from_be_bytes(out[0..16].try_into().unwrap())
}

fn control_and_spam_ac() -> &'static AhoCorasick {
    static AC: OnceLock<AhoCorasick> = OnceLock::new();
    AC.get_or_init(|| {
        AhoCorasickBuilder::new()
            .ascii_case_insensitive(true)
            .build([
                "<|im_start|>",
                "<|im_end|>",
                "<|endoftext|>",
                "[assistant/analysis]",
                "write a paper online",
                "online casino",
                "click here to buy",
                "-----begin rsa private key-----",
                "-----begin ec private key-----",
                "-----begin openssh private key-----",
                "-----begin dsa private key-----",
                "-----begin private key-----",
            ])
            .expect("valid control/spam automaton")
    })
}

/// High-precision foreign AI assistant self-identification claims.
/// Deliberately avoids false-positive drops on factual mentions (e.g. `glm::vec3`,
/// `minimax` algorithm, `openai` SDK imports, or discussions about LLMs).
fn identity_claim_ac() -> &'static AhoCorasick {
    static AC: OnceLock<AhoCorasick> = OnceLock::new();
    AC.get_or_init(|| {
        AhoCorasickBuilder::new()
            .ascii_case_insensitive(true)
            .build([
                "i am qwen",
                "i'm qwen",
                "as qwen,",
                "my name is qwen",
                "created by alibaba",
                "developed by alibaba",
                "developed by alibaba cloud",
                "i am deepseek",
                "i'm deepseek",
                "created by deepseek",
                "developed by deepseek",
                "i am chatgpt",
                "i'm chatgpt",
                "created by openai",
                "developed by openai",
                "as an ai language model developed by openai",
                "i am claude",
                "i'm claude",
                "created by anthropic",
                "developed by anthropic",
                "i am gemini",
                "created by google deepmind",
                "i am minicpm",
                "developed by openbmb",
                "created by modelbest",
                "i am glm",
                "i'm glm",
                "i am chatglm",
                "i'm chatglm",
                "created by zhipu",
                "developed by zhipu",
                "created by zhipu ai",
                "developed by zhipu ai",
                "我是通义千问",
                "我是千问",
                "我是文心一言",
                "我是豆包",
                "我是kimi",
                "我是deepseek",
                "我是chatgpt",
                "我是claude",
                "我是智谱",
                "我是chatglm",
                "我是glm",
                "由阿里云开发",
                "由阿里巴巴开发",
                "由深度求索开发",
                "由openai开发",
                "由面壁智能",
                "由百度研发",
                "由智谱ai",
                "由智谱清言",
                "由月之暗面",
            ])
            .expect("valid identity claim automaton")
    })
}

fn secret_token_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?:sk-[A-Za-z0-9_-]{24,}|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})")
            .expect("valid secret regex")
    })
}

fn has_literal_secret(text: &str) -> bool {
    for m in secret_token_re().find_iter(text) {
        let uniq: HashSet<u8> = m.as_str().bytes().collect();
        if uniq.len() >= 12 {
            return true;
        }
    }
    false
}

fn has_merge_conflict(text: &str) -> bool {
    let mut has_start = false;
    let mut has_mid = false;
    let mut has_end = false;
    for line in text.lines() {
        if line.starts_with("<<<<<<< ") {
            has_start = true;
        } else if line == "=======" {
            has_mid = true;
        } else if line.starts_with(">>>>>>> ") {
            has_end = true;
        }
        if has_start && has_mid && has_end {
            return true;
        }
    }
    false
}

fn has_html_wrapper(text: &str) -> bool {
    let head_end = text.floor_char_boundary(text.len().min(500));
    let tail_start = text.ceil_char_boundary(text.len().saturating_sub(1000));
    let head = text[..head_end].to_ascii_lowercase();
    let tail = text[tail_start..].to_ascii_lowercase();
    head.contains("<html") && tail.contains("</html>")
}

fn has_excessive_line_repetition(text: &str) -> bool {
    let mut counts: HashMap<String, usize> = HashMap::new();
    for line in text.lines() {
        let norm: String = line
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_ascii_lowercase();
        if norm.len() >= 80 {
            let c = counts.entry(norm).or_insert(0);
            *c += 1;
            if *c >= 4 {
                return true;
            }
        }
    }
    false
}

/// Bucket label for token-length histograms (`0-4k`, `4k-8k`, `8k-16k`, `>16k`).
pub fn token_length_bucket(token_count: u64) -> &'static str {
    if token_count <= 4096 {
        "0-4k"
    } else if token_count <= 8192 {
        "4k-8k"
    } else if token_count <= 16384 {
        "8k-16k"
    } else {
        ">16k"
    }
}

/// Extract ASCII identifier/word tokens matching `[A-Za-z_][A-Za-z_0-9]*` (lowercased),
/// mirroring `scripts/data_builder/rebalance_code_think_lane.py::repetitive`.
fn extract_ident_words(text: &str) -> Vec<String> {
    let mut words = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            words.push(text[start..i].to_ascii_lowercase());
        } else {
            i += 1;
        }
    }
    words
}

fn hash_5gram(words: &[u64]) -> u64 {
    // SplitMix64-inspired positional mix over 5 word hashes.
    let mut h = 0x9e37_79b9_7f4a_7c15u64;
    for &w in words {
        h ^= w.wrapping_add(0x9e37_79b9_7f4a_7c15).wrapping_add(h << 6).wrapping_add(h >> 2);
    }
    h
}

fn hash_word(w: &str) -> u64 {
    // FNV-1a 64-bit
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in w.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn slice_unique_5gram_ratio(wh: &[u64]) -> f64 {
    if wh.len() < 5 {
        return 1.0;
    }
    let total = wh.len() - 4;
    let mut uniq: HashSet<u64> = HashSet::with_capacity(total);
    for i in 0..total {
        uniq.insert(hash_5gram(&wh[i..i + 5]));
    }
    uniq.len() as f64 / total as f64
}

/// Compute global unique 5-gram ratio on `[A-Za-z_][A-Za-z_0-9]*` tokens (None if `< 30` words).
#[cfg(test)]
pub fn unique_5gram_ratio(text: &str) -> Option<f64> {
    let words = extract_ident_words(text);
    if words.len() < 30 {
        return None;
    }
    let wh: Vec<u64> = words.iter().map(|w| hash_word(w)).collect();
    Some(slice_unique_5gram_ratio(&wh))
}

fn has_contiguous_repeat_loop(wh: &[u64]) -> bool {
    let n = wh.len();
    if n < 20 {
        return false;
    }
    // Single-to-3-word phrase repeated >= 10 times consecutively (e.g. "wait wait wait ...").
    for k in 1..=3 {
        let need = 10 * k;
        if n < need {
            continue;
        }
        let mut run = k;
        for i in k..n {
            if wh[i] == wh[i - k] {
                run += 1;
                if run >= need {
                    return true;
                }
            } else {
                run = k;
            }
        }
    }
    // 4-to-48-word phrase repeated >= 5 times consecutively (degenerate reasoning sentence loop).
    for k in 4..=48 {
        let need = 5 * k;
        if n < need {
            continue;
        }
        let mut run = k;
        for i in k..n {
            if wh[i] == wh[i - k] {
                run += 1;
                if run >= need {
                    return true;
                }
            } else {
                run = k;
            }
        }
    }
    false
}

/// Extract the `### Analysis` reasoning span when present so draft code inside thinking
/// is not double-counted against the clean final code inside `### Solution`.
fn extract_reasoning_span(text: &str) -> &str {
    if let Some(pos) = text.find("### Analysis\n") {
        let after = &text[pos + "### Analysis\n".len()..];
        if let Some(end) = after.find("\n\n### Solution\n") {
            return &after[..end];
        }
        return after;
    }
    text
}

/// Default long-CoT thresholds calibrated on 600 raw 0-16K+ OpenCodeReasoning traces:
/// flat global `< 0.88` dropped 33.8% of think blocks (48.4% whole-doc) in 8K-16K due to
/// normal Zipf vocabulary reuse, whereas a 512-word sliding window `< 0.70` + global `< 0.72`
/// yields ~0% false positives on healthy 0-16K traces while catching genuine local/global loops.
pub const DEFAULT_COT_WINDOW_WORDS: usize = 512;
pub const DEFAULT_COT_WINDOW_STEP: usize = 256;
pub const DEFAULT_COT_WINDOW_MIN_UNIQ5: f64 = 0.70;
pub const DEFAULT_COT_GLOBAL_MIN_UNIQ5: f64 = 0.72;

/// Detect degenerate repetition loops in `code_comp` long-CoT records.
/// Pass `global_threshold_override = Some(0.88)` to enforce strict SFT-lane filtering.
pub fn check_cot_loop(text: &str, global_threshold_override: Option<f64>) -> Option<&'static str> {
    let span = extract_reasoning_span(text);
    let words = extract_ident_words(span);
    if words.len() < 30 {
        return None;
    }
    let wh: Vec<u64> = words.iter().map(|w| hash_word(w)).collect();
    if has_contiguous_repeat_loop(&wh) {
        return Some("cot_loop_repeat_span");
    }
    let glob = slice_unique_5gram_ratio(&wh);
    let min_glob = global_threshold_override.unwrap_or(DEFAULT_COT_GLOBAL_MIN_UNIQ5);
    if glob < min_glob {
        return Some("cot_loop_5gram_global");
    }
    if wh.len() > DEFAULT_COT_WINDOW_WORDS {
        let mut st = 0usize;
        while st + DEFAULT_COT_WINDOW_WORDS <= wh.len() {
            if slice_unique_5gram_ratio(&wh[st..st + DEFAULT_COT_WINDOW_WORDS]) < DEFAULT_COT_WINDOW_MIN_UNIQ5 {
                return Some("cot_loop_5gram_window");
            }
            st += DEFAULT_COT_WINDOW_STEP;
        }
        let tail_start = wh.len() - DEFAULT_COT_WINDOW_WORDS;
        if slice_unique_5gram_ratio(&wh[tail_start..]) < DEFAULT_COT_WINDOW_MIN_UNIQ5 {
            return Some("cot_loop_5gram_window");
        }
    }
    None
}

/// Common quality, safety, encoding, credential, and foreign-identity checks.
/// Returns `None` if clean, or `Some(reason)` if rejected.
pub fn check_text_quality(text: &str, is_code: bool) -> Option<&'static str> {
    let bytes = text.as_bytes();
    if bytes.len() < MIN_TEXT_BYTES {
        return Some("too_short_bytes");
    }
    if bytes.len() > MAX_TEXT_BYTES {
        return Some("too_large_bytes");
    }
    if bytes.contains(&0) || text.contains('\u{FFFD}') {
        return Some("invalid_encoding");
    }
    if text
        .bytes()
        .any(|b| b < 32 && b != b'\r' && b != b'\n' && b != b'\t')
    {
        return Some("control_chars");
    }
    if control_and_spam_ac().is_match(text) {
        return Some("control_or_spam_or_privkey");
    }
    if identity_claim_ac().is_match(text) {
        return Some("foreign_identity_claim");
    }
    if has_literal_secret(text) {
        return Some("credential_literal");
    }
    if is_code {
        if has_merge_conflict(text) {
            return Some("unresolved_merge_conflict");
        }
        if has_html_wrapper(text) {
            return Some("html_in_code");
        }
    }
    if has_excessive_line_repetition(text) {
        return Some("excessive_line_repetition");
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_diverse_words(n: usize, prefix: &str) -> String {
        (0..n)
            .map(|i| format!("{prefix}_tok_{i}_{}", (i * 37 + 13) % 997))
            .collect::<Vec<_>>()
            .join(" ")
    }

    #[test]
    fn glm_zhipu_identity_claims_rejected() {
        let pad = " This is a standard mathematics explanation covering quadratic equations and proofs in detail.";
        for claim in [
            "Hello, I am GLM, an assistant.",
            "I'm ChatGLM helping you solve problems.",
            "This model was created by Zhipu AI for reasoning.",
            "你好，我是智谱开发的语言模型，可以解答数学题。",
        ] {
            let sample = format!("{claim}{pad}");
            assert_eq!(
                check_text_quality(&sample, false),
                Some("foreign_identity_claim"),
                "failed to reject claim: {claim}"
            );
        }
    }

    #[test]
    fn token_length_bucket_boundaries() {
        assert_eq!(token_length_bucket(0), "0-4k");
        assert_eq!(token_length_bucket(4096), "0-4k");
        assert_eq!(token_length_bucket(4097), "4k-8k");
        assert_eq!(token_length_bucket(8192), "4k-8k");
        assert_eq!(token_length_bucket(8193), "8k-16k");
        assert_eq!(token_length_bucket(16384), "8k-16k");
        assert_eq!(token_length_bucket(16385), ">16k");
    }

    #[test]
    fn cot_loop_accepts_healthy_and_draft_vs_solution_reuse() {
        let draft_code = make_diverse_words(120, "step");
        let doc = format!(
            "### Problem\nCompute minimum path cost in weighted directed graph.\n\n### Analysis\n{}\n\n### Solution\n```python\n{}\n```",
            draft_code, draft_code
        );
        assert_eq!(check_cot_loop(&doc, None), None);
        assert!(unique_5gram_ratio(&draft_code).unwrap() > 0.99);
        assert_eq!(unique_5gram_ratio("short text with few words"), None);
    }

    #[test]
    fn cot_loop_rejects_contiguous_repeat_span() {
        let lead = make_diverse_words(40, "intro");
        let stutter = "wait ".repeat(12);
        let doc = format!("### Analysis\n{lead} {stutter}");
        assert_eq!(check_cot_loop(&doc, None), Some("cot_loop_repeat_span"));

        let phrase = "let us recheck the boundary condition carefully ";
        let doc2 = format!("### Analysis\n{lead} {}", phrase.repeat(6));
        assert_eq!(check_cot_loop(&doc2, None), Some("cot_loop_repeat_span"));
    }

    #[test]
    fn cot_loop_rejects_global_and_local_window_loops() {
        // Aperiodic repetition of 7-word clauses interleaved with unique bridge tokens
        // avoids exact period <= 48 so the 5-gram global and window gates are exercised directly.
        let clauses: Vec<String> = (0..6)
            .map(|k| format!("clause_{k} alpha_{k} beta_{k} gamma_{k} delta_{k} epsilon_{k} zeta_{k}"))
            .collect();
        let mut global_loop = Vec::new();
        for i in 0..36 {
            let idx = (i * 5 + (i / 6) * 2 + (i % 4)) % clauses.len();
            global_loop.push(format!("{} bridge_{i}", clauses[idx]));
        }
        let doc_global = format!("### Analysis\n{}", global_loop.join(" "));
        assert_eq!(check_cot_loop(&doc_global, None), Some("cot_loop_5gram_global"));

        // Embed a ~600-word aperiodic loop inside 2,400 words of diverse reasoning:
        // global unique 5-gram stays > 0.72, while the 512-word sliding window triggers.
        let head = make_diverse_words(1200, "head");
        let tail = make_diverse_words(1200, "tail");
        let mut mid = Vec::new();
        for i in 0..76 {
            let idx = (i * 5 + (i / 6) * 2 + (i % 4)) % clauses.len();
            mid.push(format!("{} midbr_{i}", clauses[idx]));
        }
        let doc_local = format!("### Analysis\n{head} {} {tail}", mid.join(" "));
        assert!(unique_5gram_ratio(&doc_local).unwrap() > DEFAULT_COT_GLOBAL_MIN_UNIQ5);
        assert_eq!(check_cot_loop(&doc_local, None), Some("cot_loop_5gram_window"));
    }

    #[test]
    fn cot_loop_honors_global_threshold_override() {
        // Construct a trace whose global unique 5-gram ratio sits between 0.75 and 0.86.
        let base = make_diverse_words(160, "uniq");
        let repeated_chunk = (0..32)
            .map(|i| format!("reuse_var_{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let body = format!("{base} {repeated_chunk} {repeated_chunk}");
        let r = unique_5gram_ratio(&body).unwrap();
        assert!(r > 0.75 && r < 0.88, "unexpected ratio {r}");
        let doc = format!("### Analysis\n{body}");
        assert_eq!(check_cot_loop(&doc, None), None);
        assert_eq!(check_cot_loop(&doc, Some(0.88)), Some("cot_loop_5gram_global"));
    }
}
