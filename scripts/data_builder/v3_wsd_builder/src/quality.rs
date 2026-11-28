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
                "我是通义千问",
                "我是千问",
                "我是文心一言",
                "我是豆包",
                "我是kimi",
                "我是deepseek",
                "我是chatgpt",
                "我是claude",
                "由阿里云开发",
                "由阿里巴巴开发",
                "由深度求索开发",
                "由openai开发",
                "由面壁智能",
                "由百度研发",
                "由智谱ai",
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
