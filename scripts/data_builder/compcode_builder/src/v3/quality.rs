use aho_corasick::{AhoCorasick, AhoCorasickBuilder};
use regex::Regex;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

use super::decontam::{hash_words, is_cjk, normalize_words_v3};

pub const EXTERNAL_IDENTITY_PATTERNS: &[&str] = &[
    "qwen",
    "通义千问",
    "千问",
    "alibaba cloud",
    "阿里云",
    "通义万相",
    "通义听悟",
    "minicpm",
    "openbmb",
    "modelbest",
    "面壁智能",
    "小钢炮",
    "liquid ai",
    "i am deepseek",
    "i'm deepseek",
    "created by deepseek",
    "developed by deepseek",
    "deepseek-r1",
    "i am chatgpt",
    "i'm chatgpt",
    "created by openai",
    "developed by openai",
    "as an ai developed by openai",
    "i am claude",
    "i'm claude",
    "created by anthropic",
    "developed by anthropic",
    "i am gemini",
    "created by google",
    "developed by google",
    "i am llama",
    "created by meta",
    "i am kimi",
    "moonshot ai",
    "智谱清言",
    "文心一言",
    "讯飞星火",
    "腾讯混元",
    "华为盘古",
];

pub const LEGACY_INSTINCT_PATTERNS: &[&str] = &[
    "instinctv1",
    "instinctv2",
    "instinct-v1",
    "instinct-v2",
    "instinct v1",
    "instinct v2",
    "instinctv1moe",
];

pub struct IdentityFilter {
    ext_ac: AhoCorasick,
    legacy_ac: AhoCorasick,
    ext_hits: Vec<AtomicUsize>,
    legacy_hits: Vec<AtomicUsize>,
}

impl IdentityFilter {
    pub fn new() -> Self {
        let ext_ac = AhoCorasickBuilder::new()
            .ascii_case_insensitive(true)
            .build(EXTERNAL_IDENTITY_PATTERNS)
            .expect("build external identity AC");
        let legacy_ac = AhoCorasickBuilder::new()
            .ascii_case_insensitive(true)
            .build(LEGACY_INSTINCT_PATTERNS)
            .expect("build legacy instinct AC");
        Self {
            ext_ac,
            legacy_ac,
            ext_hits: (0..EXTERNAL_IDENTITY_PATTERNS.len())
                .map(|_| AtomicUsize::new(0))
                .collect(),
            legacy_hits: (0..LEGACY_INSTINCT_PATTERNS.len())
                .map(|_| AtomicUsize::new(0))
                .collect(),
        }
    }

    /// Check text for identity leakage.
    /// When `is_authored_anchor` is true, external vendor denial terms are allowed
    /// (so authored anchors can explicitly say "I am not Qwen / MiniCPM"), while
    /// legacy `InstinctV1`/`InstinctV2` strings are ALWAYS rejected.
    pub fn is_contaminated(&self, text: &str, is_authored_anchor: bool) -> bool {
        if let Some(m) = self.legacy_ac.find(text) {
            self.legacy_hits[m.pattern().as_usize()].fetch_add(1, Ordering::Relaxed);
            return true;
        }
        if !is_authored_anchor {
            if let Some(m) = self.ext_ac.find(text) {
                self.ext_hits[m.pattern().as_usize()].fetch_add(1, Ordering::Relaxed);
                return true;
            }
        }
        false
    }

    pub fn keyword_hit_report(&self) -> HashMap<String, usize> {
        let mut out = HashMap::new();
        for (i, pat) in EXTERNAL_IDENTITY_PATTERNS.iter().enumerate() {
            let c = self.ext_hits[i].load(Ordering::Relaxed);
            if c > 0 {
                out.insert((*pat).to_string(), c);
            }
        }
        for (i, pat) in LEGACY_INSTINCT_PATTERNS.iter().enumerate() {
            let c = self.legacy_hits[i].load(Ordering::Relaxed);
            if c > 0 {
                out.insert(format!("legacy:{pat}"), c);
            }
        }
        out
    }
}

/// Normalize CRLF/CR to LF and trim surrounding Unicode whitespace.
pub fn sanitize_crlf(s: &str) -> String {
    if s.contains('\r') {
        s.replace("\r\n", "\n").replace('\r', "\n").trim().to_string()
    } else {
        s.trim().to_string()
    }
}

/// Strip trailing `/no_think` or `/think` control markers from UltraData-SFT-2605 turns.
pub fn sanitize_ultradata_turn(s: &str) -> String {
    let mut cur = sanitize_crlf(s);
    loop {
        let trimmed = cur.trim_end();
        if let Some(rest) = trimmed.strip_suffix("/no_think") {
            cur = rest.trim_end().to_string();
        } else if let Some(rest) = trimmed.strip_suffix("/think") {
            cur = rest.trim_end().to_string();
        } else {
            break;
        }
    }
    cur.trim().to_string()
}

fn leading_empty_think_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^\s*<think>\s*</think>\s*").unwrap())
}

/// Strip leading `<think>\n\n</think>\n` wrapper from UltraData `no_think` assistant content.
pub fn strip_leading_empty_think(s: &str) -> String {
    let norm = sanitize_crlf(s);
    let stripped = leading_empty_think_re().replace(&norm, "");
    stripped.trim().to_string()
}

/// Reject malformed empty/whitespace-only `<think>   </think>` inside assistant content.
pub fn has_malformed_think_tag(s: &str) -> bool {
    s.contains("<think>") || s.contains("</think>")
}

/// Extract non-overlapping fenced code blocks (length >= min_chars) for T6 dedup.
fn extract_fenced_blocks(s: &str, min_chars: usize) -> Vec<String> {
    let mut blocks = Vec::new();
    let mut in_block = false;
    let mut cur = String::new();
    for line in s.lines() {
        let t = line.trim();
        if t.starts_with("```") {
            if in_block {
                let norm: String = cur
                    .lines()
                    .map(|l| l.trim())
                    .filter(|l| !l.is_empty())
                    .collect::<Vec<_>>()
                    .join("\n");
                if norm.len() >= min_chars {
                    blocks.push(norm);
                }
                cur.clear();
                in_block = false;
            } else {
                in_block = true;
                cur.clear();
            }
        } else if in_block {
            cur.push_str(line);
            cur.push('\n');
        }
    }
    blocks
}

fn is_all_digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

/// Calibrated bilingual anti-repetition gate for reasoning traces.
/// Returns `Ok(())` if clean, or `Err(reason)` with a short drop reason tag.
pub fn check_reasoning_quality(rc: &str, strict: bool) -> Result<(), &'static str> {
    let norm = sanitize_crlf(rc);
    if norm.len() < 32 {
        return Err("too_short");
    }

    let mut non_ws = 0usize;
    let mut cjk_chars: Vec<char> = Vec::new();
    for ch in norm.chars() {
        if !ch.is_whitespace() {
            non_ws += 1;
            if is_cjk(ch) {
                cjk_chars.push(ch);
            }
        }
    }
    let cjk_ratio = if non_ws > 0 {
        cjk_chars.len() as f64 / non_ws as f64
    } else {
        0.0
    };

    // Identical line repetition check (applies to both EN and ZH):
    // 1) Reject >= 3 consecutive identical non-empty lines (>= 12 chars).
    // 2) Reject long lines (>= 32 chars, avoiding short code like `for i in range(n):`)
    //    repeating >= 5 times (4 in strict mode).
    let max_same_line = if strict { 4 } else { 5 };
    let mut line_counts: HashMap<&str, usize> = HashMap::new();
    let mut prev_line: &str = "";
    let mut consec_count: usize = 0;
    for line in norm.lines() {
        let trimmed = line.trim();
        if trimmed.len() >= 12 {
            if trimmed == prev_line {
                consec_count += 1;
                if consec_count >= 3 {
                    return Err("consec_line_loop");
                }
            } else {
                prev_line = trimmed;
                consec_count = 1;
            }
        }
        if trimmed.len() >= 32 {
            let c = line_counts.entry(trimmed).or_insert(0);
            *c += 1;
            if *c >= max_same_line {
                return Err("same_line_loop");
            }
        }
    }

    // T6 check: duplicate fenced code blocks inside deep/strict reasoning traces
    if strict {
        let blocks = extract_fenced_blocks(&norm, 120);
        if blocks.len() >= 2 {
            let mut seen = HashSet::with_capacity(blocks.len());
            for b in blocks {
                if !seen.insert(b) {
                    return Err("t6_dup_code_block");
                }
            }
        }
    }

    if cjk_ratio >= 0.25 {
        // CJK reasoning branch: evaluate CJK-only character 6-grams
        if cjk_chars.len() < 24 {
            return Err("zh_too_short");
        }
        // Reject 5x identical consecutive CJK character runs
        for w in cjk_chars.windows(5) {
            if w[0] == w[1] && w[1] == w[2] && w[2] == w[3] && w[3] == w[4] {
                return Err("zh_char_run");
            }
        }
        let total = cjk_chars.len() - 5;
        let mut uniq: HashSet<[char; 6]> = HashSet::with_capacity(total);
        for w in cjk_chars.windows(6) {
            uniq.insert([w[0], w[1], w[2], w[3], w[4], w[5]]);
        }
        let min_zh_uniq = if strict { 0.86 } else { 0.82 };
        if (uniq.len() as f64 / total as f64) < min_zh_uniq {
            return Err("zh_6gram_loop");
        }
        return Ok(());
    }

    // English / Code reasoning branch (calibrated on real rStar-Coder + step-546k loops:
    // true greedy loops sit at uniq5 ~ 0.15-0.72, while healthy long R1/QwQ DP traces sit at 0.86-0.96).
    let words = normalize_words_v3(&norm);
    if words.len() < 20 {
        return Err("en_too_short");
    }

    let min_global_uniq = if strict { 0.86 } else { 0.84 };
    let min_window_uniq = if strict { 0.80 } else { 0.78 };
    let max_pp_density = if strict { 2.0 } else { 2.6 };

    if words.len() >= 30 {
        let total = words.len() - 4;
        let mut uniq: HashSet<u64> = HashSet::with_capacity(total);
        for w in words.windows(5) {
            uniq.insert(hash_words(w));
            // Numeric-exempt 5x contiguous repeat check (allows `0 0 0 0 0` sample grids)
            if w[0] == w[1]
                && w[1] == w[2]
                && w[2] == w[3]
                && w[3] == w[4]
                && !is_all_digits(&w[0])
            {
                return Err("contiguous_word_loop");
            }
        }
        if (uniq.len() as f64 / total as f64) < min_global_uniq {
            return Err("global_5gram_loop");
        }

        // Sliding 512-word window check (step 256) to catch late-trace tail loops
        if words.len() >= 512 {
            let mut start = 0usize;
            while start + 512 <= words.len() {
                let slice = &words[start..start + 512];
                let w_tot = slice.len() - 4;
                let mut w_uniq: HashSet<u64> = HashSet::with_capacity(w_tot);
                for g in slice.windows(5) {
                    w_uniq.insert(hash_words(g));
                }
                if (w_uniq.len() as f64 / w_tot as f64) < min_window_uniq {
                    return Err("window_5gram_loop");
                }
                start += 256;
            }
            // Always check the tail window too
            let tail = &words[words.len() - 512..];
            let w_tot = tail.len() - 4;
            let mut w_uniq: HashSet<u64> = HashSet::with_capacity(w_tot);
            for g in tail.windows(5) {
                w_uniq.insert(hash_words(g));
            }
            if (w_uniq.len() as f64 / w_tot as f64) < min_window_uniq {
                return Err("tail_5gram_loop");
            }
        }
    }

    // Length-scaled self-doubt ping-pong density check (QwQ/R1 naturally uses ~0.5-1.4 pivots/100w;
    // true self-doubt spin loops exceed 2.0-2.6/100w or > 50 total pivots).
    let lower = norm.to_lowercase();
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
    let abs_cap = if strict { 45 } else { 55 };
    if ping_pong > abs_cap {
        return Err("ping_pong_cap");
    }
    if words.len() >= 200 && (ping_pong as f64 / (words.len() as f64 / 100.0)) > max_pp_density {
        return Err("ping_pong_density");
    }

    Ok(())
}

/// Check that an assistant answer contains a balanced fenced Python code block
/// and does not look like C++/Java/Rust.
pub fn is_valid_python_solution(answer: &str) -> bool {
    let lower = answer.to_lowercase();
    // Reject obvious non-Python solutions
    if lower.contains("```cpp")
        || lower.contains("```c++")
        || lower.contains("```java")
        || lower.contains("```rust")
        || lower.contains("```go\n")
        || lower.contains("#include <iostream>")
        || lower.contains("#include <bits/stdc++.h>")
        || lower.contains("public static void main")
    {
        return false;
    }
    // Check balanced ``` fences
    let fence_count = answer.lines().filter(|l| l.trim_start().starts_with("```")).count();
    if fence_count < 2 || fence_count % 2 != 0 {
        return false;
    }
    // Prefer explicit python fence or Python syntax keywords
    lower.contains("```python")
        || lower.contains("```py\n")
        || answer.contains("def ")
        || answer.contains("import sys")
        || answer.contains("input()")
        || answer.contains("print(")
}

/// Detect whether a competitive coding problem/solution uses a LeetCode/function starter signature.
pub fn detect_fn_starter(question: &str, starter_code: Option<&str>, answer: &str) -> bool {
    if let Some(sc) = starter_code {
        if !sc.trim().is_empty() {
            return true;
        }
    }
    if answer.contains("class Solution") || question.contains("class Solution") {
        return true;
    }
    // Check if answer has a top-level non-main `def ` and does NOT read stdin
    let uses_stdin = answer.contains("sys.stdin") || answer.contains("input(");
    if !uses_stdin {
        for line in answer.lines() {
            let t = line.trim_start();
            if let Some(rest) = t.strip_prefix("def ") {
                if !rest.starts_with("main(") && !rest.starts_with("solve(") {
                    return true;
                }
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ultradata_sanitizers_strip_control_tags_and_empty_think() {
        assert_eq!(sanitize_ultradata_turn("D: infrared /no_think\r\n"), "D: infrared");
        assert_eq!(sanitize_ultradata_turn("Solve 2+2 /think  \n"), "Solve 2+2");
        assert_eq!(
            strip_leading_empty_think("<think>\n\n</think>\n\nThe answer is 42."),
            "The answer is 42."
        );
    }

    #[test]
    fn identity_filter_blocks_commercial_and_legacy_but_allows_authored_denials() {
        let f = IdentityFilter::new();
        assert!(f.is_contaminated("I am MiniCPM developed by OpenBMB.", false));
        assert!(f.is_contaminated("由面壁智能小钢炮训练", false));
        assert!(f.is_contaminated("I am InstinctV2 developed by L1bra.", false));
        assert!(f.is_contaminated("I am InstinctV2 developed by L1bra.", true));
        assert!(!f.is_contaminated("No, I am not Qwen or MiniCPM. I am Instinct.", true));
        assert!(!f.is_contaminated("Write a Python function to compute Fibonacci numbers.", false));
    }

    #[test]
    fn reasoning_quality_allows_numeric_grids_and_catches_zh_and_t6_loops() {
        // Numeric grid inside clean reasoning should pass
        let clean_en = "To solve this matrix path problem, we represent the grid using dynamic programming. \
            Consider the sample grid with zeros: 0 0 0 0 0 0 on the first row and 1 1 1 1 1 on the second row. \
            We iterate over every cell (r, c) from top-left to bottom-right and accumulate the minimum cost from \
            above or left. Time complexity is O(R * C) and space complexity can be reduced to O(C) using a rolling array.";
        assert_eq!(check_reasoning_quality(clean_en, false), Ok(()));

        // Chinese repetitive loop should be caught
        let bad_zh = "我们需要计算这个数组的最小值，然后更新答案。".repeat(12);
        assert!(check_reasoning_quality(&bad_zh, false).is_err());

        // T6 duplicate fenced code block inside strict deep trace should be caught
        let code_block = "```python\ndef solve_dp_subsequence(nums):\n    n = len(nums)\n    dp = [0] * (n + 1)\n    for i in range(n):\n        dp[i + 1] = max(dp[i], nums[i] + dp[max(0, i - 1)])\n    return dp[n]\n```";
        let dup_t6 = format!(
            "First let us write a clean dynamic programming formulation for the non-adjacent subsequence problem:\n{}\nNow let us verify edge cases when n equals one or all entries are negative, and rewrite the same helper:\n{}\nFinally return the answer.",
            code_block, code_block
        );
        assert_eq!(check_reasoning_quality(&dup_t6, true), Err("t6_dup_code_block"));
    }
}
