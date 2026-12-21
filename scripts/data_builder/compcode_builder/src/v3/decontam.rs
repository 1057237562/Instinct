use anyhow::{Context, Result};
use regex::Regex;
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::sync::OnceLock;

#[derive(Deserialize)]
struct HoldoutRow {
    suite: String,
    id: String,
    #[serde(default)]
    title: String,
    text: String,
}

pub struct V3DecontamIndex {
    exact_hashes: HashSet<u64>,
    short_exact_hashes: HashSet<u64>,
    titles: HashSet<String>,
    ngram13: HashSet<u64>,
    ngram8_short: HashSet<u64>,
    short_def_names: HashSet<String>,
    lcb_ids: HashSet<String>,
    cf_lcb_ids: HashSet<String>,
    pub holdout_count: usize,
    pub total_13grams: usize,
    pub exempted_common_13grams: usize,
    pub total_8grams_short: usize,
    pub short_def_count: usize,
}

pub fn is_cjk(ch: char) -> bool {
    matches!(
        ch,
        '\u{3040}'..='\u{30FF}'
            | '\u{3400}'..='\u{4DBF}'
            | '\u{4E00}'..='\u{9FFF}'
            | '\u{AC00}'..='\u{D7AF}'
            | '\u{F900}'..='\u{FAFF}'
            | '\u{20000}'..='\u{2CEAF}'
    )
}

fn latex_cmd_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"\\(?:texttt|text|mathrm|mathbf|mathit|operatorname|color\{[^}]*\}|left|right|displaystyle|limits|quad|qquad|big|Big|bigg|Bigg|,|;|!|:)\b?",
        )
        .unwrap()
    })
}

fn def_sig_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?m)^\s*def\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(").unwrap())
}

fn lcb_id_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)\b(abc\d{3}_[a-h]|arc\d{3}_[a-f]|agc\d{3}_[a-f])\b").unwrap()
    })
}

fn cf_id_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)^\d{3,4}_[a-z]\d?$").unwrap())
}

/// Strip trailing generic Codeforces/AtCoder `Input` / `Sample Input` boilerplate
/// from `lcb_v6` holdouts when indexing 13-grams, so generic lines like
/// "The first line contains a single integer t (1 <= t <= 10^4)" don't false-reject
/// unrelated Codeforces problems while keeping 100% problem-body coverage.
fn strip_lcb_io_boilerplate(text: &str) -> &str {
    for marker in [
        "\nInput\n",
        "\n-----Input-----",
        "\n------ Input Format",
        "\nSample Input",
        "Sample Input 1:",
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

/// Strip common LaTeX formatting commands so `$1 \leq n \leq 10^5$` normalizes
/// identically to plain `1 <= n <= 10^5`. Fast path avoids regex & heap churn when plain ASCII.
pub fn strip_latex_markup(s: &str) -> std::borrow::Cow<'_, str> {
    if !s.contains('\\')
        && !s.contains("<=")
        && !s.contains(">=")
        && !s.contains('≤')
        && !s.contains('≥')
    {
        return std::borrow::Cow::Borrowed(s);
    }
    let cleaned = if s.contains('\\') {
        latex_cmd_re().replace_all(s, " ")
    } else {
        std::borrow::Cow::Borrowed(s)
    };
    let mut out = cleaned.into_owned();
    if out.contains('\\') {
        out = out
            .replace("\\leq", " le ")
            .replace("\\le", " le ")
            .replace("\\geq", " ge ")
            .replace("\\ge", " ge ")
            .replace("\\neq", " ne ")
            .replace("\\ne", " ne ")
            .replace("\\cdot", " ")
            .replace("\\times", " ")
            .replace("\\ldots", " ")
            .replace("\\dots", " ")
            .replace("\\to", " ")
            .replace("\\rightarrow", " ");
    }
    if out.contains("<=") || out.contains(">=") || out.contains('≤') || out.contains('≥') {
        out = out
            .replace("<=", " le ")
            .replace(">=", " ge ")
            .replace("≤", " le ")
            .replace("≥", " ge ");
    }
    std::borrow::Cow::Owned(out)
}

/// Skip trivial 13-grams composed purely of 1–2 char tokens (e.g. `0 1 2 3 4 5 6 7 8 9 a b c`,
/// `a b c d e f g h i j k l m`, `s 1 s 2 s 3 ...`) that cause false positives in unrelated code/math.
fn is_trivial_short_13gram(words: &[String]) -> bool {
    words.iter().all(|w| w.len() <= 2)
}

/// Flat zero-per-word-allocation buffer of normalized lowercase words/CJK chars.
pub struct FlatWords {
    pub buf: String,
    pub spans: Vec<(u32, u32)>,
}

impl FlatWords {
    pub fn from_text(s: &str) -> Self {
        let pre = strip_latex_markup(s);
        let mut buf = String::with_capacity(pre.len());
        let mut spans = Vec::with_capacity(pre.len() / 5 + 4);
        let mut word_start: Option<u32> = None;
        for ch in pre.chars() {
            if is_cjk(ch) {
                if let Some(st) = word_start.take() {
                    spans.push((st, buf.len() as u32));
                }
                let st = buf.len() as u32;
                buf.push(ch);
                spans.push((st, buf.len() as u32));
            } else if ch.is_alphanumeric() {
                if word_start.is_none() {
                    word_start = Some(buf.len() as u32);
                }
                if ch.is_ascii() {
                    buf.push(ch.to_ascii_lowercase());
                } else {
                    for lc in ch.to_lowercase() {
                        buf.push(lc);
                    }
                }
            } else if let Some(st) = word_start.take() {
                spans.push((st, buf.len() as u32));
            }
        }
        if let Some(st) = word_start.take() {
            spans.push((st, buf.len() as u32));
        }
        Self { buf, spans }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.spans.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    #[inline]
    pub fn word(&self, i: usize) -> &str {
        let (s, e) = self.spans[i];
        &self.buf[s as usize..e as usize]
    }

    #[inline]
    pub fn hash_range(&self, start: usize, end: usize) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        let bytes = self.buf.as_bytes();
        for i in start..end {
            if i > start {
                h ^= 0x1f;
                h = h.wrapping_mul(0x100000001b3);
            }
            let (s, e) = self.spans[i];
            for &b in &bytes[s as usize..e as usize] {
                h ^= b as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
        }
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51afd7ed558ccd);
        h ^= h >> 33;
        h = h.wrapping_mul(0xc4ceb9fe1a85ec53);
        h ^= h >> 33;
        h
    }
}

/// Unicode-aware word/CJK normalizer for exact + n-gram decontamination.
pub fn normalize_words_v3(s: &str) -> Vec<String> {
    let fw = FlatWords::from_text(s);
    (0..fw.len()).map(|i| fw.word(i).to_string()).collect()
}

/// Fast, deterministic 64-bit FNV-1a + Murmur3 finalizer over normalized word slices
/// (~50x faster than SHA-256 for 13-gram/8-gram/5-gram decontamination & loop windows).
#[inline]
pub fn hash_words(words: &[String]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for (i, w) in words.iter().enumerate() {
        if i > 0 {
            h ^= 0x1f;
            h = h.wrapping_mul(0x100000001b3);
        }
        for &b in w.as_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51afd7ed558ccd);
    h ^= h >> 33;
    h = h.wrapping_mul(0xc4ceb9fe1a85ec53);
    h ^= h >> 33;
    h
}

fn is_generic_fn_name(name: &str) -> bool {
    matches!(
        name,
        "f" | "g"
            | "h"
            | "fn"
            | "func"
            | "main"
            | "solve"
            | "solution"
            | "helper"
            | "check"
            | "search"
            | "compute"
            | "process"
            | "calculate"
            | "get_result"
            | "is_valid"
            | "count"
            | "find"
            | "sort"
            | "reverse"
            | "merge"
            | "parse"
            | "test"
            | "run"
            | "dfs"
            | "bfs"
            | "gcd"
            | "lcm"
            | "is_prime"
            | "is_palindrome"
            | "fibonacci"
            | "factorial"
            | "binary_search"
            | "multiply"
    )
}

fn is_short_code_suite(suite: &str) -> bool {
    matches!(suite, "humaneval_plus" | "humaneval" | "mbpp_plus" | "mbpp" | "cruxeval")
}

impl V3DecontamIndex {
    pub fn from_file(path: &Path) -> Result<Self> {
        let mut exact_hashes = HashSet::new();
        let mut short_exact_hashes = HashSet::new();
        let mut titles = HashSet::new();
        let mut gram13_counts: HashMap<u64, u32> = HashMap::new();
        let mut gram8_counts: HashMap<u64, u32> = HashMap::new();
        let mut short_def_names = HashSet::new();
        let mut lcb_ids = HashSet::new();
        let mut cf_lcb_ids = HashSet::new();
        let mut holdout_count = 0usize;

        let f = File::open(path).with_context(|| format!("open holdouts {:?}", path))?;
        for line in BufReader::new(f).lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let row: HoldoutRow = serde_json::from_str(&line)?;
            holdout_count += 1;

            let full_words = normalize_words_v3(&row.text);
            if full_words.len() >= 4 {
                exact_hashes.insert(hash_words(&full_words));
            } else if !full_words.is_empty() {
                short_exact_hashes.insert(hash_words(&full_words));
            }

            // For lcb_v6, index 13-grams on the problem-statement body (stripping generic
            // Input/Sample boilerplate when the body itself has >= 25 words).
            let index_words = if row.suite == "lcb_v6" {
                let body = strip_lcb_io_boilerplate(&row.text);
                let bw = normalize_words_v3(body);
                if bw.len() >= 25 {
                    exact_hashes.insert(hash_words(&bw));
                    bw
                } else {
                    full_words.clone()
                }
            } else {
                full_words.clone()
            };

            let tnorm = normalize_words_v3(&row.title).join(" ");
            if tnorm.len() >= 14 {
                titles.insert(tnorm);
            }

            if index_words.len() >= 13 {
                let mut doc_grams = HashSet::new();
                for w in index_words.windows(13) {
                    if !is_trivial_short_13gram(w) {
                        doc_grams.insert(hash_words(w));
                    }
                }
                for g in doc_grams {
                    *gram13_counts.entry(g).or_insert(0) += 1;
                }
            } else if index_words.len() >= 8 {
                // Only holdouts shorter than 13 words need 8-grams (prevents 90K+ false-positive
                // 8-grams from long MMLU/HE+/MBPP+ holdouts already covered by 13-grams + def names).
                let mut doc8 = HashSet::new();
                for w in index_words.windows(8) {
                    if !is_trivial_short_13gram(w) {
                        doc8.insert(hash_words(w));
                    }
                }
                for g in doc8 {
                    *gram8_counts.entry(g).or_insert(0) += 1;
                }
            }

            if is_short_code_suite(&row.suite) {
                for cap in def_sig_re().captures_iter(&row.text) {
                    let fname = cap[1].to_lowercase();
                    if fname.len() >= 8 && !is_generic_fn_name(&fname) {
                        short_def_names.insert(fname);
                    }
                }
            }

            if row.suite == "lcb_v6" {
                let id_l = row.id.trim().to_lowercase();
                if lcb_id_re().is_match(&id_l) {
                    lcb_ids.insert(id_l);
                } else if cf_id_re().is_match(&id_l) {
                    cf_lcb_ids.insert(id_l);
                }
            }
        }

        let total_13grams = gram13_counts.len();
        let mut ngram13 = HashSet::with_capacity(total_13grams);
        let mut exempted_common_13grams = 0usize;
        for (g, cnt) in gram13_counts {
            if cnt >= 3 {
                exempted_common_13grams += 1;
            } else {
                ngram13.insert(g);
            }
        }

        let mut ngram8_short = HashSet::new();
        for (g, cnt) in gram8_counts {
            if cnt == 1 {
                ngram8_short.insert(g);
            }
        }
        let total_8grams_short = ngram8_short.len();
        let short_def_count = short_def_names.len();

        Ok(Self {
            exact_hashes,
            short_exact_hashes,
            titles,
            ngram13,
            ngram8_short,
            short_def_names,
            lcb_ids,
            cf_lcb_ids,
            holdout_count,
            total_13grams,
            exempted_common_13grams,
            total_8grams_short,
            short_def_count,
        })
    }

    /// Check an explicit Codeforces problem ID (e.g., `1873/A` or `1873_A`) against LCB v6 IDs.
    pub fn is_contaminated_cf_id(&self, cf_id: &str) -> bool {
        let norm = cf_id.trim().replace('/', "_").to_lowercase();
        self.cf_lcb_ids.contains(&norm)
    }

    pub fn is_contaminated(&self, text: &str, title: Option<&str>) -> bool {
        if let Some(t) = title {
            let tnorm = normalize_words_v3(t).join(" ");
            if tnorm.len() >= 14 && self.titles.contains(&tnorm) {
                return true;
            }
        }
        // Check explicit AtCoder LCB problem IDs (e.g., abc350_d)
        if !self.lcb_ids.is_empty() {
            for cap in lcb_id_re().captures_iter(text) {
                let id_l = cap[1].to_lowercase();
                if self.lcb_ids.contains(&id_l) {
                    return true;
                }
            }
        }
        // Check distinctive HumanEval+/MBPP+/CRUXEval function definitions
        if !self.short_def_names.is_empty() && text.contains("def ") {
            for cap in def_sig_re().captures_iter(text) {
                let fname = cap[1].to_lowercase();
                if self.short_def_names.contains(&fname) {
                    return true;
                }
            }
        }

        let words = FlatWords::from_text(text);
        let n = words.len();
        if n >= 4 && self.exact_hashes.contains(&words.hash_range(0, n)) {
            return true;
        }
        if n > 0 && n < 4 && self.short_exact_hashes.contains(&words.hash_range(0, n)) {
            return true;
        }
        if n >= 13 {
            for i in 0..=n - 13 {
                if self.ngram13.contains(&words.hash_range(i, i + 13)) {
                    return true;
                }
            }
        }
        if n >= 8 && !self.ngram8_short.is_empty() {
            for i in 0..=n - 8 {
                if self.ngram8_short.contains(&words.hash_range(i, i + 8)) {
                    return true;
                }
            }
        }
        false
    }

    /// Assistant-side decontamination: checks explicit LCB IDs, exact hashes, and non-trivial
    /// 13-grams (omitting `short_def_names` so benign helpers like `def remove_duplicates` don't
    /// false-drop unrelated code solutions, while verbatim CRUXEval/IFEval/LCB leaks are caught).
    pub fn is_contaminated_assistant(&self, text: &str) -> bool {
        if text.len() < 32 {
            return false;
        }
        if !self.lcb_ids.is_empty() {
            for cap in lcb_id_re().captures_iter(text) {
                let id_l = cap[1].to_lowercase();
                if self.lcb_ids.contains(&id_l) {
                    return true;
                }
            }
        }
        let words = FlatWords::from_text(text);
        let n = words.len();
        if n >= 4 && self.exact_hashes.contains(&words.hash_range(0, n)) {
            return true;
        }
        if n >= 13 {
            for i in 0..=n - 13 {
                if self.ngram13.contains(&words.hash_range(i, i + 13)) {
                    return true;
                }
            }
        }
        false
    }

    /// Control test: assert 100% recall on every holdout problem itself.
    pub fn self_test(&self, path: &Path) -> Result<(usize, usize, HashMap<String, (usize, usize)>)> {
        let mut by_suite: HashMap<String, (usize, usize)> = HashMap::new();
        let mut total = 0usize;
        let mut detected = 0usize;
        let f = File::open(path).with_context(|| format!("open holdouts {:?}", path))?;
        for line in BufReader::new(f).lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let row: HoldoutRow = serde_json::from_str(&line)?;
            total += 1;
            let hit = self.is_contaminated(&row.text, Some(&row.title));
            if hit {
                detected += 1;
            }
            let entry = by_suite.entry(row.suite).or_insert((0, 0));
            entry.0 += 1;
            if hit {
                entry.1 += 1;
            }
        }
        Ok((total, detected, by_suite))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latex_and_plain_normalize_identically() {
        let a = normalize_words_v3(r"Given $1 \leq n \leq 10^5$ cards with $\texttt{abc}$");
        let b = normalize_words_v3("Given 1 <= n <= 10^5 cards with abc");
        assert_eq!(a, b);
    }

    #[test]
    fn short_code_and_cjk_holdouts_detected() {
        let dir = std::env::temp_dir().join("compcode_v3_decontam_test");
        let _ = std::fs::create_dir_all(&dir);
        let p = dir.join("holdouts.jsonl");
        let lines = [
            serde_json::json!({
                "suite": "mbpp_plus",
                "id": "Mbpp/1",
                "title": "",
                "text": "def min_cost_path_matrix(cost, m, n):\n    return 0\nWrite a function to find the minimum cost path to reach m n from 0 0."
            }),
            serde_json::json!({
                "suite": "lcb_v6",
                "id": "abc350_d",
                "title": "",
                "text": "There are N users numbered 1 through N in a social network with M friendships."
            }),
            serde_json::json!({
                "suite": "zh_bench",
                "id": "zh_1",
                "title": "",
                "text": "给你一个包含二十万个节点的无向连通图请你计算所有点对之间的最短路径之和"
            }),
        ];
        std::fs::write(
            &p,
            lines.iter().map(|v| v.to_string()).collect::<Vec<_>>().join("\n") + "\n",
        )
        .unwrap();
        let idx = V3DecontamIndex::from_file(&p).unwrap();
        let (tot, det, _) = idx.self_test(&p).unwrap();
        assert_eq!(tot, det);
        assert!(idx.is_contaminated("Please implement:\ndef min_cost_path_matrix(c, m, n):\n    pass", None));
        assert!(idx.is_contaminated("This is AtCoder problem abc350_d about graphs.", None));
        assert!(idx.is_contaminated("前缀 给你一个包含二十万个节点的无向连通图请你计算所有点对 后缀", None));
        assert!(!idx.is_contaminated("Write a Python function to sort a list of integers using quicksort.", None));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
